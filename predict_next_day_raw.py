from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier, CatBoostRegressor


ROOT = Path(__file__).resolve().parent
SISTER_DIR = ROOT / "sister_stack_experiment_blocks"
VENDOR_DIR = SISTER_DIR / "vendor"
for path in [str(VENDOR_DIR), str(SISTER_DIR), str(ROOT / "src")]:
    if path not in sys.path:
        sys.path.insert(0, path)

from azov_big5_core import Big5Config, build_feature_tables, ramp_weight  # noqa: E402
from azov_exp_core import (  # noqa: E402
    TARGET_COL,
    TIME_COL,
    clip_predictions,
    predict_final,
)
from build_sister_inputs import build_sister_inputs  # noqa: E402


SOURCES = ["competition_openmeteo", "gfs_global", "icon_global", "gem_global"]
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def _read_raw_test(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TIME_COL not in df.columns:
        raise ValueError(f"Input CSV must contain {TIME_COL!r}. Columns={list(df.columns)}")
    if TARGET_COL not in df.columns:
        target_candidates = [c for c in df.columns if "Выработка" in c or "Результир" in c]
        if not target_candidates:
            raise ValueError(f"Input CSV must contain target column {TARGET_COL!r} or a similar column.")
        df = df.rename(columns={target_candidates[0]: TARGET_COL})
    return df


def _normalize_test_time(raw: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    df = raw.copy()
    original_time = df[TIME_COL].astype(str)
    parsed = pd.to_datetime(df[TIME_COL], errors="raise")
    rounded = parsed.dt.round("h")
    if rounded.duplicated().any():
        dup = rounded[rounded.duplicated()].head(5).astype(str).tolist()
        raise ValueError(f"Timestamp rounding produced duplicate hours, examples={dup}")
    df[TIME_COL] = rounded
    df.to_csv(out_csv, index=False)
    meta = pd.DataFrame(
        {
            "__input_row_id": np.arange(len(df), dtype=int),
            "original_timestamp": original_time,
            "normalized_timestamp": rounded.astype(str),
            "target_is_missing": df[TARGET_COL].isna().values,
        }
    )
    return meta


def _prepare_sources(normalized_test_csv: Path, out_dir: Path, cache_dir: Path) -> Path:
    cfg_path = ROOT / "configs" / "full_sister_stack.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["paths"]["project_root"] = str(ROOT)
    cfg["paths"]["train_csv"] = str(ROOT / "input" / "train_dataset.csv")
    cfg["paths"]["valid_csv"] = str(normalized_test_csv)
    cfg["paths"]["out_dir"] = str(out_dir / "sister_stack_raw")
    cfg["paths"]["cache_dir"] = str(cache_dir)
    cfg["paths"]["vendor_dir"] = str(VENDOR_DIR)
    cfg["nwp_sources"] = SOURCES
    build_sister_inputs(cfg)
    return Path(cfg["paths"]["out_dir"]) / "prepared"


def _load_big5_cfg(model_dir: Path) -> Big5Config:
    data = json.loads((model_dir / "config_big5.json").read_text(encoding="utf-8"))
    return Big5Config(**data)


def _predict_source(source: str, prepared_dir: Path, model_root: Path) -> pd.DataFrame:
    train_csv = prepared_dir / source / "train.csv"
    valid_csv = prepared_dir / source / "valid.csv"
    model_dir = model_root / source / "exp25_once"
    if not train_csv.exists() or not valid_csv.exists():
        raise FileNotFoundError(f"Prepared source is missing for {source}: {train_csv}, {valid_csv}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Saved source model is missing for {source}: {model_dir}")

    cfg = _load_big5_cfg(model_dir)
    feat_train, feat_test, base_cfg, _calibrator, _meta = build_feature_tables(
        train_csv=train_csv,
        test_csv=valid_csv,
        cfg=cfg,
        random_seed=42,
        verbose=0,
    )
    features = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))
    for col in features:
        if col not in feat_test.columns:
            feat_test[col] = np.nan

    base_model = CatBoostRegressor()
    base_model.load_model(str(model_dir / "base_catboost_model.cbm"))
    peak_classifier = CatBoostClassifier()
    peak_classifier.load_model(str(model_dir / "peak_classifier.cbm"))
    peak_size_regressor = CatBoostRegressor()
    peak_size_regressor.load_model(str(model_dir / "peak_size_regressor.cbm"))

    x_test = feat_test[features].replace([np.inf, -np.inf], np.nan)
    base_pred = predict_final(base_model, feat_test, features, base_cfg)
    peak_prob = peak_classifier.predict_proba(x_test)[:, 1]
    peak_size = np.maximum(0.0, peak_size_regressor.predict(x_test))
    peak_add = cfg.peak_lambda * peak_prob * peak_size * ramp_weight(feat_test["baseline_speed_mps"].values)
    peak_add = peak_add * (peak_prob >= cfg.peak_prob_threshold)
    pred = clip_predictions(base_pred + peak_add, feat_test, base_cfg.clip_mode)

    out = feat_test[["__row_id", TIME_COL, "baseline_mw", "baseline_speed_mps"]].copy()
    out[f"pred_{source}"] = pred
    out[f"base_pred_{source}"] = base_pred
    out[f"peak_add_{source}"] = peak_add
    out[f"peak_prob_{source}"] = peak_prob
    return out.sort_values("__row_id").reset_index(drop=True)


def _collect_source_predictions(prepared_dir: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    model_root = ROOT / "artifacts" / "sister_stack" / "base_predictions"
    frames = [_predict_source(source, prepared_dir, model_root) for source in SOURCES]
    by_source = dict(zip(SOURCES, frames))
    base = frames[0][["__row_id", TIME_COL, "baseline_mw", "baseline_speed_mps"]].copy()
    for frame, source in zip(frames, SOURCES):
        cols = [
            "__row_id",
            f"pred_{source}",
            f"base_pred_{source}",
            f"peak_add_{source}",
            f"peak_prob_{source}",
        ]
        base = base.merge(frame[cols], on="__row_id", how="left", sort=False)
    pred_cols = [f"pred_{s}" for s in SOURCES]
    base["source_pred_mean"] = base[pred_cols].mean(axis=1)
    base["source_pred_std"] = base[pred_cols].std(axis=1)
    base["source_pred_min"] = base[pred_cols].min(axis=1)
    base["source_pred_max"] = base[pred_cols].max(axis=1)
    base["source_pred_range"] = base["source_pred_max"] - base["source_pred_min"]
    return base, by_source


def _materialize_sister_stack_predictions(sister_stack_dir: Path, source_frames: dict[str, pd.DataFrame]) -> None:
    """Build the same sister_stack layout consumed by WD/BT/PC70 layers."""
    artifact_root = ROOT / "artifacts" / "sister_stack" / "base_predictions"
    out_root = sister_stack_dir / "base_predictions"
    out_root.mkdir(parents=True, exist_ok=True)
    for source, frame in source_frames.items():
        source_dir = out_root / source
        source_dir.mkdir(parents=True, exist_ok=True)
        oof_src = artifact_root / source / "oof.csv"
        if not oof_src.exists():
            raise FileNotFoundError(f"Missing packaged OOF predictions for {source}: {oof_src}")
        shutil.copy2(oof_src, source_dir / "oof.csv")
        valid = pd.DataFrame(
            {
                TIME_COL: frame[TIME_COL].values,
                f"pred_{source}": frame[f"pred_{source}"].to_numpy(dtype=float),
                f"peak_add_{source}": frame[f"peak_add_{source}"].to_numpy(dtype=float),
                f"final_pred_{source}": frame[f"pred_{source}"].to_numpy(dtype=float),
            }
        )
        valid.to_csv(source_dir / "valid.csv", index=False)


def _run_cmd(cmd: list[str]) -> None:
    print("\n" + "=" * 88)
    print(" ".join(cmd))
    print("=" * 88)
    subprocess.run(cmd, cwd=ROOT, check=True)


def _build_full_pc70_features(sister_stack_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Rebuild the same upper architecture as train_all.py, then export PC70 feature frames."""
    wind_delta_dir = out_dir / "full_architecture" / "wind_delta"
    breakthrough_dir = out_dir / "full_architecture" / "breakthrough_fixed"
    feature_dir = out_dir / "full_architecture" / "pc70_feature_export"
    wind_delta_dir.mkdir(parents=True, exist_ok=True)
    breakthrough_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    _run_cmd(
        [
            py,
            str(ROOT / "wind_delta_experiments" / "run_wind_delta_experiments.py"),
            "--sister_stack_dir",
            str(sister_stack_dir),
            "--out_dir",
            str(wind_delta_dir),
            "--experiments",
            "WD00_fixed_best_reference",
            "WD30_histgbm_delta_per_source",
            "WD40_four_precurve_predictions_e2ridge",
            "WD54_blend_with_champion",
            "--no_auto_iterations",
            "--seed",
            "42",
        ]
    )
    _run_cmd(
        [
            py,
            str(ROOT / "advanced_stacker_experiments" / "run_breakthrough_experiments.py"),
            "--sister_stack_dir",
            str(sister_stack_dir),
            "--wind_delta_dir",
            str(wind_delta_dir),
            "--out_dir",
            str(breakthrough_dir),
            "--experiments",
            "BT10",
            "--seed",
            "42",
        ]
    )

    from export_final_pc70_model import build_pc70_feature_frames  # noqa: WPS433

    args = argparse.Namespace(
        sister_stack_dir=sister_stack_dir,
        precurve_dir=wind_delta_dir,
        wind_delta_dir=wind_delta_dir,
        champion_dir=breakthrough_dir / "BT10_G0_a020",
        sources="competition_openmeteo,gfs_global,icon_global,gem_global",
    )
    train_features, valid_features = build_pc70_feature_frames(args)
    train_features.to_csv(feature_dir / "train_features.csv", index=False)
    valid_features.to_csv(feature_dir / "valid_features.csv", index=False)
    return train_features, valid_features, {
        "wind_delta_dir": str(wind_delta_dir),
        "breakthrough_dir": str(breakthrough_dir),
        "pc70_feature_dir": str(feature_dir),
    }


def predict_next_day(test_csv: Path, out_dir: Path, cache_dir: Path) -> dict[str, Any]:
    test_csv = test_csv.resolve()
    out_dir = out_dir.resolve()
    cache_dir = cache_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    raw = _read_raw_test(test_csv)
    normalized_csv = work_dir / "test_dataset_normalized_hours.csv"
    row_meta = _normalize_test_time(raw, normalized_csv)
    raw_normalized = pd.read_csv(normalized_csv)

    prepared_dir = _prepare_sources(normalized_csv, work_dir, cache_dir)
    preds, source_frames = _collect_source_predictions(prepared_dir)
    preds = preds.sort_values("__row_id").reset_index(drop=True)
    if len(preds) != len(raw_normalized):
        raise RuntimeError(f"Prediction row count mismatch: preds={len(preds)}, raw={len(raw_normalized)}")

    sister_stack_dir = prepared_dir.parent
    _materialize_sister_stack_predictions(sister_stack_dir, source_frames)
    train_features, valid_features, architecture_paths = _build_full_pc70_features(sister_stack_dir, out_dir)

    from src.pc70_core import load_model, predict_pc70, write_submission  # noqa: WPS433

    artifact = load_model(ROOT / "models" / "pc70_dip_veto_model.pkl")
    prediction_all = predict_pc70(valid_features, artifact)
    prediction_all.to_csv(out_dir / "prediction_details_all_rows.csv", index=False)
    valid_features.to_csv(out_dir / "pc70_valid_features_all_rows.csv", index=False)
    train_features.to_csv(out_dir / "pc70_train_features_rebuilt.csv", index=False)

    preds["target_actual_mw"] = pd.to_numeric(raw_normalized[TARGET_COL], errors="coerce")
    preds = pd.concat(
        [
            row_meta.reset_index(drop=True),
            preds.drop(columns=["__row_id"]).reset_index(drop=True),
            valid_features.add_prefix("pc70__").reset_index(drop=True),
            prediction_all.drop(columns=["timestamp"], errors="ignore").add_prefix("pc70__").reset_index(drop=True),
        ],
        axis=1,
    )

    missing = preds["target_is_missing"].astype(bool).values

    full_path = out_dir / "next_day_predictions_full.csv"
    sub_path = out_dir / "submission.csv"
    filled_path = out_dir / "test_dataset_with_predictions.csv"
    meta_path = out_dir / "run_meta.json"
    preds.to_csv(full_path, index=False)
    write_submission(prediction_all.loc[missing].reset_index(drop=True), sub_path)

    filled = raw.copy()
    filled.loc[missing, TARGET_COL] = prediction_all.loc[missing, "prediction_mw"].to_numpy(dtype=float)
    filled.to_csv(filled_path, index=False)

    run_meta = {
        "input_csv": str(test_csv),
        "output_dir": str(out_dir),
        "cache_dir": str(cache_dir),
        "rows_total": int(len(preds)),
        "rows_to_predict": int(missing.sum()),
        "time_min_normalized": str(pd.to_datetime(raw_normalized[TIME_COL]).min()),
        "time_max_normalized": str(pd.to_datetime(raw_normalized[TIME_COL]).max()),
        "architecture": "same_as_leaderboard_pc70: source_catboost -> WD00/WD30/WD40/WD54 -> BT10_G0_a020 -> saved PC70 dip-veto",
        "uses_local_ridge_calibrator": False,
        "architecture_paths": architecture_paths,
        "outputs": {
            "submission": str(sub_path),
            "full_predictions": str(full_path),
            "filled_dataset": str(filled_path),
            "pc70_valid_features": str(out_dir / "pc70_valid_features_all_rows.csv"),
            "prediction_details_all_rows": str(out_dir / "prediction_details_all_rows.csv"),
        },
    }
    meta_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare raw next-day test CSV, download/align external NWP sources, "
            "run saved source CatBoost models, and write predictions for rows with missing target."
        )
    )
    parser.add_argument(
        "--test_csv",
        default=str(ROOT / "input" / "test_dataset_2026_05_18_raw.csv"),
        help="Raw organizer CSV with weather and missing target rows.",
    )
    parser.add_argument("--out_dir", default=str(ROOT / "outputs" / "may18_pc70_same_architecture"))
    parser.add_argument("--cache_dir", default=str(ROOT / "nwp_cache"))
    args = parser.parse_args()

    meta = predict_next_day(Path(args.test_csv), Path(args.out_dir), Path(args.cache_dir))
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
