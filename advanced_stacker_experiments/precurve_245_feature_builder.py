from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from run_advanced_stacker_experiments import (
    FARM_CAPACITY_MW,
    TARGET_COL,
    TIME_COL,
    add_legacy_e2_disagreement_features,
    add_legacy_e2_source_phase_features,
    make_legacy_e2_feature_frame,
)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from wind_delta_experiments.power_curve_utils import farm_power_mw_from_speed
except Exception:  # pragma: no cover - fallback only when wind_delta package is absent.
    farm_power_mw_from_speed = None


PRECURVE_ID = "WD30_histgbm_delta_per_source"
PRECURVE_STACK_ID = "WD40_four_precurve_predictions_e2ridge"
SOURCE_PRECURVE_CONFIDENCE = {
    "competition_openmeteo": 1.00,
    "gfs_global": 0.90,
    "icon_global": 0.75,
    "gem_global": 0.75,
}


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def clip_power(values) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 0.0, FARM_CAPACITY_MW)


def smooth_step(values, lo: float, hi: float) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if hi <= lo:
        return (x >= hi).astype(float)
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_band(values, lo: float, hi: float, soft: float = 1.5) -> np.ndarray:
    return smooth_step(values, lo - soft, lo) * (1.0 - smooth_step(values, hi, hi + soft))


def power_curve_slope_mw_per_ms(v_source) -> np.ndarray:
    v = np.asarray(v_source, dtype=float)
    if farm_power_mw_from_speed is None:
        return np.zeros_like(v, dtype=float)
    active = np.full(len(v), 26.0)
    step = 0.10
    lo = farm_power_mw_from_speed(np.clip(v - step, 0.0, 25.0), active)
    hi = farm_power_mw_from_speed(np.clip(v + step, 0.0, 25.0), active)
    return np.maximum((hi - lo) / (2.0 * step), 0.0)


def load_artifact(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = root / "train_predictions.csv"
    valid_path = root / "valid_predictions_full.csv"
    if not train_path.exists() or not valid_path.exists():
        raise FileNotFoundError(f"Missing artifact train/valid predictions in {root}")
    train = pd.read_csv(train_path)
    valid = pd.read_csv(valid_path)
    train[TIME_COL] = pd.to_datetime(train[TIME_COL])
    valid[TIME_COL] = pd.to_datetime(valid[TIME_COL])
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def resolve_wind_delta_artifact(precurve_dir: Path, experiment_id: str) -> Path:
    if (precurve_dir / "train_predictions.csv").exists():
        return precurve_dir
    return precurve_dir / experiment_id


def aligned_values(left: pd.DataFrame, artifact: pd.DataFrame, col: str, artifact_name: str) -> np.ndarray:
    if col not in artifact.columns:
        raise KeyError(f"{artifact_name} has no {col}")
    piece = artifact[[TIME_COL, col]].copy()
    piece["_present"] = 1
    merged = left[[TIME_COL]].merge(piece, on=TIME_COL, how="left", sort=False)
    if merged["_present"].isna().any():
        raise ValueError(f"Cannot align {artifact_name}:{col}; missing rows={int(merged['_present'].isna().sum())}")
    return pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=float)


def attach_precurve_columns(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    precurve_dir: Path,
    sources: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    root = resolve_wind_delta_artifact(precurve_dir, PRECURVE_ID)
    pc_train, pc_valid = load_artifact(root)
    diagnostics = {"precurve_artifact": str(root), "attached_columns": [], "excluded_target_derived_columns": []}
    out_train = train.copy()
    out_valid = valid.copy()
    for col in ["v_eff_label_ms", "inverse_label_quality", "valid_inverse_mask"]:
        if col in pc_train.columns:
            diagnostics["excluded_target_derived_columns"].append(col)
    for source in sources:
        target_derived = f"delta_v_label_{source}_ms"
        if target_derived in pc_train.columns:
            diagnostics["excluded_target_derived_columns"].append(target_derived)
        for prefix in ["pred_precurve", "delta_v_hat", "v_source", "v_adj", "precurve_weight", "precurve_clip_flag"]:
            for suffix in ["mw", "ms", ""]:
                col = f"{prefix}_{source}_{suffix}".rstrip("_")
                if col in pc_train.columns:
                    out_train[col] = aligned_values(out_train, pc_train, col, PRECURVE_ID)
                    diagnostics["attached_columns"].append(col)
                if col in pc_valid.columns:
                    out_valid[col] = aligned_values(out_valid, pc_valid, col, PRECURVE_ID)
    return out_train, out_valid, diagnostics


def attach_precurve_stack_candidate(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    wind_delta_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    root = wind_delta_dir / PRECURVE_STACK_ID
    wd_train, wd_valid = load_artifact(root)
    out_train = train.copy()
    out_valid = valid.copy()
    out_train["pred_wd40_mw"] = aligned_values(out_train, wd_train, "prediction_mw", PRECURVE_STACK_ID)
    out_valid["pred_wd40_mw"] = aligned_values(out_valid, wd_valid, "prediction_mw", PRECURVE_STACK_ID)
    return out_train, out_valid, {"precurve_stack_artifact": str(root)}


def find_prediction_col(df: pd.DataFrame) -> str:
    for col in ["prediction_mw", "pred_experiment_mw", "final_prediction_mw", "pred"]:
        if col in df.columns:
            return col
    pred_cols = [c for c in df.columns if c.startswith("pred") and pd.api.types.is_numeric_dtype(df[c])]
    if pred_cols:
        return pred_cols[0]
    raise ValueError(f"Cannot detect prediction column in {df.columns.tolist()}")


def attach_champion_predictions(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    champion_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ch_train, ch_valid = load_artifact(champion_dir)
    pred_col_train = find_prediction_col(ch_train)
    pred_col_valid = find_prediction_col(ch_valid)
    out_train = train.copy()
    out_valid = valid.copy()
    out_train["champion_pred_mw"] = aligned_values(out_train, ch_train, pred_col_train, champion_dir.name)
    out_valid["champion_pred_mw"] = aligned_values(out_valid, ch_valid, pred_col_valid, champion_dir.name)
    return out_train, out_valid, {
        "champion_dir": str(champion_dir),
        "champion_prediction_col_train": pred_col_train,
        "champion_prediction_col_valid": pred_col_valid,
    }


def source_prediction_context(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    out = add_legacy_e2_disagreement_features(df, pred_cols)
    values = out[pred_cols].astype(float)
    out["source_pred_mean"] = values.mean(axis=1)
    out["source_pred_std"] = values.std(axis=1).fillna(0.0)
    out["source_pred_min"] = values.min(axis=1)
    out["source_pred_max"] = values.max(axis=1)
    out["source_pred_range"] = out["source_pred_max"] - out["source_pred_min"]
    return out


def build_legacy_features(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    pred_cols: list[str],
    sister_stack_dir: Path,
    gap_aware_phase: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    x_train = make_legacy_e2_feature_frame(
        train, pred_cols, sister_stack_dir, is_train=True, gap_aware_phase=gap_aware_phase
    )
    x_valid = make_legacy_e2_feature_frame(
        valid, pred_cols, sister_stack_dir, is_train=False, gap_aware_phase=gap_aware_phase
    )
    x_valid = x_valid.reindex(columns=x_train.columns)
    return x_train, x_valid, {"legacy_e2": list(x_train.columns)}


def _series_or_nan(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _build_scalar_one(df: pd.DataFrame, sources: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pre_cols = []
    delta_pred_cols = []
    delta_v_cols = []
    v_source_cols = []
    conf_cols = []
    for source in sources:
        pred = _series_or_nan(df, f"pred_{source}")
        pre_raw = _series_or_nan(df, f"pred_precurve_{source}_mw")
        delta_v_raw = _series_or_nan(df, f"delta_v_hat_{source}_ms")
        v_source = _series_or_nan(df, f"v_source_{source}_ms")
        clip_flag = (_series_or_nan(df, f"precurve_clip_flag_{source}").fillna(0.0) > 0).astype(float)
        if clip_flag.sum() == 0:
            clip_flag = (delta_v_raw.abs() >= 1.45).astype(float)

        v_filled = v_source.fillna(v_source.median() if np.isfinite(v_source.median()) else 0.0)
        slope = power_curve_slope_mw_per_ms(v_filled.to_numpy(dtype=float))
        slope_gate = smooth_step(slope, 2.0, 10.0)
        zone_gate = smooth_band(v_filled.to_numpy(dtype=float), 5.0, 12.0)
        source_gate = SOURCE_PRECURVE_CONFIDENCE.get(source, 0.70)
        clip_penalty = np.where(clip_flag.to_numpy(dtype=float) > 0, 0.5, 1.0)
        conf = np.clip(slope_gate * zone_gate * source_gate * clip_penalty, 0.0, 1.0)
        reliable = conf > 0.05

        delta_v_safe = np.where(
            reliable,
            conf * np.clip(delta_v_raw.fillna(0.0).to_numpy(dtype=float), -1.5, 1.5),
            0.0,
        )
        raw_delta_mw = (pre_raw - pred).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        safe_delta_mw = np.where(reliable, conf * np.clip(raw_delta_mw, -12.0, 12.0), 0.0)
        pre_safe = pred.fillna(0.0).to_numpy(dtype=float) + safe_delta_mw
        disabled = (~reliable).astype(float)
        v_adj_safe = v_source.fillna(0.0).to_numpy(dtype=float) + delta_v_safe
        delta_pred = pd.Series(pre_safe, index=df.index) - pred

        out[f"pc__pred_precurve_{source}"] = pre_safe
        out[f"pc__delta_pred_{source}"] = delta_pred
        out[f"pc__abs_delta_pred_{source}"] = delta_pred.abs()
        out[f"pc__delta_v_hat_{source}"] = delta_v_safe
        out[f"pc__abs_delta_v_hat_{source}"] = np.abs(delta_v_safe)
        out[f"pc__v_source_{source}"] = v_source
        out[f"pc__v_adjusted_{source}"] = v_adj_safe
        out[f"pc__v_adjusted_minus_source_{source}"] = delta_v_safe
        out[f"pc__clip_flag_{source}"] = clip_flag
        out[f"pc__confidence_{source}"] = conf
        out[f"pc__precurve_disabled_flag_{source}"] = disabled
        out[f"pc__curve_slope_mw_per_ms_{source}"] = slope
        out[f"pc__curve_slope_gate_{source}"] = slope_gate
        out[f"pc__curve_zone_gate_{source}"] = zone_gate

        pre_cols.append(f"pc__pred_precurve_{source}")
        delta_pred_cols.append(f"pc__delta_pred_{source}")
        delta_v_cols.append(f"pc__delta_v_hat_{source}")
        v_source_cols.append(f"pc__v_source_{source}")
        conf_cols.append(f"pc__confidence_{source}")

    pre_vals = out[pre_cols]
    delta_vals = out[delta_pred_cols]
    delta_v_vals = out[delta_v_cols]
    v_vals = out[v_source_cols]
    conf_vals = out[conf_cols]

    for prefix, vals in [
        ("pc__pred_precurve", pre_vals),
        ("pc__delta_pred", delta_vals),
        ("pc__delta_v", delta_v_vals),
        ("pc__v_source", v_vals),
    ]:
        out[f"{prefix}_mean"] = vals.mean(axis=1)
        out[f"{prefix}_std"] = vals.std(axis=1).fillna(0.0)
        out[f"{prefix}_min"] = vals.min(axis=1)
        out[f"{prefix}_max"] = vals.max(axis=1)
        out[f"{prefix}_range"] = out[f"{prefix}_max"] - out[f"{prefix}_min"]
    out["pc__delta_pred_abs_mean"] = delta_vals.abs().mean(axis=1)
    out["pc__delta_pred_abs_max"] = delta_vals.abs().max(axis=1)
    out["pc__delta_v_abs_mean"] = delta_v_vals.abs().mean(axis=1)
    out["pc__delta_v_abs_max"] = delta_v_vals.abs().max(axis=1)

    pred_mean = pd.to_numeric(df.get("pred_mean", df.get("source_pred_mean", np.nan)), errors="coerce")
    pred_max = pd.to_numeric(df.get("pred_max", df.get("source_pred_max", np.nan)), errors="coerce")
    pred_min = pd.to_numeric(df.get("pred_min", df.get("source_pred_min", np.nan)), errors="coerce")
    out["pc__precurve_vs_original_mean_delta"] = out["pc__pred_precurve_mean"] - pred_mean
    out["pc__precurve_vs_original_max_delta"] = out["pc__pred_precurve_max"] - pred_max
    out["pc__precurve_vs_original_min_delta"] = out["pc__pred_precurve_min"] - pred_min

    dt = pd.to_datetime(df[TIME_COL])
    source_range = pd.to_numeric(df.get("source_pred_range", df.get("pred_range", np.nan)), errors="coerce").fillna(0.0)
    v_mean = out["pc__v_source_mean"].fillna(out["pc__v_source_mean"].median())
    out["rews_mean"] = v_mean
    out["pc__gate_ramp_5_12"] = smooth_band(v_mean, 5.0, 12.0)
    out["pc__gate_ramp_7_10"] = smooth_band(v_mean, 7.0, 10.0, soft=1.0)
    out["pc__gate_disagreement_18_35"] = (
        smooth_step(source_range, 12.0, 18.0) * (1.0 - smooth_step(source_range, 35.0, 45.0))
    )
    out["pc__gate_apr_may_night_evening"] = (
        dt.dt.month.isin([4, 5]) & dt.dt.hour.isin([0, 1, 2, 3, 4, 5, 21, 22, 23])
    ).astype(float)
    out["pc__gate_source_confidence_mean"] = conf_vals.mean(axis=1)
    out["pc__gate_positive_delta_allowed"] = (out["pc__delta_pred_mean"] > 0).astype(float)
    out["pc__gate_negative_delta_allowed"] = (out["pc__delta_pred_mean"] < 0).astype(float)
    out["pc__gate_adaptive_g0_like"] = np.clip(
        np.maximum.reduce(
            [
                out["pc__gate_ramp_5_12"].to_numpy(dtype=float),
                out["pc__gate_disagreement_18_35"].to_numpy(dtype=float),
                out["pc__gate_apr_may_night_evening"].to_numpy(dtype=float),
            ]
        ),
        0.0,
        1.0,
    )

    out["pc__delta_pred_mean_x_gate_ramp_5_12"] = out["pc__delta_pred_mean"] * out["pc__gate_ramp_5_12"]
    out["pc__delta_pred_mean_x_gate_ramp_7_10"] = out["pc__delta_pred_mean"] * out["pc__gate_ramp_7_10"]
    out["pc__delta_pred_mean_x_gate_disagreement_18_35"] = out["pc__delta_pred_mean"] * out["pc__gate_disagreement_18_35"]
    out["pc__delta_pred_max_x_gate_ramp_5_12"] = out["pc__delta_pred_max"] * out["pc__gate_ramp_5_12"]
    out["pc__delta_pred_min_x_gate_ramp_5_12"] = out["pc__delta_pred_min"] * out["pc__gate_ramp_5_12"]
    return out.replace([np.inf, -np.inf], np.nan)


def build_precurve_scalar_features(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    sources: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    x_train = _build_scalar_one(train, sources)
    x_valid = _build_scalar_one(valid, sources).reindex(columns=x_train.columns)
    return x_train, x_valid, {"pc_scalar": list(x_train.columns)}


def _phase_from_series(df: pd.DataFrame, series_cols: list[str], prefix: str) -> pd.DataFrame:
    tmp = df[[TIME_COL] + series_cols].copy()
    phased = add_legacy_e2_source_phase_features(tmp, series_cols, gap_aware=True, gap_quality=False)
    out_cols = {}
    for col in phased.columns:
        if col == TIME_COL or col in series_cols:
            continue
        for series in series_cols:
            marker = f"{series}_"
            if col.startswith(marker):
                suffix = col[len(marker):]
                out_cols[f"{prefix}{series}__{suffix}"] = pd.to_numeric(phased[col], errors="coerce")
                break
    out = pd.DataFrame(out_cols, index=df.index)
    return out.replace([np.inf, -np.inf], np.nan)


def build_precurve_phase_features(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    scalar_train: pd.DataFrame,
    scalar_valid: pd.DataFrame,
    sources: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict]:
    train_work = pd.concat([train[[TIME_COL]].reset_index(drop=True), scalar_train.reset_index(drop=True)], axis=1)
    valid_work = pd.concat([valid[[TIME_COL]].reset_index(drop=True), scalar_valid.reset_index(drop=True)], axis=1)

    minimal = [f"pc__pred_precurve_{s}" for s in sources]
    mirror = minimal + ["pc__pred_precurve_mean", "pc__pred_precurve_max", "pc__pred_precurve_min"]
    delta = [f"pc__delta_pred_{s}" for s in sources] + ["pc__delta_pred_mean", "pc__delta_pred_max", "pc__delta_pred_min"]
    windspace = ["pc__pred_windspace"] if "pc__pred_windspace" in scalar_train.columns else []

    groups = {
        "pc_phase_minimal": minimal,
        "pc_phase_mirror": mirror,
        "pc_phase_delta": delta,
        "pc_phase_windspace": windspace,
    }
    train_groups: dict[str, pd.DataFrame] = {}
    valid_groups: dict[str, pd.DataFrame] = {}
    feature_groups: dict[str, list[str]] = {}
    for group, cols in groups.items():
        cols = [c for c in cols if c in train_work.columns and c in valid_work.columns]
        if not cols:
            train_groups[group] = pd.DataFrame(index=train.index)
            valid_groups[group] = pd.DataFrame(index=valid.index)
            feature_groups[group] = []
            continue
        train_groups[group] = _phase_from_series(train_work, cols, "pcphase__")
        valid_groups[group] = _phase_from_series(valid_work, cols, "pcphase__").reindex(columns=train_groups[group].columns)
        feature_groups[group] = list(train_groups[group].columns)
    return train_groups, valid_groups, feature_groups


def add_windspace_candidates(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    scalar_train: pd.DataFrame,
    scalar_valid: pd.DataFrame,
    sources: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    x_train = scalar_train.copy()
    x_valid = scalar_valid.copy()
    v_cols = [f"pc__v_adjusted_{s}" for s in sources if f"pc__v_adjusted_{s}" in x_train.columns and f"pc__v_adjusted_{s}" in x_valid.columns]
    if not v_cols or farm_power_mw_from_speed is None:
        x_train["pc__pred_windspace"] = x_train["pc__pred_precurve_mean"]
        x_valid["pc__pred_windspace"] = x_valid["pc__pred_precurve_mean"]
        x_train["pc__pred_windspace_regime"] = x_train["pc__pred_windspace"]
        x_valid["pc__pred_windspace_regime"] = x_valid["pc__pred_windspace"]
        return x_train, x_valid, {
            "pc_windspace": ["pc__pred_windspace", "pc__pred_windspace_regime"],
            "windspace_status": "fallback_precurve_mean",
            "windspace_target_derived_fit": False,
        }

    v_train = x_train[v_cols].astype(float).replace([np.inf, -np.inf], np.nan)
    v_valid = x_valid[v_cols].astype(float).replace([np.inf, -np.inf], np.nan)
    med = v_train.median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    v_train = v_train.fillna(med)
    v_valid = v_valid.fillna(med)

    prior_by_source = np.array([SOURCE_PRECURVE_CONFIDENCE.get(s, 0.70) for s in sources], dtype=float)
    prior_by_source = prior_by_source[: len(v_cols)]
    if prior_by_source.sum() <= 0:
        prior_by_source = np.ones(len(v_cols), dtype=float)
    weights_arr = prior_by_source / prior_by_source.sum()
    v_stack_train = v_train.to_numpy(dtype=float) @ weights_arr
    v_stack_valid = v_valid.to_numpy(dtype=float) @ weights_arr
    weights = dict(zip(v_cols, weights_arr.tolist()))

    active_train = np.full(len(x_train), 26.0)
    active_valid = np.full(len(x_valid), 26.0)
    x_train["pc__pred_windspace"] = clip_power(farm_power_mw_from_speed(v_stack_train, active_train))
    x_valid["pc__pred_windspace"] = clip_power(farm_power_mw_from_speed(v_stack_valid, active_valid))
    x_train["pc__pred_windspace_minus_champion"] = x_train["pc__pred_windspace"] - train["champion_pred_mw"].to_numpy(dtype=float)
    x_valid["pc__pred_windspace_minus_champion"] = x_valid["pc__pred_windspace"] - valid["champion_pred_mw"].to_numpy(dtype=float)
    x_train["pc__pred_windspace_minus_original_mean"] = x_train["pc__pred_windspace"] - train["source_pred_mean"].to_numpy(dtype=float)
    x_valid["pc__pred_windspace_minus_original_mean"] = x_valid["pc__pred_windspace"] - valid["source_pred_mean"].to_numpy(dtype=float)
    x_train["pc__pred_windspace_x_gate_ramp"] = x_train["pc__pred_windspace"] * x_train["pc__gate_ramp_5_12"]
    x_valid["pc__pred_windspace_x_gate_ramp"] = x_valid["pc__pred_windspace"] * x_valid["pc__gate_ramp_5_12"]

    x_train["pc__pred_windspace_regime"] = x_train["pc__pred_windspace"]
    x_valid["pc__pred_windspace_regime"] = x_valid["pc__pred_windspace"]
    regime_info = {
        "windspace_regime_weighted": False,
        "windspace_target_derived_fit": False,
        "windspace_regime_reason": "disabled: target-derived inverse labels are not allowed in stacker feature construction",
    }
    return x_train, x_valid, {
        "pc_windspace": [
            "pc__pred_windspace",
            "pc__pred_windspace_minus_champion",
            "pc__pred_windspace_minus_original_mean",
            "pc__pred_windspace_x_gate_ramp",
            "pc__pred_windspace_regime",
        ],
        "windspace_status": "ok",
        "windspace_weights": weights,
        **regime_info,
    }
