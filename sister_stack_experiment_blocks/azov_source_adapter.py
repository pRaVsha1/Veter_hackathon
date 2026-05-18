from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_VENDOR = _THIS_DIR / "vendor"
if _DEFAULT_VENDOR.exists() and str(_DEFAULT_VENDOR) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_VENDOR))

from azov_big5_core import EXPERIMENTS, fit_peak_correction_big5  # type: ignore  # noqa: E402
from azov_exp_core import FARM_CAPACITY_MW, TARGET_COL, TIME_COL  # type: ignore  # noqa: E402


def _file_sha1(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:12]


def _config_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def _source_cache_path(source_dir: Path, source: str, train_csv: str | Path, valid_csv: str | Path, model_cfg: dict[str, Any]) -> Path:
    cache_dir = source_dir.parent / "_per_source_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    relevant = {
        "source": source,
        "train_sha1": _file_sha1(train_csv),
        "valid_sha1": _file_sha1(valid_csv),
        "experiment": model_cfg.get("experiment", "exp25_peak_correction_phase_v2"),
        "iterations": int(model_cfg.get("iterations", 1600)),
        "final_iterations": int(model_cfg.get("final_iterations", 430)),
        "peak_iterations": int(model_cfg.get("peak_iterations", 800)),
        "auto_select_iterations": bool(model_cfg.get("auto_select_iterations", False)),
        "auto_select_peak_iterations": model_cfg.get("auto_select_peak_iterations"),
        "auto_iteration_train_frac": float(model_cfg.get("auto_iteration_train_frac", 0.80)),
        "auto_iteration_od_wait": int(model_cfg.get("auto_iteration_od_wait", 200)),
        "auto_iteration_min_iterations": int(model_cfg.get("auto_iteration_min_iterations", 50)),
        "oof_folds": int(model_cfg.get("folds", model_cfg.get("oof_folds", 5))),
        "learning_rate": float(model_cfg.get("learning_rate", 0.03)),
        "depth": int(model_cfg.get("depth", 8)),
        "random_seed": int(model_cfg.get("random_seed", 42)),
        "max_train_rows": model_cfg.get("max_train_rows"),
        "max_test_rows": model_cfg.get("max_test_rows"),
    }
    return cache_dir / f"{source}_{_config_hash(relevant)}.npz"


def _write_outputs_from_cache(cache_path: Path, source: str, source_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    data = np.load(cache_path, allow_pickle=True)
    train_time = pd.to_datetime(data["train_time"].astype(str))
    valid_time = pd.to_datetime(data["valid_time"].astype(str))
    y_train = data["y_train"].astype(float)
    oof_base = np.clip(data["oof_base"].astype(float), 0.0, FARM_CAPACITY_MW)
    valid_base = np.clip(data["valid_base"].astype(float), 0.0, FARM_CAPACITY_MW)
    valid_peak_add = data["valid_peak_add"].astype(float)
    valid_final = np.clip(data["valid_final"].astype(float), 0.0, FARM_CAPACITY_MW)
    meta = json.loads(str(data["meta"].item())) if "meta" in data.files else {}

    oof_path = source_dir / "oof.csv"
    valid_path = source_dir / "valid.csv"
    pd.DataFrame({TIME_COL: train_time, TARGET_COL: y_train, f"pred_{source}": oof_base}).to_csv(oof_path, index=False)
    pd.DataFrame(
        {
            TIME_COL: valid_time,
            f"pred_{source}": valid_base,
            f"peak_add_{source}": valid_peak_add,
            f"final_pred_{source}": valid_final,
        }
    ).to_csv(valid_path, index=False)
    return oof_path, valid_path, meta


def _run_exp25_once(
    source: str,
    train_csv: str | Path,
    valid_csv: str | Path,
    source_dir: Path,
    model_cfg: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    exp_name = model_cfg.get("experiment", "exp25_peak_correction_phase_v2")
    if exp_name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment: {exp_name}. Available={list(EXPERIMENTS)}")

    cfg = copy.deepcopy(EXPERIMENTS[exp_name])
    if "peak_iterations" in model_cfg and hasattr(cfg, "peak_iterations"):
        cfg.peak_iterations = int(model_cfg["peak_iterations"])
    if "peak_lambda" in model_cfg and hasattr(cfg, "peak_lambda"):
        cfg.peak_lambda = float(model_cfg["peak_lambda"])
    if "peak_prob_threshold" in model_cfg and hasattr(cfg, "peak_prob_threshold"):
        cfg.peak_prob_threshold = float(model_cfg["peak_prob_threshold"])

    work_dir = source_dir / "exp25_once"
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{source}] one-pass exp25: internal OOF + full valid prediction")
    diag = fit_peak_correction_big5(
        train_csv=train_csv,
        test_csv=valid_csv,
        out_dir=work_dir,
        cfg=cfg,
        iterations=int(model_cfg.get("iterations", 1600)),
        final_iterations=int(model_cfg.get("final_iterations", 430)),
        learning_rate=float(model_cfg.get("learning_rate", 0.03)),
        depth=int(model_cfg.get("depth", 8)),
        random_seed=int(model_cfg.get("random_seed", 42)),
        max_train_rows=model_cfg.get("max_train_rows"),
        max_test_rows=model_cfg.get("max_test_rows"),
        verbose=int(model_cfg.get("verbose", 200)),
        oof_folds=int(model_cfg.get("folds", model_cfg.get("oof_folds", 5))),
        auto_select_iterations=bool(model_cfg.get("auto_select_iterations", False)),
        auto_select_peak_iterations=model_cfg.get("auto_select_peak_iterations"),
        auto_iteration_train_frac=float(model_cfg.get("auto_iteration_train_frac", 0.80)),
        auto_iteration_od_wait=int(model_cfg.get("auto_iteration_od_wait", 200)),
        auto_iteration_min_iterations=int(model_cfg.get("auto_iteration_min_iterations", 50)),
    )

    train_oof = pd.read_csv(work_dir / "train_predictions_oof.csv")
    valid_full = pd.read_csv(work_dir / "test_predictions_full.csv")
    for df in [train_oof, valid_full]:
        df[TIME_COL] = pd.to_datetime(df[TIME_COL])

    pred_col = f"pred_{source}"
    oof_path = source_dir / "oof.csv"
    valid_path = source_dir / "valid.csv"

    oof_out = pd.DataFrame(
        {
            TIME_COL: train_oof[TIME_COL].values,
            TARGET_COL: train_oof[TARGET_COL].astype(float).values,
            pred_col: np.clip(train_oof["oof_base_prediction_mw"].astype(float).values, 0.0, FARM_CAPACITY_MW),
        }
    )
    oof_out.to_csv(oof_path, index=False)

    valid_out = pd.DataFrame(
        {
            TIME_COL: valid_full[TIME_COL].values,
            pred_col: np.clip(valid_full["base_prediction_mw"].astype(float).values, 0.0, FARM_CAPACITY_MW),
            f"peak_add_{source}": valid_full.get("peak_add_mw", pd.Series(np.zeros(len(valid_full)))).astype(float).values,
            f"final_pred_{source}": np.clip(valid_full["prediction_mw"].astype(float).values, 0.0, FARM_CAPACITY_MW),
        }
    )
    valid_out.to_csv(valid_path, index=False)

    y = oof_out[TARGET_COL].astype(float).values
    p = oof_out[pred_col].astype(float).values
    oof_mae = float(np.mean(np.abs(y - p)))
    diag = dict(diag)
    diag.update(
        {
            "source": source,
            "oof_path": str(oof_path),
            "valid_path": str(valid_path),
            "source_oof_base_mae_mw": oof_mae,
            "source_oof_base_nmae_pct": oof_mae / FARM_CAPACITY_MW * 100.0,
        }
    )
    with open(source_dir / "source_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
    return oof_path, valid_path, diag


def _save_cache(cache_path: Path, source: str, oof_path: Path, valid_path: Path, diag: dict[str, Any]) -> None:
    oof = pd.read_csv(oof_path, parse_dates=[TIME_COL])
    val = pd.read_csv(valid_path, parse_dates=[TIME_COL])
    pred_col = f"pred_{source}"
    np.savez_compressed(
        cache_path,
        train_time=oof[TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S").astype(str).values,
        valid_time=val[TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S").astype(str).values,
        y_train=oof[TARGET_COL].astype(float).values,
        oof_base=oof[pred_col].astype(float).values,
        valid_base=val[pred_col].astype(float).values,
        valid_peak_add=val.get(f"peak_add_{source}", pd.Series(np.zeros(len(val)))).astype(float).values,
        valid_final=val.get(f"final_pred_{source}", val[pred_col]).astype(float).values,
        meta=json.dumps(diag, ensure_ascii=False),
    )


def run_source_model(
    source: str,
    train_csv: str | Path,
    valid_csv: str | Path,
    out_dir: str | Path,
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    source_dir = out_dir / source
    source_dir.mkdir(parents=True, exist_ok=True)

    cache_path = _source_cache_path(source_dir, source, train_csv, valid_csv, model_cfg)
    reuse_cache = bool(model_cfg.get("reuse_per_source_cache", True))

    if reuse_cache and cache_path.exists():
        print(f"[{source}] reuse per-source cache: {cache_path}")
        oof_path, valid_path, meta = _write_outputs_from_cache(cache_path, source, source_dir)
        return {
            "source": source,
            "oof_path": str(oof_path),
            "valid_path": str(valid_path),
            "cache_path": str(cache_path),
            "reused": True,
            "diagnostics": meta,
        }

    oof_path, valid_path, diag = _run_exp25_once(source, train_csv, valid_csv, source_dir, model_cfg)
    if reuse_cache:
        _save_cache(cache_path, source, oof_path, valid_path, diag)
        print(f"[{source}] saved per-source cache: {cache_path}")

    return {
        "source": source,
        "oof_path": str(oof_path),
        "valid_path": str(valid_path),
        "cache_path": str(cache_path),
        "reused": False,
        "diagnostics": diag,
    }
