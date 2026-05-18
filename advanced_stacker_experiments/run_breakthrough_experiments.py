from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import NearestNeighbors

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from advanced_stacker_experiments.run_advanced_stacker_experiments import (  # noqa: E402
    FARM_CAPACITY_MW,
    REPAIR_COL,
    SUBMISSION_COL,
    TARGET_COL,
    TIME_COL,
    read_source_predictions,
)
from wind_delta_experiments.power_curve_utils import farm_power_mw_from_speed  # noqa: E402
from wind_delta_experiments.run_wind_delta_experiments import (  # noqa: E402
    SOURCE_ALIASES,
    load_raw_source,
    source_feature_frame,
)

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


DEFAULT_SISTER_STACK_DIR = "sister_stacking_best_7517_solution_20260516_02/data/sister_stack"
DEFAULT_WIND_DELTA_DIR = "data/sister_stack/runs/wind_delta"
DEFAULT_BASELINE = "WD54_blend_with_champion_a015"
OLD_CHAMPION_ID = "WD00_fixed_best_reference"
PRECURVE_ID = "WD30_histgbm_delta_per_source"
PRECURVE_STACK_ID = "WD40_four_precurve_predictions_e2ridge"


def resolve_sources(text: str) -> list[str]:
    out = []
    for part in text.replace(",", " ").split():
        key = part.strip()
        if not key:
            continue
        out.append(SOURCE_ALIASES.get(key, key))
    return out


def parse_experiments(values) -> list[str]:
    if not values:
        return [
            "BT90",
            "BT10",
            "BT11",
            "BT12",
            "BT20",
            "BT21",
            "BT22",
            "BT30",
            "BT31",
            "BT32",
            "BT40",
            "BT41",
            "BT42",
            "BT50",
            "BT51",
            "BT52",
            "BT60",
            "BT61",
            "BT62",
            "BT70",
            "BT71",
            "BT91",
        ]
    if isinstance(values, str):
        values = [values]
    text = " ".join(values)
    return [x.strip() for x in text.replace(",", " ").split() if x.strip()]


def nmae_pct(y_true, pred) -> float:
    return mean_absolute_error(y_true, pred) / FARM_CAPACITY_MW * 100.0


def clip_power(x) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float), 0.0, FARM_CAPACITY_MW)


def smooth_step(x, lo, hi):
    x = np.asarray(x, dtype=float)
    if hi <= lo:
        return (x >= hi).astype(float)
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_band(x, lo, hi, soft=2.0):
    return smooth_step(x, lo - soft, lo) * (1.0 - smooth_step(x, hi, hi + soft))


def safe_shift_by_hours(df: pd.DataFrame, col: str, periods: int) -> pd.Series:
    s = df[col].shift(periods)
    dt = pd.to_datetime(df[TIME_COL])
    if periods > 0:
        ok = (dt - dt.shift(periods)) == pd.Timedelta(hours=periods)
    elif periods < 0:
        ok = (dt.shift(-periods) - dt) == pd.Timedelta(hours=-periods)
    else:
        ok = pd.Series(True, index=df.index)
    return s.where(ok, np.nan)


def weighted_median(values, weights) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not m.any():
        return 0.0
    v = values[m]
    w = weights[m]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    return float(v[np.searchsorted(np.cumsum(w), 0.5 * w.sum())])


def weighted_mean(values, weights) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not m.any():
        return 0.0
    return float(np.average(values[m], weights=weights[m]))


def capped_add(base, correction, cap_low, cap_high):
    corr = np.clip(np.asarray(correction, dtype=float), cap_low, cap_high)
    return clip_power(np.asarray(base, dtype=float) + corr)


def blocked_folds(n: int, folds: int = 5, purge: int = 6):
    idx = np.arange(n)
    blocks = np.array_split(idx, folds)
    for block in blocks:
        train_mask = np.ones(n, dtype=bool)
        lo = max(0, int(block[0]) - purge)
        hi = min(n, int(block[-1]) + purge + 1)
        train_mask[lo:hi] = False
        yield idx[train_mask], block


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_submission(pred, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "submission.csv"
    pd.DataFrame({SUBMISSION_COL: clip_power(pred)}).to_csv(
        path, index=False, lineterminator="\n", float_format="%.6f"
    )
    return path


def load_wd_artifact(wind_delta_dir: Path, experiment_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = wind_delta_dir / experiment_id
    train_path = root / "train_predictions.csv"
    valid_path = root / "valid_predictions_full.csv"
    if not train_path.exists() or not valid_path.exists():
        raise FileNotFoundError(
            f"Missing wind-delta artifact for {experiment_id}: {root}. "
            "Run wind_delta_experiments first."
        )
    train = pd.read_csv(train_path)
    valid = pd.read_csv(valid_path)
    train[TIME_COL] = pd.to_datetime(train[TIME_COL])
    valid[TIME_COL] = pd.to_datetime(valid[TIME_COL])
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def aligned_artifact_values(left: pd.DataFrame, artifact: pd.DataFrame, col: str, artifact_name: str) -> np.ndarray:
    if col not in artifact.columns:
        raise KeyError(f"{artifact_name} has no required column {col}")
    piece = artifact[[TIME_COL, col]].copy()
    piece["_artifact_row_present"] = 1
    aligned = left[[TIME_COL]].merge(piece, on=TIME_COL, how="left", sort=False)
    if aligned["_artifact_row_present"].isna().any():
        missing = int(aligned["_artifact_row_present"].isna().sum())
        raise ValueError(f"{artifact_name}:{col} cannot be aligned by {TIME_COL}; missing rows={missing}")
    return aligned[col].astype(float).to_numpy()


def aggregate_raw(raw_by_source: dict[str, pd.DataFrame], sources: list[str]) -> pd.DataFrame:
    base = raw_by_source[sources[0]][[TIME_COL]].copy()
    out = base.copy()

    def stack_col(col: str):
        vals = []
        for source in sources:
            raw = raw_by_source[source]
            if col in raw.columns:
                vals.append(pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float))
        if not vals:
            return None
        return np.vstack(vals)

    aggregate_cols = [
        "v_source_ms",
        "rews_raw",
        "wind_speed_10m",
        "wind_speed_80m",
        "wind_speed_120m",
        "wind_speed_180m",
        "wind_gusts_10m",
        "temperature_80m",
        "temperature_120m",
        "pressure_msl",
        "air_density",
        "shear_10_80",
        "shear_80_120",
        "rain",
        "showers",
        "snowfall",
        "cloud_cover_low",
    ]
    name_map = {"v_source_ms": "rews", "wind_gusts_10m": "gusts"}
    for col in aggregate_cols:
        arr = stack_col(col)
        if arr is None:
            continue
        name = name_map.get(col, col)
        out[f"{name}_mean"] = np.nanmean(arr, axis=0)
        out[f"{name}_std"] = np.nanstd(arr, axis=0)
        out[f"{name}_min"] = np.nanmin(arr, axis=0)
        out[f"{name}_max"] = np.nanmax(arr, axis=0)
        out[f"{name}_range"] = out[f"{name}_max"] - out[f"{name}_min"]

    dir_arr = stack_col("wind_direction_80m")
    if dir_arr is not None:
        rad = np.deg2rad(dir_arr)
        sin_m = np.nanmean(np.sin(rad), axis=0)
        cos_m = np.nanmean(np.cos(rad), axis=0)
        deg = (np.rad2deg(np.arctan2(sin_m, cos_m)) + 360.0) % 360.0
        out["direction_sin_mean"] = sin_m
        out["direction_cos_mean"] = cos_m
        out["direction_deg_mean"] = deg
        out["direction_sector"] = np.floor(deg / 22.5).astype(float)

    first = raw_by_source[sources[0]]
    if "active_turbines" in first.columns:
        active = pd.to_numeric(first["active_turbines"], errors="coerce").fillna(26.0)
        out["active_turbines"] = active.to_numpy(dtype=float)
        out["repair_count"] = 26.0 - out["active_turbines"]
        out["repair_fraction"] = out["repair_count"] / 26.0
        out["available_capacity_mw"] = out["active_turbines"] * (FARM_CAPACITY_MW / 26.0)
    elif REPAIR_COL in first.columns:
        repair = pd.to_numeric(first[REPAIR_COL], errors="coerce").fillna(0.0).clip(0.0, 26.0)
        out["repair_count"] = repair.to_numpy(dtype=float)
        out["repair_fraction"] = out["repair_count"] / 26.0
        out["active_turbines"] = 26.0 - out["repair_count"]
        out["available_capacity_mw"] = out["active_turbines"] * (FARM_CAPACITY_MW / 26.0)
    else:
        out["active_turbines"] = 26.0
        out["repair_count"] = 0.0
        out["repair_fraction"] = 0.0
        out["available_capacity_mw"] = FARM_CAPACITY_MW

    out["temp_delta_120_80_mean"] = out.get("temperature_120m_mean", np.nan) - out.get("temperature_80m_mean", np.nan)
    out["wind_180_minus_80_mean"] = out.get("wind_speed_180m_mean", np.nan) - out.get("wind_speed_80m_mean", np.nan)
    return out


def add_source_disagreement(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    vals = out[pred_cols].astype(float)
    out["source_pred_mean"] = vals.mean(axis=1)
    out["source_pred_std"] = vals.std(axis=1).fillna(0.0)
    out["source_pred_min"] = vals.min(axis=1)
    out["source_pred_max"] = vals.max(axis=1)
    out["source_pred_range"] = out["source_pred_max"] - out["source_pred_min"]
    out["source_argmax"] = np.argmax(vals.to_numpy(), axis=1).astype(float)
    out["source_argmin"] = np.argmin(vals.to_numpy(), axis=1).astype(float)
    return out


def build_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out[TIME_COL])
    out["month"] = dt.dt.month.astype(float)
    out["hour"] = dt.dt.hour.astype(float)
    out["year"] = dt.dt.year.astype(float)
    out["dayofyear"] = dt.dt.dayofyear.astype(float)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["is_q1"] = out["month"].isin([1, 2, 3]).astype(float)
    out["is_apr_may"] = out["month"].isin([4, 5]).astype(float)
    out["is_may"] = (out["month"] == 5).astype(float)
    out["is_night_evening"] = out["hour"].isin([0, 1, 2, 3, 4, 5, 21, 22, 23]).astype(float)
    out["is_apr_may_night_evening"] = (out["is_apr_may"] * out["is_night_evening"]).astype(float)
    rews = pd.to_numeric(out.get("rews_mean", np.nan), errors="coerce")
    rng = pd.to_numeric(out.get("source_pred_range", np.nan), errors="coerce")
    out["is_ramp_7_10"] = ((rews >= 7.0) & (rews < 10.0)).astype(float)
    out["is_rews_5_12"] = ((rews >= 5.0) & (rews < 12.0)).astype(float)
    out["is_disagreement_18_35"] = ((rng >= 18.0) & (rng < 35.0)).astype(float)
    out["is_high_source_range"] = (rng >= 35.0).astype(float)
    out["rews_bin"] = pd.cut(
        rews, [-1, 5, 7, 10, 12, 18, 100], labels=False, include_lowest=True
    ).astype(float)
    out["disagreement_bin"] = pd.cut(
        rng, [-1, 10, 18, 35, 1000], labels=False, include_lowest=True
    ).astype(float)
    out["month_group"] = np.select(
        [out["month"].isin([1, 2, 3]), out["month"].isin([4, 5]), out["month"].isin([11, 12])],
        [0, 1, 2],
        default=3,
    ).astype(float)
    out["hour_group"] = np.select(
        [out["hour"].between(0, 5), out["hour"].between(6, 11), out["hour"].between(12, 17)],
        [0, 1, 2],
        default=3,
    ).astype(float)
    out["ramp_gate"] = smooth_band(rews.fillna(0.0), 5.0, 12.0)
    out["disagreement_gate"] = smooth_step(rng.fillna(0.0), 10.0, 18.0) * (
        1.0 - smooth_step(rng.fillna(0.0), 35.0, 45.0)
    )
    out["not_high_wind_gate"] = 1.0 - smooth_step(rews.fillna(0.0), 12.5, 14.5)
    out["apr_may_night_boost_gate"] = np.clip(out["ramp_gate"] * (1.0 + 0.5 * out["is_apr_may_night_evening"]), 0.0, 1.0)
    out["is_hidden_peak_candidate"] = (
        (out.get("source_pred_max", 0.0) - out.get("pred_baseline_mw", 0.0) > 8.0)
        & (rng > 10.0)
        & (rews > 5.0)
    ).astype(float)
    out["is_dip_candidate"] = (
        (out.get("pred_baseline_mw", 0.0) > 45.0)
        & (out.get("source_pred_mean", 0.0) < out.get("pred_baseline_mw", 0.0) - 5.0)
        & (rews > 8.0)
    ).astype(float)
    return out


def build_slice_masks(df: pd.DataFrame, baseline_col="pred_baseline_mw") -> dict[str, np.ndarray]:
    dt = pd.to_datetime(df[TIME_COL])
    rews = pd.to_numeric(df.get("rews_mean", np.nan), errors="coerce")
    rng = pd.to_numeric(df.get("source_pred_range", np.nan), errors="coerce")
    masks = {
        "full_oof": np.ones(len(df), dtype=bool),
        "q1_2024": ((dt.dt.year == 2024) & dt.dt.month.isin([1, 2, 3])).to_numpy(),
        "q1_2025": ((dt.dt.year == 2025) & dt.dt.month.isin([1, 2, 3])).to_numpy(),
        "apr_may_2024": ((dt.dt.year == 2024) & dt.dt.month.isin([4, 5])).to_numpy(),
        "apr_may_2025": ((dt.dt.year == 2025) & dt.dt.month.isin([4, 5])).to_numpy(),
        "may_only": (dt.dt.month == 5).to_numpy(),
        "apr_may_night_evening": (dt.dt.month.isin([4, 5]) & dt.dt.hour.isin([0, 1, 2, 3, 4, 5, 21, 22, 23])).to_numpy(),
        "rews_5_7": ((rews >= 5) & (rews < 7)).fillna(False).to_numpy(),
        "rews_7_10": ((rews >= 7) & (rews < 10)).fillna(False).to_numpy(),
        "rews_10_12": ((rews >= 10) & (rews < 12)).fillna(False).to_numpy(),
        "rews_12_18": ((rews >= 12) & (rews < 18)).fillna(False).to_numpy(),
        "source_disagreement_0_10": ((rng >= 0) & (rng < 10)).fillna(False).to_numpy(),
        "source_disagreement_10_18": ((rng >= 10) & (rng < 18)).fillna(False).to_numpy(),
        "source_disagreement_18_35": ((rng >= 18) & (rng < 35)).fillna(False).to_numpy(),
        "source_disagreement_35_plus": (rng >= 35).fillna(False).to_numpy(),
    }
    if TARGET_COL in df.columns and baseline_col in df.columns:
        y = pd.to_numeric(df[TARGET_COL], errors="coerce")
        base = pd.to_numeric(df[baseline_col], errors="coerce")
        masks["hidden_peak_candidates"] = (((y >= 70) & (y - base >= 18)) | ((y - base >= 25) & (rng >= 10))).fillna(False).to_numpy()
        masks["overprediction_dip_candidates"] = (((y <= 10) & (base >= 45)) | ((y - base <= -25) & (df.get("source_pred_mean", 0) >= 45))).fillna(False).to_numpy()
        masks["high_wind_low_output_candidates"] = ((y <= 20) & (rews >= 12)).fillna(False).to_numpy()
    else:
        masks["hidden_peak_candidates"] = pd.to_numeric(df.get("is_hidden_peak_candidate", 0), errors="coerce").fillna(0).to_numpy(dtype=bool)
        masks["overprediction_dip_candidates"] = pd.to_numeric(df.get("is_dip_candidate", 0), errors="coerce").fillna(0).to_numpy(dtype=bool)
        masks["high_wind_low_output_candidates"] = ((rews >= 12) & (df.get("pred_baseline_mw", 0) <= 35)).fillna(False).to_numpy()
    return masks


def evaluate_prediction(df: pd.DataFrame, pred_col: str, experiment: str, baseline_col="pred_baseline_mw") -> pd.DataFrame:
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").to_numpy(dtype=float)
    pred = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(dtype=float)
    base = pd.to_numeric(df[baseline_col], errors="coerce").to_numpy(dtype=float)
    corr = pred - base
    rows = []
    for name, mask in build_slice_masks(df, baseline_col).items():
        mask = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(pred)
        if not mask.any():
            continue
        c = corr[mask]
        abs_c = np.abs(c)
        row = {
            "experiment": experiment,
            "slice": name,
            "rows": int(mask.sum()),
            "mae_mw": float(mean_absolute_error(y[mask], pred[mask])),
            "nmae_pct": float(nmae_pct(y[mask], pred[mask])),
            "bias_mw": float(np.mean(y[mask] - pred[mask])),
            "underprediction_rate": float(np.mean(y[mask] > pred[mask])),
            "correction_mean": float(np.mean(c)),
            "correction_abs_p50": float(np.nanpercentile(abs_c, 50)),
            "correction_abs_p90": float(np.nanpercentile(abs_c, 90)),
            "correction_abs_p95": float(np.nanpercentile(abs_c, 95)),
            "correction_abs_max": float(np.nanmax(abs_c)),
            "changed_rows_share": float(np.mean(abs_c > 1e-6)),
            "baseline_mae_mw": float(mean_absolute_error(y[mask], base[mask])),
            "delta_mae_mw": float(mean_absolute_error(y[mask], pred[mask]) - mean_absolute_error(y[mask], base[mask])),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def risk_score(metrics: pd.DataFrame) -> float:
    if metrics.empty:
        return 999.0
    full = metrics[metrics["slice"] == "full_oof"].iloc[0]
    q1 = metrics[metrics["slice"].isin(["q1_2024", "q1_2025"])]
    ramp = metrics[metrics["slice"] == "rews_7_10"]
    dis = metrics[metrics["slice"] == "source_disagreement_18_35"]
    q1_worst = max(0.0, float(q1["delta_mae_mw"].max())) if not q1.empty else 0.0
    ramp_gain = max(0.0, -float(ramp["delta_mae_mw"].iloc[0])) if not ramp.empty else 0.0
    dis_gain = max(0.0, -float(dis["delta_mae_mw"].iloc[0])) if not dis.empty else 0.0
    return float(
        2.0 * max(0.0, full["correction_abs_p95"] - 8.0) / 8.0
        + 1.5 * abs(full["correction_mean"]) / 2.0
        + full["changed_rows_share"]
        + 2.0 * q1_worst / max(FARM_CAPACITY_MW, 1e-9)
        - ramp_gain / max(FARM_CAPACITY_MW, 1e-9)
        - dis_gain / max(FARM_CAPACITY_MW, 1e-9)
    )


@dataclass
class RunContext:
    sister_stack_dir: Path
    wind_delta_dir: Path
    out_dir: Path
    sources: list[str]
    pred_cols: list[str]
    train: pd.DataFrame
    valid: pd.DataFrame
    raw_train: dict[str, pd.DataFrame]
    raw_valid: dict[str, pd.DataFrame]
    train_candidates: dict[str, np.ndarray] = field(default_factory=dict)
    valid_candidates: dict[str, np.ndarray] = field(default_factory=dict)
    train_event_cache: dict[str, np.ndarray] = field(default_factory=dict)
    valid_event_cache: dict[str, np.ndarray] = field(default_factory=dict)


def load_context(args) -> RunContext:
    sister_stack_dir = Path(args.sister_stack_dir)
    wind_delta_dir = Path(args.wind_delta_dir)
    sources = resolve_sources(args.sources)
    base_train, base_valid, pred_cols = read_source_predictions(sister_stack_dir, sources)
    base_train[TIME_COL] = pd.to_datetime(base_train[TIME_COL])
    base_valid[TIME_COL] = pd.to_datetime(base_valid[TIME_COL])
    # Keep the native row order from base_predictions. The valid split is intentionally
    # reverse-chronological, and Kaggle/leaderboard submissions expect that exact order.
    base_train = add_source_disagreement(base_train.reset_index(drop=True), pred_cols)
    base_valid = add_source_disagreement(base_valid.reset_index(drop=True), pred_cols)

    raw_train = {s: load_raw_source(sister_stack_dir, s, "train") for s in sources}
    raw_valid = {s: load_raw_source(sister_stack_dir, s, "valid") for s in sources}
    agg_train = aggregate_raw(raw_train, sources)
    agg_valid = aggregate_raw(raw_valid, sources)

    train = base_train.merge(agg_train, on=TIME_COL, how="left", sort=False)
    valid = base_valid.merge(agg_valid, on=TIME_COL, how="left", sort=False)

    wd00_train, wd00_valid = load_wd_artifact(wind_delta_dir, OLD_CHAMPION_ID)
    baseline_train, baseline_valid = load_wd_artifact(wind_delta_dir, args.baseline)
    wd40_train, wd40_valid = load_wd_artifact(wind_delta_dir, PRECURVE_STACK_ID)
    wd30_train, wd30_valid = load_wd_artifact(wind_delta_dir, PRECURVE_ID)

    train["pred_wd00_mw"] = aligned_artifact_values(train, wd00_train, "prediction_mw", OLD_CHAMPION_ID)
    valid["pred_wd00_mw"] = aligned_artifact_values(valid, wd00_valid, "prediction_mw", OLD_CHAMPION_ID)
    train["pred_baseline_mw"] = aligned_artifact_values(train, baseline_train, "prediction_mw", args.baseline)
    valid["pred_baseline_mw"] = aligned_artifact_values(valid, baseline_valid, "prediction_mw", args.baseline)
    train["pred_wd40_mw"] = aligned_artifact_values(train, wd40_train, "prediction_mw", PRECURVE_STACK_ID)
    valid["pred_wd40_mw"] = aligned_artifact_values(valid, wd40_valid, "prediction_mw", PRECURVE_STACK_ID)

    for exp_id in ["WD54_blend_with_champion_a010", "WD54_blend_with_champion_a015", "WD54_blend_with_champion_a020"]:
        try:
            tr, va = load_wd_artifact(wind_delta_dir, exp_id)
            train[f"pred_{exp_id}"] = aligned_artifact_values(train, tr, "prediction_mw", exp_id)
            valid[f"pred_{exp_id}"] = aligned_artifact_values(valid, va, "prediction_mw", exp_id)
        except FileNotFoundError:
            pass

    for source in sources:
        for prefix in ["pred_precurve", "delta_v_label", "delta_v_hat", "v_adj", "v_source"]:
            col_mw = f"{prefix}_{source}_mw"
            col_ms = f"{prefix}_{source}_ms"
            for col in [col_mw, col_ms]:
                if col in wd30_train.columns:
                    train[col] = aligned_artifact_values(train, wd30_train, col, PRECURVE_ID)
                if col in wd30_valid.columns:
                    valid[col] = aligned_artifact_values(valid, wd30_valid, col, PRECURVE_ID)
    pre_cols = [f"pred_precurve_{s}_mw" for s in sources if f"pred_precurve_{s}_mw" in train.columns]
    if pre_cols:
        train["precurve_mean"] = train[pre_cols].mean(axis=1)
        valid["precurve_mean"] = valid[pre_cols].mean(axis=1)
        train["precurve_std"] = train[pre_cols].std(axis=1).fillna(0.0)
        valid["precurve_std"] = valid[pre_cols].std(axis=1).fillna(0.0)
        train["precurve_min"] = train[pre_cols].min(axis=1)
        valid["precurve_min"] = valid[pre_cols].min(axis=1)
        train["precurve_max"] = train[pre_cols].max(axis=1)
        valid["precurve_max"] = valid[pre_cols].max(axis=1)
        train["precurve_range"] = train["precurve_max"] - train["precurve_min"]
        valid["precurve_range"] = valid["precurve_max"] - valid["precurve_min"]

    train = build_regime_features(train)
    valid = build_regime_features(valid)
    ctx = RunContext(
        sister_stack_dir=sister_stack_dir,
        wind_delta_dir=wind_delta_dir,
        out_dir=Path(args.out_dir),
        sources=sources,
        pred_cols=pred_cols,
        train=train,
        valid=valid,
        raw_train=raw_train,
        raw_valid=raw_valid,
    )
    register_base_candidates(ctx)
    return ctx


def register_base_candidates(ctx: RunContext) -> None:
    for name, col in [
        ("C0_wd00", "pred_wd00_mw"),
        ("C1_wd54_a015", "pred_baseline_mw"),
        ("C2_wd54_a010", "pred_WD54_blend_with_champion_a010"),
        ("C3_wd54_a020", "pred_WD54_blend_with_champion_a020"),
        ("C_wd40", "pred_wd40_mw"),
    ]:
        if col in ctx.train.columns:
            ctx.train_candidates[name] = clip_power(ctx.train[col])
            ctx.valid_candidates[name] = clip_power(ctx.valid[col])


def model_feature_columns(df: pd.DataFrame) -> list[str]:
    banned = {TIME_COL, TARGET_COL}
    banned_prefixes = ("pred_experiment", "correction_mw", "residual_mw")
    cols = []
    for c in df.columns:
        if c in banned or c.startswith(banned_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def feature_frame(train: pd.DataFrame, valid: pd.DataFrame, extra_ban: set[str] | None = None):
    extra_ban = extra_ban or set()
    cols = [c for c in model_feature_columns(train) if c in valid.columns and c not in extra_ban]
    med = train[cols].median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(med)
    x_valid = valid[cols].replace([np.inf, -np.inf], np.nan).fillna(med)
    return x_train, x_valid, cols


def standard_artifact_frame(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    out_cols = [
        TIME_COL,
        "pred_baseline_mw",
        "source_pred_mean",
        "source_pred_std",
        "source_pred_range",
        "rews_mean",
        "month",
        "hour",
        "is_q1",
        "is_apr_may_night_evening",
        "is_ramp_7_10",
        "is_disagreement_18_35",
        "is_hidden_peak_candidate",
        "is_dip_candidate",
    ]
    if TARGET_COL in df.columns:
        out_cols.insert(1, TARGET_COL)
    out = df[[c for c in out_cols if c in df.columns]].copy()
    out["pred_experiment_mw"] = clip_power(pred)
    out["correction_mw"] = out["pred_experiment_mw"] - df["pred_baseline_mw"].astype(float).to_numpy()
    return out


def save_experiment_artifacts(
    ctx: RunContext,
    experiment_id: str,
    train_pred,
    valid_pred,
    diagnostics: dict | None = None,
    feature_columns: list[str] | None = None,
    candidate_status: str = "research_only",
    extra_train: dict[str, np.ndarray] | None = None,
    extra_valid: dict[str, np.ndarray] | None = None,
) -> dict:
    out_dir = ctx.out_dir / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    train_pred = clip_power(train_pred)
    valid_pred = clip_power(valid_pred)
    train_out = standard_artifact_frame(ctx.train, train_pred)
    valid_out = standard_artifact_frame(ctx.valid, valid_pred)
    for extra, frame in [(extra_train or {}, train_out), (extra_valid or {}, valid_out)]:
        for k, v in extra.items():
            if len(v) == len(frame):
                frame[k] = v
    train_out.to_csv(out_dir / "train_predictions.csv", index=False)
    valid_out.to_csv(out_dir / "valid_predictions_full.csv", index=False)
    sub_path = write_submission(valid_pred, out_dir)
    eval_df = ctx.train.copy()
    eval_df["pred_experiment_mw"] = train_pred
    metrics = evaluate_prediction(eval_df, "pred_experiment_mw", experiment_id)
    metrics.to_csv(out_dir / "metrics_by_slice.csv", index=False)
    correction_cols = [
        "experiment",
        "slice",
        "rows",
        "correction_mean",
        "correction_abs_p50",
        "correction_abs_p90",
        "correction_abs_p95",
        "correction_abs_max",
        "changed_rows_share",
    ]
    metrics[[c for c in correction_cols if c in metrics.columns]].to_csv(out_dir / "correction_by_slice.csv", index=False)
    full = metrics[metrics["slice"] == "full_oof"].iloc[0].to_dict()
    diag = diagnostics.copy() if diagnostics else {}
    diag.update(
        {
            "experiment_id": experiment_id,
            "candidate_status": candidate_status,
            "submission_path": str(sub_path),
            "full_oof_nmae": full.get("nmae_pct"),
            "full_oof_mae": full.get("mae_mw"),
            "baseline_full_oof_mae": full.get("baseline_mae_mw"),
            "risk_score": risk_score(metrics),
            "prediction_mean_mw": float(np.mean(valid_pred)),
            "prediction_min_mw": float(np.min(valid_pred)),
            "prediction_max_mw": float(np.max(valid_pred)),
        }
    )
    save_json(out_dir / "diagnostics.json", diag)
    save_json(out_dir / "experiment_spec.json", {"experiment_id": experiment_id, **(diagnostics or {})})
    save_json(out_dir / "feature_columns.json", feature_columns or [])
    ctx.train_candidates[experiment_id] = train_pred
    ctx.valid_candidates[experiment_id] = valid_pred
    return {
        "experiment_id": experiment_id,
        "full_oof_nmae": diag["full_oof_nmae"],
        "full_oof_mae": diag["full_oof_mae"],
        "baseline_full_oof_mae": diag["baseline_full_oof_mae"],
        "risk_score": diag["risk_score"],
        "prediction_mean_mw": diag["prediction_mean_mw"],
        "prediction_min_mw": diag["prediction_min_mw"],
        "prediction_max_mw": diag["prediction_max_mw"],
        "submission_path": str(sub_path),
        "candidate_status": candidate_status,
    }


def append_summary(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path = out_dir / "summary.csv"
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def ask_lb_if_needed(row: dict, ask_lb: bool) -> dict:
    if ask_lb and row.get("submission_path"):
        row = row.copy()
        row["leaderboard_score_pct"] = input(f"Public score for {row['experiment_id']} (empty to skip): ").strip()
    return row


def base_delta(ctx: RunContext, train=True):
    df = ctx.train if train else ctx.valid
    return df["pred_wd40_mw"].astype(float).to_numpy() - df["pred_wd00_mw"].astype(float).to_numpy()


def gate_values(ctx: RunContext, name: str, train=True) -> np.ndarray:
    df = ctx.train if train else ctx.valid
    ramp = df["ramp_gate"].astype(float).to_numpy()
    if name == "G0":
        return ramp
    if name == "G1":
        return ramp * df["disagreement_gate"].astype(float).to_numpy()
    if name == "G2":
        return ramp * df["not_high_wind_gate"].astype(float).to_numpy()
    if name == "G3":
        return df["apr_may_night_boost_gate"].astype(float).to_numpy()
    if name == "G4":
        conf = 1.0 - smooth_step(df.get("precurve_std", 0.0).astype(float).to_numpy(), 8.0, 18.0)
        return ramp * np.clip(conf, 0.0, 1.0)
    if name == "G5":
        safe = 1.0 - smooth_step(df["source_pred_range"].astype(float).to_numpy(), 35.0, 55.0)
        return ramp * np.clip(safe, 0.0, 1.0)
    raise ValueError(name)


def wd54_like_prediction(ctx: RunContext, alpha, gate_name: str, train=True, cap=12.0):
    df = ctx.train if train else ctx.valid
    old = df["pred_wd00_mw"].astype(float).to_numpy()
    delta = np.clip(base_delta(ctx, train), -cap, cap)
    gate = gate_values(ctx, gate_name, train)
    if np.isscalar(alpha):
        alpha_row = float(alpha)
    else:
        alpha_row = np.asarray(alpha, dtype=float)
    return clip_power(old + alpha_row * gate * delta)


def run_bt10(ctx: RunContext, args) -> list[dict]:
    rows = []
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] if args.full_grid else [0.10, 0.15, 0.20]
    gates = ["G0", "G1", "G2", "G3", "G4", "G5"] if args.full_grid else ["G0", "G1", "G4"]
    for gate in gates:
        for alpha in alphas:
            exp_id = f"BT10_{gate}_a{int(alpha * 100):03d}"
            row = save_experiment_artifacts(
                ctx,
                exp_id,
                wd54_like_prediction(ctx, alpha, gate, True),
                wd54_like_prediction(ctx, alpha, gate, False),
                diagnostics={"family": "BT10_adaptive_wd54_gate_grid", "gate": gate, "alpha": alpha},
                feature_columns=["ramp_gate", "disagreement_gate", "precurve_std", "source_pred_range"],
            )
            rows.append(row)
    for name, base_a, ramp_bonus, dis_bonus, apr_bonus in [
        ("low", 0.08, 0.04, 0.00, 0.00),
        ("mid", 0.10, 0.08, 0.05, 0.05),
        ("high", 0.12, 0.12, 0.08, 0.08),
    ]:
        def alpha_row(df):
            a = np.full(len(df), base_a, dtype=float)
            a += ramp_bonus * df["is_ramp_7_10"].astype(float).to_numpy()
            a += dis_bonus * df["is_disagreement_18_35"].astype(float).to_numpy()
            a += apr_bonus * df["is_apr_may_night_evening"].astype(float).to_numpy()
            a[(df["rews_mean"].astype(float) > 13.0) | (df["source_pred_range"].astype(float) > 45.0)] = 0.0
            return np.clip(a, 0.0, 0.30)
        exp_id = f"BT10_adaptive_gate_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            wd54_like_prediction(ctx, alpha_row(ctx.train), "G0", True),
            wd54_like_prediction(ctx, alpha_row(ctx.valid), "G0", False),
            diagnostics={
                "family": "BT10_adaptive_wd54_gate_grid",
                "variant": name,
                "base_alpha": base_a,
                "ramp_bonus": ramp_bonus,
                "disagreement_bonus": dis_bonus,
                "apr_may_night_bonus": apr_bonus,
            },
            feature_columns=["ramp_gate", "is_ramp_7_10", "is_disagreement_18_35", "is_apr_may_night_evening"],
        )
        rows.append(row)
    return rows


def precurve_candidate(ctx: RunContext, kind: str, train=True):
    df = ctx.train if train else ctx.valid
    s = ctx.sources
    if kind == "comp_only":
        return df[f"pred_precurve_{s[0]}_mw"].astype(float).to_numpy()
    if kind == "gfs_only":
        return df[f"pred_precurve_{s[1]}_mw"].astype(float).to_numpy()
    if kind == "comp_gfs_mean":
        return 0.5 * df[f"pred_precurve_{s[0]}_mw"].astype(float).to_numpy() + 0.5 * df[f"pred_precurve_{s[1]}_mw"].astype(float).to_numpy()
    cols = [f"pred_precurve_{x}_mw" for x in s]
    vals = df[cols].astype(float).to_numpy()
    if kind == "weighted_static":
        w = np.array([0.45, 0.35, 0.10, 0.10], dtype=float)[: len(cols)]
        w = w / w.sum()
        return vals @ w
    if kind == "weighted_dynamic":
        weights = []
        base_w = np.array([0.45, 0.35, 0.10, 0.10], dtype=float)[: len(cols)]
        for i, source in enumerate(s):
            dv_col = f"delta_v_hat_{source}_ms"
            dv = np.abs(pd.to_numeric(df.get(dv_col, 0.0), errors="coerce").fillna(0.0).to_numpy())
            weights.append(base_w[i] / (1.0 + dv / 1.5))
        w = np.vstack(weights).T
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
        return np.sum(vals * w, axis=1)
    raise ValueError(kind)


def run_bt11(ctx: RunContext, args) -> list[dict]:
    rows = []
    kinds = ["comp_only", "gfs_only", "comp_gfs_mean", "weighted_static", "weighted_dynamic"]
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25] if args.full_grid else [0.10, 0.15, 0.20]
    gates = ["G0", "G1", "G4"] if not args.full_grid else ["G0", "G1", "G2", "G3", "G4", "G5"]
    for kind in kinds:
        for gate in gates:
            for alpha in alphas:
                exp_id = f"BT11_{kind}_{gate}_a{int(alpha * 100):03d}"
                tr_c = precurve_candidate(ctx, kind, True)
                va_c = precurve_candidate(ctx, kind, False)
                tr_pred = clip_power(ctx.train["pred_wd00_mw"].to_numpy(float) + alpha * gate_values(ctx, gate, True) * np.clip(tr_c - ctx.train["pred_wd00_mw"].to_numpy(float), -12, 12))
                va_pred = clip_power(ctx.valid["pred_wd00_mw"].to_numpy(float) + alpha * gate_values(ctx, gate, False) * np.clip(va_c - ctx.valid["pred_wd00_mw"].to_numpy(float), -12, 12))
                row = save_experiment_artifacts(
                    ctx,
                    exp_id,
                    tr_pred,
                    va_pred,
                    diagnostics={"family": "BT11_source_trusted_precurve_blend", "candidate": kind, "gate": gate, "alpha": alpha},
                    feature_columns=[f"pred_precurve_{s}_mw" for s in ctx.sources],
                )
                rows.append(row)
    return rows


def rank_transform_by_bin(df: pd.DataFrame, delta: np.ndarray) -> np.ndarray:
    bins = pd.cut(df["rews_mean"], [-1, 5, 7, 10, 12, 18, 100], labels=False, include_lowest=True)
    out = np.zeros(len(df), dtype=float)
    for b in sorted(pd.Series(bins).dropna().unique()):
        m = (bins == b).to_numpy()
        vals = delta[m]
        order = np.argsort(np.abs(vals))
        ranks = np.empty(np.sum(m), dtype=float)
        ranks[order] = np.linspace(0.0, 1.0, np.sum(m))
        out[m] = np.sign(vals) * ranks
    return out


def run_bt12(ctx: RunContext, args) -> list[dict]:
    rows = []
    tr_delta = ctx.train["pred_wd40_mw"].to_numpy(float) - ctx.train["pred_wd00_mw"].to_numpy(float)
    va_delta = ctx.valid["pred_wd40_mw"].to_numpy(float) - ctx.valid["pred_wd00_mw"].to_numpy(float)
    gate_tr = gate_values(ctx, "G0", True)
    gate_va = gate_values(ctx, "G0", False)
    transforms = []
    for a in [0.5, 1.0, 1.5, 2.0]:
        transforms.append((f"BT12_sign_delta_a{int(a*10):02d}", a * np.sign(tr_delta), a * np.sign(va_delta), {"transform": "sign", "alpha_mw": a}))
    for a in [0.05, 0.10, 0.15, 0.20]:
        transforms.append((f"BT12_winsor_delta_a{int(a*100):03d}", a * np.clip(tr_delta, -8, 8), a * np.clip(va_delta, -8, 8), {"transform": "winsor", "alpha": a}))
    tr_rank = rank_transform_by_bin(ctx.train, tr_delta)
    va_rank = rank_transform_by_bin(ctx.valid, va_delta)
    for a in [1.0, 2.0, 3.0]:
        transforms.append((f"BT12_rank_delta_a{int(a*10):02d}", a * tr_rank, a * va_rank, {"transform": "rank", "alpha_mw": a}))
    for exp_id, tr_corr, va_corr, diag in transforms:
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], gate_tr * tr_corr, -8, 8),
            capped_add(ctx.valid["pred_baseline_mw"], gate_va * va_corr, -8, 8),
            diagnostics={"family": "BT12_precurve_as_delta_not_target", **diag},
            feature_columns=["pred_wd40_mw", "pred_wd00_mw", "ramp_gate"],
        )
        rows.append(row)
    return rows


def candidate_zoo(ctx: RunContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [
        "C0_wd00",
        "C1_wd54_a015",
        "C2_wd54_a010",
        "C3_wd54_a020",
        "BT10_adaptive_gate_mid",
        "BT11_comp_gfs_mean_G0_a015",
        "BT11_weighted_static_G0_a015",
        "BT12_sign_delta_a10",
        "BT12_winsor_delta_a010",
        "BT30_analog_mid",
        "BT50_shutdown_dip_mid",
        "BT51_hidden_peak_mid",
        "BT52_conflict_mid",
        "BT60_directional_efficiency_mid",
        "BT70_local_phase_mid",
    ]
    # Add deterministic fallbacks even if the source experiment was not selected.
    if "BT10_adaptive_gate_mid" not in ctx.train_candidates:
        ctx.train_candidates["BT10_adaptive_gate_mid"] = wd54_like_prediction(ctx, 0.18, "G0", True)
        ctx.valid_candidates["BT10_adaptive_gate_mid"] = wd54_like_prediction(ctx, 0.18, "G0", False)
    if "BT11_comp_gfs_mean_G0_a015" not in ctx.train_candidates:
        for train_flag, target in [(True, ctx.train_candidates), (False, ctx.valid_candidates)]:
            df = ctx.train if train_flag else ctx.valid
            cand = precurve_candidate(ctx, "comp_gfs_mean", train_flag)
            gate = gate_values(ctx, "G0", train_flag)
            target["BT11_comp_gfs_mean_G0_a015"] = clip_power(df["pred_wd00_mw"].to_numpy(float) + 0.15 * gate * np.clip(cand - df["pred_wd00_mw"].to_numpy(float), -12, 12))
    if "BT11_weighted_static_G0_a015" not in ctx.train_candidates:
        for train_flag, target in [(True, ctx.train_candidates), (False, ctx.valid_candidates)]:
            df = ctx.train if train_flag else ctx.valid
            cand = precurve_candidate(ctx, "weighted_static", train_flag)
            gate = gate_values(ctx, "G0", train_flag)
            target["BT11_weighted_static_G0_a015"] = clip_power(df["pred_wd00_mw"].to_numpy(float) + 0.15 * gate * np.clip(cand - df["pred_wd00_mw"].to_numpy(float), -12, 12))
    train = {}
    valid = {}
    for name in names:
        if name in ctx.train_candidates and name in ctx.valid_candidates:
            train[name] = ctx.train_candidates[name]
            valid[name] = ctx.valid_candidates[name]
    return pd.DataFrame(train), pd.DataFrame(valid)


def run_bt20(ctx: RunContext, args) -> list[dict]:
    cand_train, cand_valid = candidate_zoo(ctx)
    base_tr = ctx.train["pred_baseline_mw"].to_numpy(float)
    base_va = ctx.valid["pred_baseline_mw"].to_numpy(float)
    y_resid = ctx.train[TARGET_COL].to_numpy(float) - base_tr
    rows = []
    for name, alpha_reg, max_total, cap in [("low", 30.0, 0.20, 4.0), ("mid", 10.0, 0.35, 8.0), ("high", 3.0, 0.50, 12.0)]:
        x_tr = np.clip(cand_train.to_numpy(float) - base_tr[:, None], -cap, cap)
        x_va = np.clip(cand_valid.to_numpy(float) - base_va[:, None], -cap, cap)
        model = Ridge(alpha=alpha_reg, positive=True)
        model.fit(x_tr, y_resid)
        coef = np.clip(model.coef_, 0.0, None)
        if coef.sum() > max_total:
            coef *= max_total / coef.sum()
        tr_corr = x_tr @ coef
        va_corr = x_va @ coef
        exp_id = f"BT20_moe_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(base_tr, tr_corr, -cap, cap),
            capped_add(base_va, va_corr, -cap, cap),
            diagnostics={
                "family": "BT20_constrained_candidate_moe",
                "ridge_alpha": alpha_reg,
                "max_total_weight": max_total,
                "cap_mw": cap,
                "candidate_weights": dict(zip(cand_train.columns, coef.tolist())),
            },
            feature_columns=list(cand_train.columns),
        )
        rows.append(row)
    return rows


def regime_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["rews_bin"].fillna(-1).astype(int).astype(str)
        + "|"
        + df["disagreement_bin"].fillna(-1).astype(int).astype(str)
        + "|"
        + df["month_group"].fillna(-1).astype(int).astype(str)
        + "|"
        + df["hour_group"].fillna(-1).astype(int).astype(str)
    )


def run_bt21(ctx: RunContext, args) -> list[dict]:
    cand_train, cand_valid = candidate_zoo(ctx)
    base_tr = ctx.train["pred_baseline_mw"].to_numpy(float)
    base_va = ctx.valid["pred_baseline_mw"].to_numpy(float)
    y = ctx.train[TARGET_COL].to_numpy(float)
    keys_tr = regime_key(ctx.train)
    keys_va = regime_key(ctx.valid)
    rows = []
    for name, k_shrink, max_w in [("low", 500, 0.15), ("mid", 300, 0.25), ("high", 100, 0.35)]:
        global_best = ("C1_wd54_a015", 0.0)
        best_mae = mean_absolute_error(y, base_tr)
        for c in cand_train.columns:
            for w in [0.05, 0.10, 0.20, max_w]:
                pred = clip_power(base_tr + w * np.clip(cand_train[c].to_numpy(float) - base_tr, -10, 10))
                mae = mean_absolute_error(y, pred)
                if mae < best_mae:
                    best_mae = mae
                    global_best = (c, w)
        chosen = {}
        for key in keys_tr.unique():
            m = (keys_tr == key).to_numpy()
            if m.sum() < 100:
                continue
            best = global_best
            best_mae = mean_absolute_error(y[m], base_tr[m])
            for c in cand_train.columns:
                for w in [0.05, 0.10, 0.20, max_w]:
                    pred = clip_power(base_tr[m] + w * np.clip(cand_train[c].to_numpy(float)[m] - base_tr[m], -10, 10))
                    mae = mean_absolute_error(y[m], pred)
                    if mae < best_mae:
                        best_mae = mae
                        best = (c, w)
            shrink = m.sum() / (m.sum() + k_shrink)
            chosen[key] = (best[0], best[1] * shrink + global_best[1] * (1.0 - shrink))
        def apply(keys, cands, base):
            pred = base.copy()
            for i, key in enumerate(keys):
                c, w = chosen.get(key, global_best)
                pred[i] = base[i] + w * np.clip(cands[c].iloc[i] - base[i], -10, 10)
            return clip_power(pred)
        exp_id = f"BT21_convex_regime_stack_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            apply(keys_tr, cand_train, base_tr),
            apply(keys_va, cand_valid, base_va),
            diagnostics={"family": "BT21_convex_regime_stacking", "k_shrink": k_shrink, "max_nonbaseline_weight": max_w, "global_best": global_best, "n_regimes": len(chosen)},
            feature_columns=list(cand_train.columns) + ["rews_bin", "disagreement_bin", "month_group", "hour_group"],
        )
        rows.append(row)
    return rows


def run_bt22(ctx: RunContext, args) -> list[dict]:
    x_train, x_valid, cols = feature_frame(ctx.train, ctx.valid)
    source_mat = ctx.train[ctx.pred_cols].to_numpy(float)
    y = ctx.train[TARGET_COL].to_numpy(float)
    label = np.argmin(np.abs(source_mat - y[:, None]), axis=1)
    clf = HistGradientBoostingClassifier(max_iter=80 if args.smoke else 160, max_leaf_nodes=15, min_samples_leaf=80, random_state=args.seed)
    clf.fit(x_train, label)
    proba_tr = clf.predict_proba(x_train)
    proba_va = clf.predict_proba(x_valid)
    # HistGBM drops absent classes in pathological folds; align to all source columns.
    aligned_tr = np.zeros((len(ctx.train), len(ctx.pred_cols)))
    aligned_va = np.zeros((len(ctx.valid), len(ctx.pred_cols)))
    for j, cls in enumerate(clf.classes_):
        aligned_tr[:, int(cls)] = proba_tr[:, j]
        aligned_va[:, int(cls)] = proba_va[:, j]
    src_tr = np.sum(aligned_tr * ctx.train[ctx.pred_cols].to_numpy(float), axis=1)
    src_va = np.sum(aligned_va * ctx.valid[ctx.pred_cols].to_numpy(float), axis=1)
    gate_tr = gate_values(ctx, "G1", True)
    gate_va = gate_values(ctx, "G1", False)
    rows = []
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.30]:
        exp_id = f"BT22_pairwise_source_rescue_a{int(alpha*100):03d}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], alpha * gate_tr * np.clip(src_tr - ctx.train["pred_baseline_mw"].to_numpy(float), -12, 12), -12, 12),
            capped_add(ctx.valid["pred_baseline_mw"], alpha * gate_va * np.clip(src_va - ctx.valid["pred_baseline_mw"].to_numpy(float), -12, 12), -12, 12),
            diagnostics={"family": "BT22_pairwise_source_rescue_gate", "alpha": alpha},
            feature_columns=cols,
            extra_train={"source_rescue_candidate": src_tr, "source_rescue_conf": aligned_tr.max(axis=1)},
            extra_valid={"source_rescue_candidate": src_va, "source_rescue_conf": aligned_va.max(axis=1)},
        )
        rows.append(row)
    return rows


def analog_feature_frame(ctx: RunContext):
    wanted = [
        "pred_baseline_mw", "source_pred_mean", "source_pred_std", "source_pred_range", "source_pred_min", "source_pred_max",
        "precurve_mean", "precurve_std", "precurve_range", "rews_mean", "rews_std", "rews_range",
        "wind_speed_80m_mean", "wind_speed_120m_mean", "wind_speed_180m_mean", "gusts_mean", "gusts_max",
        "shear_10_80_mean", "shear_80_120_mean", "temperature_80m_mean", "pressure_msl_mean",
        "direction_sin_mean", "direction_cos_mean", "month_sin", "month_cos", "hour_sin", "hour_cos", "repair_count",
    ]
    cols = [c for c in wanted if c in ctx.train.columns and c in ctx.valid.columns]
    med = ctx.train[cols].median(numeric_only=True).fillna(0.0)
    tr = ctx.train[cols].replace([np.inf, -np.inf], np.nan).fillna(med)
    va = ctx.valid[cols].replace([np.inf, -np.inf], np.nan).fillna(med)
    weights = np.ones(len(cols), dtype=float)
    for i, col in enumerate(cols):
        if col in ["rews_mean", "source_pred_range"]:
            weights[i] = 2.0
        elif col in ["pred_baseline_mw", "month_sin", "month_cos", "hour_sin", "hour_cos"]:
            weights[i] = 1.5
    return tr, va, cols, weights


def scale_for_nn(train: pd.DataFrame, query: pd.DataFrame, weights=None):
    med = train.median(numeric_only=True).fillna(0.0)
    tr = train.fillna(med).to_numpy(float)
    qu = query.fillna(med).to_numpy(float)
    mean = np.nanmean(tr, axis=0)
    std = np.nanstd(tr, axis=0)
    std[std < 1e-6] = 1.0
    tr = (tr - mean) / std
    qu = (qu - mean) / std
    if weights is not None:
        tr = tr * weights
        qu = qu * weights
    return tr, qu


def analog_values(ctx: RunContext, train_values, valid_values, k=200, mode="median", weights=None, smoke=False):
    x_train, x_valid, _, feat_weights = analog_feature_frame(ctx)
    if weights is None:
        weights = feat_weights
    n_folds = 2 if smoke else 5
    out_train = np.zeros(len(ctx.train), dtype=float)
    for tr_idx, va_idx in blocked_folds(len(ctx.train), folds=n_folds, purge=6):
        tr_scaled, va_scaled = scale_for_nn(x_train.iloc[tr_idx], x_train.iloc[va_idx], weights)
        kk = min(k, len(tr_idx))
        nn = NearestNeighbors(n_neighbors=kk, metric="euclidean")
        nn.fit(tr_scaled)
        dist, ind = nn.kneighbors(va_scaled)
        source_idx = tr_idx[ind]
        for pos, row_idx in enumerate(va_idx):
            w = 1.0 / (dist[pos] + 1e-3)
            vals = train_values[source_idx[pos]]
            out_train[row_idx] = weighted_median(vals, w) if mode == "median" else weighted_mean(vals, w)
    tr_scaled, va_scaled = scale_for_nn(x_train, x_valid, weights)
    kk = min(k, len(ctx.train))
    nn = NearestNeighbors(n_neighbors=kk, metric="euclidean")
    nn.fit(tr_scaled)
    dist, ind = nn.kneighbors(va_scaled)
    out_valid = np.zeros(len(ctx.valid), dtype=float)
    for i in range(len(ctx.valid)):
        w = 1.0 / (dist[i] + 1e-3)
        vals = valid_values[ind[i]] if len(valid_values) == len(ctx.train) else train_values[ind[i]]
        out_valid[i] = weighted_median(vals, w) if mode == "median" else weighted_mean(vals, w)
    return out_train, out_valid


def risky_gate(ctx: RunContext, train=True, kind="union"):
    df = ctx.train if train else ctx.valid
    if kind == "all":
        return np.ones(len(df), dtype=float)
    if kind == "ramp":
        return df["ramp_gate"].to_numpy(float)
    if kind == "disagreement":
        return df["disagreement_gate"].to_numpy(float)
    if kind == "apr_may_night":
        return df["is_apr_may_night_evening"].to_numpy(float)
    return np.clip(
        np.maximum.reduce([
            df["ramp_gate"].to_numpy(float),
            df["disagreement_gate"].to_numpy(float),
            df["is_apr_may_night_evening"].to_numpy(float),
        ]),
        0.0,
        1.0,
    )


def run_bt30(ctx: RunContext, args) -> list[dict]:
    resid = ctx.train[TARGET_COL].to_numpy(float) - ctx.train["pred_baseline_mw"].to_numpy(float)
    rows = []
    variants = [
        ("low", 200, 3.0, 0.15, "ramp"),
        ("mid", 200, 5.0, 0.25, "union"),
        ("high", 100, 8.0, 0.35, "union"),
    ]
    for name, k, cap, shrink, gate_kind in variants:
        raw_tr, raw_va = analog_values(ctx, resid, resid, k=k, mode="median", smoke=args.smoke)
        tr_corr = shrink * risky_gate(ctx, True, gate_kind) * np.clip(raw_tr, -cap, cap)
        va_corr = shrink * risky_gate(ctx, False, gate_kind) * np.clip(raw_va, -cap, cap)
        exp_id = f"BT30_analog_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], tr_corr, -cap, cap),
            capped_add(ctx.valid["pred_baseline_mw"], va_corr, -cap, cap),
            diagnostics={"family": "BT30_analog_residual_correction", "k": k, "cap": cap, "shrink": shrink, "gate": gate_kind},
            feature_columns=analog_feature_frame(ctx)[2],
            extra_train={"analog_corr_raw": raw_tr},
            extra_valid={"analog_corr_raw": raw_va},
        )
        rows.append(row)
    return rows


def softmax_neg_loss(loss, temp):
    z = -np.asarray(loss, dtype=float) / max(temp, 1e-6)
    z -= np.nanmax(z)
    e = np.exp(z)
    return e / max(e.sum(), 1e-9)


def run_bt31(ctx: RunContext, args) -> list[dict]:
    cand_train, cand_valid = candidate_zoo(ctx)
    y = ctx.train[TARGET_COL].to_numpy(float)
    x_train, x_valid, _, weights = analog_feature_frame(ctx)
    variants = [("low", 200, 4.0, 0.80), ("mid", 200, 2.0, 0.70), ("high", 100, 1.0, 0.60)]
    rows = []
    for name, k, temp, floor in variants:
        pred_tr = np.zeros(len(ctx.train), dtype=float)
        avg_weights = np.zeros(cand_train.shape[1], dtype=float)
        for tr_idx, va_idx in blocked_folds(len(ctx.train), folds=2 if args.smoke else 5, purge=6):
            tr_scaled, va_scaled = scale_for_nn(x_train.iloc[tr_idx], x_train.iloc[va_idx], weights)
            nn = NearestNeighbors(n_neighbors=min(k, len(tr_idx))).fit(tr_scaled)
            dist, ind = nn.kneighbors(va_scaled)
            src = tr_idx[ind]
            for p, row_idx in enumerate(va_idx):
                w_dist = 1.0 / (dist[p] + 1e-3)
                losses = []
                for c in cand_train.columns:
                    losses.append(weighted_median(np.abs(y[src[p]] - cand_train[c].to_numpy(float)[src[p]]), w_dist))
                w = softmax_neg_loss(losses, temp)
                base_pos = list(cand_train.columns).index("C1_wd54_a015") if "C1_wd54_a015" in cand_train.columns else 0
                if w[base_pos] < floor:
                    other_sum = max(1e-9, 1.0 - w[base_pos])
                    w = w * ((1.0 - floor) / other_sum)
                    w[base_pos] = floor
                avg_weights += w
                pred_tr[row_idx] = np.sum(w * cand_train.iloc[row_idx].to_numpy(float))
        tr_scaled, va_scaled = scale_for_nn(x_train, x_valid, weights)
        nn = NearestNeighbors(n_neighbors=min(k, len(ctx.train))).fit(tr_scaled)
        dist, ind = nn.kneighbors(va_scaled)
        pred_va = np.zeros(len(ctx.valid), dtype=float)
        for i in range(len(ctx.valid)):
            w_dist = 1.0 / (dist[i] + 1e-3)
            losses = []
            for c in cand_train.columns:
                losses.append(weighted_median(np.abs(y[ind[i]] - cand_train[c].to_numpy(float)[ind[i]]), w_dist))
            w = softmax_neg_loss(losses, temp)
            base_pos = list(cand_train.columns).index("C1_wd54_a015") if "C1_wd54_a015" in cand_train.columns else 0
            if w[base_pos] < floor:
                other_sum = max(1e-9, 1.0 - w[base_pos])
                w = w * ((1.0 - floor) / other_sum)
                w[base_pos] = floor
            pred_va[i] = np.sum(w * cand_valid.iloc[i].to_numpy(float))
        exp_id = f"BT31_analog_selector_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            pred_tr,
            pred_va,
            diagnostics={"family": "BT31_analog_candidate_selector", "k": k, "temperature": temp, "champion_floor": floor, "mean_weights": dict(zip(cand_train.columns, (avg_weights / max(len(ctx.train), 1)).tolist()))},
            feature_columns=list(cand_train.columns) + analog_feature_frame(ctx)[2],
        )
        rows.append(row)
    return rows


def compute_analog_peak_dip(ctx: RunContext, args):
    if "analog_p_peak" in ctx.train_event_cache:
        return
    y = ctx.train[TARGET_COL].to_numpy(float)
    base = ctx.train["pred_baseline_mw"].to_numpy(float)
    peak = (((y >= 70) & (y - base >= 18)) | ((y - base >= 25) & (ctx.train["source_pred_range"].to_numpy(float) >= 10))).astype(float)
    dip = (((y <= 10) & (base >= 45)) | ((y - base <= -25) & (ctx.train["source_pred_mean"].to_numpy(float) >= 45))).astype(float)
    p_peak_tr, p_peak_va = analog_values(ctx, peak, peak, k=200 if not args.smoke else 50, mode="mean", smoke=args.smoke)
    p_dip_tr, p_dip_va = analog_values(ctx, dip, dip, k=200 if not args.smoke else 50, mode="mean", smoke=args.smoke)
    ctx.train_event_cache["analog_p_peak"] = np.clip(p_peak_tr, 0, 1)
    ctx.valid_event_cache["analog_p_peak"] = np.clip(p_peak_va, 0, 1)
    ctx.train_event_cache["analog_p_dip"] = np.clip(p_dip_tr, 0, 1)
    ctx.valid_event_cache["analog_p_dip"] = np.clip(p_dip_va, 0, 1)


def run_bt32(ctx: RunContext, args) -> list[dict]:
    compute_analog_peak_dip(ctx, args)
    row = save_experiment_artifacts(
        ctx,
        "BT32_analog_peak_dip_probability",
        ctx.train["pred_baseline_mw"],
        ctx.valid["pred_baseline_mw"],
        diagnostics={"family": "BT32_analog_peak_dip_probability", "standalone_submission": "baseline_unchanged"},
        feature_columns=analog_feature_frame(ctx)[2],
        extra_train={"analog_p_peak": ctx.train_event_cache["analog_p_peak"], "analog_p_dip": ctx.train_event_cache["analog_p_dip"]},
        extra_valid={"analog_p_peak": ctx.valid_event_cache["analog_p_peak"], "analog_p_dip": ctx.valid_event_cache["analog_p_dip"]},
    )
    return [row]


def event_model(ctx: RunContext, args, kind: str):
    x_train, x_valid, cols = feature_frame(ctx.train, ctx.valid)
    y = ctx.train[TARGET_COL].to_numpy(float)
    base = ctx.train["pred_baseline_mw"].to_numpy(float)
    if kind == "dip":
        label = (((y <= 10) & (base >= 45)) | ((y - base <= -25) & (ctx.train["source_pred_mean"].to_numpy(float) >= 45))).astype(int)
        size = np.clip(base - y, 0, 60)
    else:
        label = (((y >= 70) & (y - base >= 18)) | ((y - base >= 25) & (ctx.train["source_pred_range"].to_numpy(float) >= 10))).astype(int)
        size = np.clip(y - base, 0, 60)
    if label.sum() < 20:
        p_tr = np.full(len(ctx.train), label.mean(), dtype=float)
        p_va = np.full(len(ctx.valid), label.mean(), dtype=float)
        s_tr = np.full(len(ctx.train), np.median(size[label == 1]) if label.sum() else 0.0)
        s_va = np.full(len(ctx.valid), np.median(size[label == 1]) if label.sum() else 0.0)
        return p_tr, p_va, s_tr, s_va, cols
    clf = HistGradientBoostingClassifier(max_iter=80 if args.smoke else 180, max_leaf_nodes=11, min_samples_leaf=60, random_state=args.seed + (5 if kind == "dip" else 9))
    reg = HistGradientBoostingRegressor(loss="absolute_error", max_iter=80 if args.smoke else 160, max_leaf_nodes=11, min_samples_leaf=40, random_state=args.seed + (15 if kind == "dip" else 19))
    p_tr = np.zeros(len(ctx.train), dtype=float)
    s_tr = np.zeros(len(ctx.train), dtype=float)
    for tr_idx, va_idx in blocked_folds(len(ctx.train), folds=2 if args.smoke else 5, purge=6):
        if len(np.unique(label[tr_idx])) < 2:
            p_tr[va_idx] = label[tr_idx].mean()
        else:
            clf.fit(x_train.iloc[tr_idx], label[tr_idx])
            p_tr[va_idx] = clf.predict_proba(x_train.iloc[va_idx])[:, 1]
        pos = tr_idx[label[tr_idx] == 1]
        if len(pos) < 20:
            s_tr[va_idx] = np.median(size[pos]) if len(pos) else 0.0
        else:
            reg.fit(x_train.iloc[pos], size[pos])
            s_tr[va_idx] = reg.predict(x_train.iloc[va_idx])
    clf.fit(x_train, label)
    p_va = clf.predict_proba(x_valid)[:, 1] if len(np.unique(label)) > 1 else np.full(len(ctx.valid), label.mean())
    pos = np.where(label == 1)[0]
    if len(pos) >= 20:
        reg.fit(x_train.iloc[pos], size[pos])
        s_va = reg.predict(x_valid)
    else:
        s_va = np.full(len(ctx.valid), np.median(size[pos]) if len(pos) else 0.0)
    return np.clip(p_tr, 0, 1), np.clip(p_va, 0, 1), np.clip(s_tr, 0, 60), np.clip(s_va, 0, 60), cols


def run_bt50(ctx: RunContext, args) -> list[dict]:
    p_tr, p_va, s_tr, s_va, cols = event_model(ctx, args, "dip")
    ctx.train_event_cache["p_dip"] = p_tr
    ctx.valid_event_cache["p_dip"] = p_va
    ctx.train_event_cache["dip_size"] = s_tr
    ctx.valid_event_cache["dip_size"] = s_va
    rows = []
    for name, thr, alpha, cap in [("low", 0.90, 0.20, 15), ("mid", 0.85, 0.35, 25), ("high", 0.80, 0.50, 35)]:
        tr_allowed = (p_tr > thr) & (ctx.train["pred_baseline_mw"].to_numpy(float) > 45)
        va_allowed = (p_va > thr) & (ctx.valid["pred_baseline_mw"].to_numpy(float) > 45)
        tr_down = alpha * tr_allowed.astype(float) * np.clip(p_tr * s_tr, 0, cap)
        va_down = alpha * va_allowed.astype(float) * np.clip(p_va * s_va, 0, cap)
        exp_id = f"BT50_shutdown_dip_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], -tr_down, -cap, 0),
            capped_add(ctx.valid["pred_baseline_mw"], -va_down, -cap, 0),
            diagnostics={"family": "BT50_shutdown_dip_detector_v2", "threshold": thr, "alpha": alpha, "down_cap": cap, "positive_rows_train": int(tr_allowed.sum())},
            feature_columns=cols,
            extra_train={"dip_prob": p_tr, "dip_size_pred": s_tr},
            extra_valid={"dip_prob": p_va, "dip_size_pred": s_va},
        )
        rows.append(row)
    return rows


def run_bt51(ctx: RunContext, args) -> list[dict]:
    p_tr, p_va, s_tr, s_va, cols = event_model(ctx, args, "peak")
    ctx.train_event_cache["p_peak"] = p_tr
    ctx.valid_event_cache["p_peak"] = p_va
    ctx.train_event_cache["peak_size"] = s_tr
    ctx.valid_event_cache["peak_size"] = s_va
    rows = []
    for name, thr, alpha, cap in [("low", 0.90, 0.20, 10), ("mid", 0.85, 0.30, 14), ("high", 0.80, 0.40, 18)]:
        tr_allowed = (p_tr > thr) & (ctx.train["source_pred_max"].to_numpy(float) - ctx.train["pred_baseline_mw"].to_numpy(float) > 8) & (ctx.train["source_pred_range"].to_numpy(float) > 10)
        va_allowed = (p_va > thr) & (ctx.valid["source_pred_max"].to_numpy(float) - ctx.valid["pred_baseline_mw"].to_numpy(float) > 8) & (ctx.valid["source_pred_range"].to_numpy(float) > 10)
        tr_up = alpha * tr_allowed.astype(float) * np.clip(p_tr * s_tr, 0, cap)
        va_up = alpha * va_allowed.astype(float) * np.clip(p_va * s_va, 0, cap)
        exp_id = f"BT51_hidden_peak_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], tr_up, 0, cap),
            capped_add(ctx.valid["pred_baseline_mw"], va_up, 0, cap),
            diagnostics={"family": "BT51_hidden_peak_rescue_v2", "threshold": thr, "alpha": alpha, "up_cap": cap, "positive_rows_train": int(tr_allowed.sum())},
            feature_columns=cols,
            extra_train={"peak_prob": p_tr, "peak_size_pred": s_tr},
            extra_valid={"peak_prob": p_va, "peak_size_pred": s_va},
        )
        rows.append(row)
    return rows


def ensure_event_cache(ctx: RunContext, args):
    if "p_dip" not in ctx.train_event_cache:
        event_model_values = event_model(ctx, args, "dip")
        ctx.train_event_cache["p_dip"], ctx.valid_event_cache["p_dip"], ctx.train_event_cache["dip_size"], ctx.valid_event_cache["dip_size"], _ = event_model_values
    if "p_peak" not in ctx.train_event_cache:
        event_model_values = event_model(ctx, args, "peak")
        ctx.train_event_cache["p_peak"], ctx.valid_event_cache["p_peak"], ctx.train_event_cache["peak_size"], ctx.valid_event_cache["peak_size"], _ = event_model_values


def run_bt52(ctx: RunContext, args) -> list[dict]:
    ensure_event_cache(ctx, args)
    pdt, pdv = ctx.train_event_cache["p_dip"], ctx.valid_event_cache["p_dip"]
    ppt, ppv = ctx.train_event_cache["p_peak"], ctx.valid_event_cache["p_peak"]
    dst, dsv = ctx.train_event_cache["dip_size"], ctx.valid_event_cache["dip_size"]
    pst, psv = ctx.train_event_cache["peak_size"], ctx.valid_event_cache["peak_size"]
    rows = []
    for name, pthr, dthr in [("low", 0.85, 0.95), ("mid", 0.80, 0.90), ("high", 0.75, 0.85)]:
        dip_allow_tr = (pdt > dthr) & (ppt <= pthr)
        peak_allow_tr = (ppt > pthr) & (pdt <= dthr)
        dip_allow_va = (pdv > dthr) & (ppv <= pthr)
        peak_allow_va = (ppv > pthr) & (pdv <= dthr)
        tr_corr = 0.25 * peak_allow_tr * np.clip(ppt * pst, 0, 14) - 0.30 * dip_allow_tr * np.clip(pdt * dst, 0, 25)
        va_corr = 0.25 * peak_allow_va * np.clip(ppv * psv, 0, 14) - 0.30 * dip_allow_va * np.clip(pdv * dsv, 0, 25)
        exp_id = f"BT52_conflict_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], tr_corr, -25, 14),
            capped_add(ctx.valid["pred_baseline_mw"], va_corr, -25, 14),
            diagnostics={"family": "BT52_peak_dip_conflict_manager", "peak_threshold": pthr, "dip_threshold": dthr},
            feature_columns=["p_dip", "p_peak", "dip_size", "peak_size"],
            extra_train={"p_dip": pdt, "p_peak": ppt},
            extra_valid={"p_dip": pdv, "p_peak": ppv},
        )
        rows.append(row)
    return rows


def run_bt40(ctx: RunContext, args) -> list[dict]:
    x_train, x_valid, cols = feature_frame(ctx.train, ctx.valid)
    resid = ctx.train[TARGET_COL].to_numpy(float) - ctx.train["pred_baseline_mw"].to_numpy(float)
    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90]
    q_train = {}
    q_valid = {}
    for q in quantiles:
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            learning_rate=0.04,
            max_iter=50 if args.smoke else 140,
            max_leaf_nodes=11,
            min_samples_leaf=80,
            l2_regularization=0.1,
            random_state=args.seed + int(q * 100),
        )
        oof = np.zeros(len(ctx.train), dtype=float)
        for tr_idx, va_idx in blocked_folds(len(ctx.train), folds=2 if args.smoke else 5, purge=6):
            model.fit(x_train.iloc[tr_idx], resid[tr_idx])
            oof[va_idx] = model.predict(x_train.iloc[va_idx])
        model.fit(x_train, resid)
        q_train[q] = oof
        q_valid[q] = model.predict(x_valid)
    unc_tr = q_train[0.90] - q_train[0.10]
    unc_va = q_valid[0.90] - q_valid[0.10]
    skew_tr = q_train[0.75] + q_train[0.25] - 2.0 * q_train[0.50]
    skew_va = q_valid[0.75] + q_valid[0.25] - 2.0 * q_valid[0.50]
    rows = []
    specs = [
        ("Q0", np.clip(q_train[0.50], -6, 6), np.clip(q_valid[0.50], -6, 6)),
        ("Q1_uncertainty_gate", (1.0 - smooth_step(unc_tr, 8, 18)) * np.clip(q_train[0.50], -6, 6), (1.0 - smooth_step(unc_va, 8, 18)) * np.clip(q_valid[0.50], -6, 6)),
        ("Q2_skew_peak", np.where(skew_tr > 0, np.clip(q_train[0.75], -4, 8), np.clip(q_train[0.50], -4, 4)), np.where(skew_va > 0, np.clip(q_valid[0.75], -4, 8), np.clip(q_valid[0.50], -4, 4))),
        ("Q3_skew_dip", np.where(skew_tr < 0, np.clip(q_train[0.25], -8, 4), np.clip(q_train[0.50], -4, 4)), np.where(skew_va < 0, np.clip(q_valid[0.25], -8, 4), np.clip(q_valid[0.50], -4, 4))),
    ]
    gate_tr = risky_gate(ctx, True, "union")
    gate_va = risky_gate(ctx, False, "union")
    for name, tr_corr, va_corr in specs:
        exp_id = f"BT40_quantile_residual_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], 0.25 * gate_tr * tr_corr, -8, 8),
            capped_add(ctx.valid["pred_baseline_mw"], 0.25 * gate_va * va_corr, -8, 8),
            diagnostics={"family": "BT40_quantile_residual_median", "variant": name},
            feature_columns=cols,
            extra_train={"resid_q50": q_train[0.50], "resid_uncertainty": unc_tr, "resid_skew": skew_tr},
            extra_valid={"resid_q50": q_valid[0.50], "resid_uncertainty": unc_va, "resid_skew": skew_va},
        )
        rows.append(row)
    return rows


def run_bt41(ctx: RunContext, args) -> list[dict]:
    resid_abs = np.abs(ctx.train[TARGET_COL].to_numpy(float) - ctx.train["pred_baseline_mw"].to_numpy(float))
    global_q = max(np.nanmedian(resid_abs), 1e-6)
    keys_tr = regime_key(ctx.train)
    keys_va = regime_key(ctx.valid)
    table = {}
    for key in keys_tr.unique():
        m = (keys_tr == key).to_numpy()
        if m.sum() >= 80:
            table[key] = np.nanpercentile(resid_abs[m], 90) / global_q
    risk_tr = np.array([table.get(k, 1.0) for k in keys_tr], dtype=float)
    risk_va = np.array([table.get(k, 1.0) for k in keys_va], dtype=float)
    gate_tr = smooth_step(risk_tr, 1.1, 1.8) * risky_gate(ctx, True, "union")
    gate_va = smooth_step(risk_va, 1.1, 1.8) * risky_gate(ctx, False, "union")
    tr_corr = 0.10 * gate_tr * np.clip(ctx.train["pred_wd40_mw"].to_numpy(float) - ctx.train["pred_baseline_mw"].to_numpy(float), -8, 8)
    va_corr = 0.10 * gate_va * np.clip(ctx.valid["pred_wd40_mw"].to_numpy(float) - ctx.valid["pred_baseline_mw"].to_numpy(float), -8, 8)
    row = save_experiment_artifacts(
        ctx,
        "BT41_conformal_risk_gate",
        capped_add(ctx.train["pred_baseline_mw"], tr_corr, -8, 8),
        capped_add(ctx.valid["pred_baseline_mw"], va_corr, -8, 8),
        diagnostics={"family": "BT41_conformal_risk_gate", "n_regimes": len(table)},
        feature_columns=["rews_bin", "disagreement_bin", "month_group", "hour_group"],
        extra_train={"conformal_risk_score": risk_tr},
        extra_valid={"conformal_risk_score": risk_va},
    )
    return [row]


def run_bt42(ctx: RunContext, args) -> list[dict]:
    # Practical quantile pre-curve: train q10/q50/q90 delta_v per source, then blend median only when uncertainty is low.
    q_preds_train = []
    q_preds_valid = []
    unc_train = []
    unc_valid = []
    for source in ctx.sources:
        label_col = f"delta_v_label_{source}_ms"
        v_col = f"v_source_{source}_ms"
        if label_col not in ctx.train.columns or v_col not in ctx.train.columns:
            continue
        x_train = source_feature_frame(ctx.train, ctx.raw_train[source], source, ctx.pred_cols)
        x_valid = source_feature_frame(ctx.valid, ctx.raw_valid[source], source, ctx.pred_cols)
        y = ctx.train[label_col].astype(float).to_numpy()
        mask = np.isfinite(y)
        preds = {}
        for q in [0.10, 0.50, 0.90]:
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                learning_rate=0.04,
                max_iter=40 if args.smoke else 90,
                max_leaf_nodes=9,
                min_samples_leaf=120,
                random_state=args.seed + int(q * 100),
            )
            model.fit(x_train.loc[mask], y[mask])
            preds[q] = (model.predict(x_train), model.predict(x_valid))
        v_tr = ctx.train[v_col].astype(float).to_numpy()
        v_va = ctx.valid[v_col].astype(float).to_numpy()
        active_tr = ctx.raw_train[source]["active_turbines"].astype(float).to_numpy()
        active_va = ctx.raw_valid[source]["active_turbines"].astype(float).to_numpy()
        p50_tr = farm_power_mw_from_speed(np.clip(v_tr + preds[0.50][0], 0, 25), active_tr)
        p50_va = farm_power_mw_from_speed(np.clip(v_va + preds[0.50][1], 0, 25), active_va)
        p10_tr = farm_power_mw_from_speed(np.clip(v_tr + preds[0.10][0], 0, 25), active_tr)
        p90_tr = farm_power_mw_from_speed(np.clip(v_tr + preds[0.90][0], 0, 25), active_tr)
        p10_va = farm_power_mw_from_speed(np.clip(v_va + preds[0.10][1], 0, 25), active_va)
        p90_va = farm_power_mw_from_speed(np.clip(v_va + preds[0.90][1], 0, 25), active_va)
        q_preds_train.append(p50_tr)
        q_preds_valid.append(p50_va)
        unc_train.append(np.abs(p90_tr - p10_tr))
        unc_valid.append(np.abs(p90_va - p10_va))
    if not q_preds_train:
        return []
    pre_tr = np.nanmean(q_preds_train, axis=0)
    pre_va = np.nanmean(q_preds_valid, axis=0)
    u_tr = np.nanmean(unc_train, axis=0)
    u_va = np.nanmean(unc_valid, axis=0)
    gate_tr = ctx.train["ramp_gate"].to_numpy(float) * (1.0 - smooth_step(u_tr, 10, 25))
    gate_va = ctx.valid["ramp_gate"].to_numpy(float) * (1.0 - smooth_step(u_va, 10, 25))
    row = save_experiment_artifacts(
        ctx,
        "BT42_probabilistic_precurve_quantiles",
        capped_add(ctx.train["pred_baseline_mw"], 0.12 * gate_tr * np.clip(pre_tr - ctx.train["pred_baseline_mw"].to_numpy(float), -10, 10), -10, 10),
        capped_add(ctx.valid["pred_baseline_mw"], 0.12 * gate_va * np.clip(pre_va - ctx.valid["pred_baseline_mw"].to_numpy(float), -10, 10), -10, 10),
        diagnostics={"family": "BT42_probabilistic_precurve_quantiles"},
        feature_columns=["source_feature_frame_per_source"],
        extra_train={"precurve_quantile_median": pre_tr, "precurve_uncertainty": u_tr},
        extra_valid={"precurve_quantile_median": pre_va, "precurve_uncertainty": u_va},
    )
    return [row]


def physical_power(df: pd.DataFrame) -> np.ndarray:
    return clip_power(farm_power_mw_from_speed(df["rews_mean"].astype(float).to_numpy(), df["active_turbines"].astype(float).to_numpy()))


def run_bt60(ctx: RunContext, args) -> list[dict]:
    phys_tr = physical_power(ctx.train)
    phys_va = physical_power(ctx.valid)
    eff = np.clip(ctx.train[TARGET_COL].to_numpy(float) / np.maximum(phys_tr, 1.0), 0.0, 1.3)
    keys_tr = (
        ctx.train["direction_sector"].fillna(-1).astype(int).astype(str)
        + "|"
        + ctx.train["rews_bin"].fillna(-1).astype(int).astype(str)
        + "|"
        + ctx.train["month_group"].fillna(-1).astype(int).astype(str)
    )
    keys_va = (
        ctx.valid["direction_sector"].fillna(-1).astype(int).astype(str)
        + "|"
        + ctx.valid["rews_bin"].fillna(-1).astype(int).astype(str)
        + "|"
        + ctx.valid["month_group"].fillna(-1).astype(int).astype(str)
    )
    global_eff = float(np.nanmedian(eff[np.isfinite(eff)]))
    table = {}
    for key in keys_tr.unique():
        m = (keys_tr == key).to_numpy() & np.isfinite(eff)
        if m.sum() >= 80:
            shrink = m.sum() / (m.sum() + 300)
            table[key] = shrink * float(np.nanmedian(eff[m])) + (1.0 - shrink) * global_eff
    eff_tr = np.array([table.get(k, global_eff) for k in keys_tr], dtype=float)
    eff_va = np.array([table.get(k, global_eff) for k in keys_va], dtype=float)
    phys_eff_tr = clip_power(phys_tr * eff_tr)
    phys_eff_va = clip_power(phys_va * eff_va)
    rows = []
    gate_tr = ctx.train["ramp_gate"].to_numpy(float) * np.maximum(ctx.train["is_apr_may_night_evening"].to_numpy(float), 0.5)
    gate_va = ctx.valid["ramp_gate"].to_numpy(float) * np.maximum(ctx.valid["is_apr_may_night_evening"].to_numpy(float), 0.5)
    for name, alpha in [("low", 0.05), ("mid", 0.10), ("high", 0.15)]:
        exp_id = f"BT60_directional_efficiency_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], alpha * gate_tr * np.clip(phys_eff_tr - ctx.train["pred_baseline_mw"].to_numpy(float), -12, 12), -12, 12),
            capped_add(ctx.valid["pred_baseline_mw"], alpha * gate_va * np.clip(phys_eff_va - ctx.valid["pred_baseline_mw"].to_numpy(float), -12, 12), -12, 12),
            diagnostics={"family": "BT60_directional_efficiency_model", "alpha": alpha, "n_regimes": len(table), "global_efficiency": global_eff},
            feature_columns=["direction_sector", "rews_bin", "month_group", "physical_power_mw"],
            extra_train={"physical_power_mw": phys_tr, "efficiency_hat": eff_tr},
            extra_valid={"physical_power_mw": phys_va, "efficiency_hat": eff_va},
        )
        rows.append(row)
    return rows


def run_bt61(ctx: RunContext, args) -> list[dict]:
    resid = ctx.train[TARGET_COL].to_numpy(float) - ctx.train["pred_baseline_mw"].to_numpy(float)
    shear = pd.to_numeric(ctx.train.get("shear_80_120_mean", 0), errors="coerce")
    shear_bin = pd.qcut(shear.rank(method="first"), 5, labels=False, duplicates="drop").fillna(0).astype(int)
    keys_tr = shear_bin.astype(str) + "|" + ctx.train["hour_group"].fillna(-1).astype(int).astype(str) + "|" + ctx.train["month_group"].fillna(-1).astype(int).astype(str)
    shear_va = pd.to_numeric(ctx.valid.get("shear_80_120_mean", 0), errors="coerce")
    bins = np.nanpercentile(shear, [20, 40, 60, 80])
    shear_bin_va = np.digitize(shear_va.fillna(np.nanmedian(shear)), bins).astype(int)
    keys_va = pd.Series(shear_bin_va).astype(str) + "|" + ctx.valid["hour_group"].fillna(-1).astype(int).astype(str) + "|" + ctx.valid["month_group"].fillna(-1).astype(int).astype(str)
    table = {}
    for key in keys_tr.unique():
        m = (keys_tr == key).to_numpy()
        if m.sum() >= 80:
            table[key] = float(np.nanmedian(resid[m]))
    corr_tr = np.array([table.get(k, 0.0) for k in keys_tr], dtype=float)
    corr_va = np.array([table.get(k, 0.0) for k in keys_va], dtype=float)
    gate_tr = ctx.train["is_apr_may_night_evening"].to_numpy(float)
    gate_va = ctx.valid["is_apr_may_night_evening"].to_numpy(float)
    rows = []
    for name, alpha in [("low", 0.10), ("mid", 0.20), ("high", 0.30)]:
        exp_id = f"BT61_stability_shear_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], alpha * gate_tr * np.clip(corr_tr, -8, 8), -8, 8),
            capped_add(ctx.valid["pred_baseline_mw"], alpha * gate_va * np.clip(corr_va, -8, 8), -8, 8),
            diagnostics={"family": "BT61_stability_shear_regime_correction", "alpha": alpha, "n_regimes": len(table)},
            feature_columns=["shear_80_120_mean", "hour_group", "month_group"],
            extra_train={"stability_corr_raw": corr_tr},
            extra_valid={"stability_corr_raw": corr_va},
        )
        rows.append(row)
    return rows


def run_bt62(ctx: RunContext, args) -> list[dict]:
    y = ctx.train[TARGET_COL].to_numpy(float)
    keys_tr = regime_key(ctx.train)
    keys_va = regime_key(ctx.valid)
    a_grid = [0.90, 0.95, 1.00, 1.05, 1.10]
    b_grid = [-0.8, -0.4, 0.0, 0.4, 0.8]
    global_best = (1.0, 0.0)
    best_mae = 1e18
    for a in a_grid:
        for b in b_grid:
            pred = farm_power_mw_from_speed(np.clip(a * ctx.train["rews_mean"].to_numpy(float) + b, 0, 25), ctx.train["active_turbines"].to_numpy(float))
            mae = mean_absolute_error(y, pred)
            if mae < best_mae:
                best_mae, global_best = mae, (a, b)
    table = {}
    for key in keys_tr.unique():
        m = (keys_tr == key).to_numpy()
        if m.sum() < 120:
            continue
        best = global_best
        best_mae = 1e18
        for a in a_grid:
            for b in b_grid:
                pred = farm_power_mw_from_speed(np.clip(a * ctx.train["rews_mean"].to_numpy(float)[m] + b, 0, 25), ctx.train["active_turbines"].to_numpy(float)[m])
                mae = mean_absolute_error(y[m], pred)
                if mae < best_mae:
                    best_mae, best = mae, (a, b)
        table[key] = best
    def apply(df, keys):
        pred = np.zeros(len(df), dtype=float)
        for i, key in enumerate(keys):
            a, b = table.get(key, global_best)
            pred[i] = farm_power_mw_from_speed(np.array([np.clip(a * df["rews_mean"].iloc[i] + b, 0, 25)]), np.array([df["active_turbines"].iloc[i]]))[0]
        return clip_power(pred)
    phys_tr = apply(ctx.train, keys_tr)
    phys_va = apply(ctx.valid, keys_va)
    rows = []
    for name, alpha in [("low", 0.05), ("mid", 0.10), ("high", 0.15)]:
        exp_id = f"BT62_power_curve_param_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], alpha * ctx.train["ramp_gate"].to_numpy(float) * np.clip(phys_tr - ctx.train["pred_baseline_mw"].to_numpy(float), -10, 10), -10, 10),
            capped_add(ctx.valid["pred_baseline_mw"], alpha * ctx.valid["ramp_gate"].to_numpy(float) * np.clip(phys_va - ctx.valid["pred_baseline_mw"].to_numpy(float), -10, 10), -10, 10),
            diagnostics={"family": "BT62_power_curve_parameter_optimization", "global_best": global_best, "n_regimes": len(table), "alpha": alpha},
            feature_columns=["rews_mean", "active_turbines", "rews_bin", "month_group", "hour_group", "disagreement_bin"],
            extra_train={"parametric_power_candidate": phys_tr},
            extra_valid={"parametric_power_candidate": phys_va},
        )
        rows.append(row)
    return rows


def shifted_candidates(df: pd.DataFrame, cols: list[str], shifts: list[int]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    tmp = df[[TIME_COL] + cols].copy()
    for col in cols:
        for sh in shifts:
            name = f"{col}_shift_{sh:+d}h"
            out[name] = safe_shift_by_hours(tmp, col, sh).fillna(df[col])
    return out


def run_bt70(ctx: RunContext, args) -> list[dict]:
    shifts = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    for df in [ctx.train, ctx.valid]:
        df["source_pred_mean_for_shift"] = df[ctx.pred_cols].mean(axis=1)
        df["source_pred_max_for_shift"] = df[ctx.pred_cols].max(axis=1)
    cols = ["source_pred_mean_for_shift", "source_pred_max_for_shift", "pred_wd40_mw"]
    sh_tr = shifted_candidates(ctx.train, cols, shifts)
    sh_va = shifted_candidates(ctx.valid, cols, shifts)
    y = ctx.train[TARGET_COL].to_numpy(float)
    mean_shift_cols = [f"source_pred_mean_for_shift_shift_{sh:+d}h" for sh in shifts]
    label = np.argmin(np.abs(sh_tr[mean_shift_cols].to_numpy(float) - y[:, None]), axis=1)
    x_train, x_valid, fcols = feature_frame(ctx.train, ctx.valid)
    clf = HistGradientBoostingClassifier(max_iter=60 if args.smoke else 140, max_leaf_nodes=11, min_samples_leaf=80, random_state=args.seed)
    clf.fit(x_train, label)
    pred_label_tr = clf.predict(x_train)
    pred_label_va = clf.predict(x_valid)
    cand_tr = np.array([sh_tr[mean_shift_cols[int(j)]].iloc[i] for i, j in enumerate(pred_label_tr)], dtype=float)
    cand_va = np.array([sh_va[mean_shift_cols[int(j)]].iloc[i] for i, j in enumerate(pred_label_va)], dtype=float)
    gate_tr = ctx.train["disagreement_gate"].to_numpy(float) * ctx.train["ramp_gate"].to_numpy(float)
    gate_va = ctx.valid["disagreement_gate"].to_numpy(float) * ctx.valid["ramp_gate"].to_numpy(float)
    rows = []
    for name, alpha in [("low", 0.05), ("mid", 0.10), ("high", 0.15), ("max", 0.20)]:
        exp_id = f"BT70_local_phase_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], alpha * gate_tr * np.clip(cand_tr - ctx.train["pred_baseline_mw"].to_numpy(float), -10, 10), -10, 10),
            capped_add(ctx.valid["pred_baseline_mw"], alpha * gate_va * np.clip(cand_va - ctx.valid["pred_baseline_mw"].to_numpy(float), -10, 10), -10, 10),
            diagnostics={"family": "BT70_local_phase_candidate_gate", "alpha": alpha, "shifts": shifts},
            feature_columns=fcols + list(sh_tr.columns),
            extra_train={"phase_candidate": cand_tr, "phase_label": pred_label_tr},
            extra_valid={"phase_candidate": cand_va, "phase_label": pred_label_va},
        )
        rows.append(row)
    return rows


def run_bt71(ctx: RunContext, args) -> list[dict]:
    # Dependency-light sequence surrogate: tabular HistGBM on gap-safe +/-6h features.
    seq_cols = ["pred_baseline_mw", "pred_wd40_mw", "source_pred_mean", "source_pred_range", "rews_mean", "gusts_mean"]
    seq_cols = [c for c in seq_cols if c in ctx.train.columns and c in ctx.valid.columns]
    sh_tr = shifted_candidates(ctx.train, seq_cols, [-6, -4, -2, 0, 2, 4, 6])
    sh_va = shifted_candidates(ctx.valid, seq_cols, [-6, -4, -2, 0, 2, 4, 6])
    med = sh_tr.median(numeric_only=True).fillna(0.0)
    sh_tr = sh_tr.fillna(med)
    sh_va = sh_va.fillna(med)
    resid = ctx.train[TARGET_COL].to_numpy(float) - ctx.train["pred_baseline_mw"].to_numpy(float)
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=60 if args.smoke else 160, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=0.1, random_state=args.seed)
    oof = np.zeros(len(ctx.train), dtype=float)
    for tr_idx, va_idx in blocked_folds(len(ctx.train), folds=2 if args.smoke else 5, purge=6):
        model.fit(sh_tr.iloc[tr_idx], resid[tr_idx])
        oof[va_idx] = model.predict(sh_tr.iloc[va_idx])
    model.fit(sh_tr, resid)
    va_corr = model.predict(sh_va)
    gate_tr = risky_gate(ctx, True, "union")
    gate_va = risky_gate(ctx, False, "union")
    rows = []
    for name, alpha, cap in [("low", 0.10, 4), ("mid", 0.15, 6), ("high", 0.20, 8)]:
        exp_id = f"BT71_sequence_surrogate_{name}"
        row = save_experiment_artifacts(
            ctx,
            exp_id,
            capped_add(ctx.train["pred_baseline_mw"], alpha * gate_tr * np.clip(oof, -cap, cap), -cap, cap),
            capped_add(ctx.valid["pred_baseline_mw"], alpha * gate_va * np.clip(va_corr, -cap, cap), -cap, cap),
            diagnostics={"family": "BT71_sequence_tcn_candidate_surrogate", "alpha": alpha, "cap": cap, "note": "TCN-free sequence surrogate using gap-safe shifted features"},
            feature_columns=list(sh_tr.columns),
            extra_train={"sequence_corr_raw": oof},
            extra_valid={"sequence_corr_raw": va_corr},
        )
        rows.append(row)
    return rows


def run_bt90(ctx: RunContext, args) -> list[dict]:
    rows = []
    for path in sorted(ctx.out_dir.glob("*/metrics_by_slice.csv")):
        try:
            metrics = pd.read_csv(path)
        except Exception:
            continue
        exp = path.parent.name
        full = metrics[metrics["slice"] == "full_oof"]
        if full.empty:
            continue
        row = {"experiment_id": exp}
        for slice_name, out_name in [
            ("full_oof", "full_oof_nmae"),
            ("q1_2024", "q1_2024_nmae"),
            ("q1_2025", "q1_2025_nmae"),
            ("apr_may_2024", "apr_may_2024_nmae"),
            ("apr_may_2025", "apr_may_2025_nmae"),
            ("rews_7_10", "ramp_7_10_nmae"),
            ("source_disagreement_18_35", "disagreement_18_35_nmae"),
        ]:
            m = metrics[metrics["slice"] == slice_name]
            row[out_name] = float(m["nmae_pct"].iloc[0]) if not m.empty else np.nan
        for slice_name, out_name in [("hidden_peak_candidates", "hidden_peak_mae"), ("overprediction_dip_candidates", "dip_mae")]:
            m = metrics[metrics["slice"] == slice_name]
            row[out_name] = float(m["mae_mw"].iloc[0]) if not m.empty else np.nan
        row["correction_abs_p95"] = float(full["correction_abs_p95"].iloc[0])
        row["changed_rows_share"] = float(full["changed_rows_share"].iloc[0])
        row["risk_score"] = risk_score(metrics)
        rows.append(row)
    out = ctx.out_dir / "BT90_public_style_validation_dashboard"
    out.mkdir(parents=True, exist_ok=True)
    dash = pd.DataFrame(rows).sort_values("risk_score") if rows else pd.DataFrame()
    dash.to_csv(out / "dashboard.csv", index=False)
    save_json(out / "diagnostics.json", {"experiment_id": "BT90_public_style_validation_dashboard", "rows": len(dash)})
    return [{"experiment_id": "BT90_public_style_validation_dashboard", "candidate_status": "diagnostics_only", "submission_path": "", "dashboard_path": str(out / "dashboard.csv")}]


def run_bt91(ctx: RunContext, args) -> list[dict]:
    out = ctx.out_dir / "BT91_submission_pack"
    out.mkdir(parents=True, exist_ok=True)
    mapping = {
        "SUB_A_current_best_WD54_a015.csv": ctx.wind_delta_dir / DEFAULT_BASELINE / "submission.csv",
        "SUB_B_BT10_adaptive_gate_low.csv": ctx.out_dir / "BT10_adaptive_gate_low" / "submission.csv",
        "SUB_C_BT10_adaptive_gate_mid.csv": ctx.out_dir / "BT10_adaptive_gate_mid" / "submission.csv",
        "SUB_D_BT11_trusted_precurve_mid.csv": ctx.out_dir / "BT11_comp_gfs_mean_G0_a015" / "submission.csv",
        "SUB_E_BT30_analog_residual_low.csv": ctx.out_dir / "BT30_analog_low" / "submission.csv",
        "SUB_F_BT31_analog_candidate_selector_mid.csv": ctx.out_dir / "BT31_analog_selector_mid" / "submission.csv",
        "SUB_G_BT20_moe_conservative.csv": ctx.out_dir / "BT20_moe_low" / "submission.csv",
        "SUB_H_BT21_convex_regime_stack.csv": ctx.out_dir / "BT21_convex_regime_stack_mid" / "submission.csv",
        "SUB_I_BT52_event_conflict_manager_conservative.csv": ctx.out_dir / "BT52_conflict_low" / "submission.csv",
        "SUB_J_BT20_plus_analog_plus_events_conservative.csv": ctx.out_dir / "BT20_moe_mid" / "submission.csv",
    }
    manifest = []
    for name, src in mapping.items():
        if src.exists():
            shutil.copyfile(src, out / name)
            manifest.append({"file": name, "source": str(src), "status": "copied"})
        else:
            manifest.append({"file": name, "source": str(src), "status": "missing"})
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    save_json(out / "diagnostics.json", {"experiment_id": "BT91_submission_pack", "files": manifest})
    return [{"experiment_id": "BT91_submission_pack", "candidate_status": "pack", "submission_path": "", "pack_dir": str(out)}]


def run_experiment_group(ctx: RunContext, name: str, args) -> list[dict]:
    name = name.strip()
    if name in {"BT10", "BT10_adaptive_wd54_gate_grid"}:
        return run_bt10(ctx, args)
    if name in {"BT11", "BT11_source_trusted_precurve_blend"}:
        return run_bt11(ctx, args)
    if name in {"BT12", "BT12_precurve_as_delta_not_target"}:
        return run_bt12(ctx, args)
    if name in {"BT20", "BT20_constrained_candidate_moe"}:
        return run_bt20(ctx, args)
    if name in {"BT21", "BT21_convex_regime_stacking"}:
        return run_bt21(ctx, args)
    if name in {"BT22", "BT22_pairwise_source_rescue_gate"}:
        return run_bt22(ctx, args)
    if name in {"BT30", "BT30_analog_residual_correction"}:
        return run_bt30(ctx, args)
    if name in {"BT31", "BT31_analog_candidate_selector"}:
        return run_bt31(ctx, args)
    if name in {"BT32", "BT32_analog_peak_dip_probability"}:
        return run_bt32(ctx, args)
    if name in {"BT40", "BT40_quantile_residual_median"}:
        return run_bt40(ctx, args)
    if name in {"BT41", "BT41_conformal_risk_gate"}:
        return run_bt41(ctx, args)
    if name in {"BT42", "BT42_probabilistic_precurve_quantiles"}:
        return run_bt42(ctx, args)
    if name in {"BT50", "BT50_shutdown_dip_detector_v2"}:
        return run_bt50(ctx, args)
    if name in {"BT51", "BT51_hidden_peak_rescue_v2"}:
        return run_bt51(ctx, args)
    if name in {"BT52", "BT52_peak_dip_conflict_manager"}:
        return run_bt52(ctx, args)
    if name in {"BT60", "BT60_directional_efficiency_model"}:
        return run_bt60(ctx, args)
    if name in {"BT61", "BT61_stability_shear_regime_correction"}:
        return run_bt61(ctx, args)
    if name in {"BT62", "BT62_power_curve_parameter_optimization"}:
        return run_bt62(ctx, args)
    if name in {"BT70", "BT70_local_phase_candidate_gate"}:
        return run_bt70(ctx, args)
    if name in {"BT71", "BT71_sequence_tcn_candidate"}:
        return run_bt71(ctx, args)
    if name in {"BT90", "BT90_public_style_validation_dashboard"}:
        return run_bt90(ctx, args)
    if name in {"BT91", "BT91_submission_pack"}:
        return run_bt91(ctx, args)
    raise KeyError(f"Unknown experiment: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sister_stack_dir", default=DEFAULT_SISTER_STACK_DIR)
    parser.add_argument("--wind_delta_dir", default=DEFAULT_WIND_DELTA_DIR)
    parser.add_argument("--out_dir", default="data/sister_stack/runs/breakthrough")
    parser.add_argument("--sources", default="competition,gfs,icon,gem")
    parser.add_argument("--experiments", nargs="*", default=["BT10", "BT11", "BT12", "BT20", "BT21", "BT22", "BT30", "BT31", "BT32", "BT50", "BT51", "BT52", "BT90", "BT91"])
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ask_lb", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full_grid", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    ctx = load_context(args)
    experiments = parse_experiments(args.experiments)
    all_rows = []
    for exp in experiments:
        rows = run_experiment_group(ctx, exp, args)
        rows = [ask_lb_if_needed(r, args.ask_lb) for r in rows]
        append_summary(ctx.out_dir, rows)
        all_rows.extend(rows)
        print(f"Finished {exp}: {len(rows)} row(s)")
    print(f"Done. Summary: {ctx.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
