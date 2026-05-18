from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from run_advanced_stacker_experiments import FARM_CAPACITY_MW, TARGET_COL, TIME_COL


def nmae_pct(y_true, pred) -> float:
    return float(mean_absolute_error(y_true, pred) / FARM_CAPACITY_MW * 100.0)


def slice_masks(df: pd.DataFrame, reference_pred) -> dict[str, np.ndarray]:
    dt = pd.to_datetime(df[TIME_COL])
    rews = pd.to_numeric(df.get("rews_mean", df.get("pc__v_source_mean", np.nan)), errors="coerce")
    source_range = pd.to_numeric(df.get("source_pred_range", df.get("pred_range", np.nan)), errors="coerce")
    target = pd.to_numeric(df[TARGET_COL], errors="coerce") if TARGET_COL in df.columns else pd.Series(np.nan, index=df.index)
    ref = pd.Series(np.asarray(reference_pred, dtype=float), index=df.index)

    masks = {
        "full_oof": np.ones(len(df), dtype=bool),
        "Q1_like_all": dt.dt.month.isin([1, 2, 3]).to_numpy(),
        "Q1_2024": ((dt.dt.year == 2024) & dt.dt.month.isin([1, 2, 3])).to_numpy(),
        "Q1_2025": ((dt.dt.year == 2025) & dt.dt.month.isin([1, 2, 3])).to_numpy(),
        "REWS_5_12": ((rews >= 5.0) & (rews <= 12.0)).fillna(False).to_numpy(),
        "REWS_7_10": ((rews >= 7.0) & (rews <= 10.0)).fillna(False).to_numpy(),
        "REWS_8_9": ((rews >= 8.0) & (rews <= 9.0)).fillna(False).to_numpy(),
        "source_disagreement_18_35": ((source_range >= 18.0) & (source_range <= 35.0)).fillna(False).to_numpy(),
        "April_May_night_evening": (
            dt.dt.month.isin([4, 5]) & dt.dt.hour.isin([0, 1, 2, 3, 4, 5, 21, 22, 23])
        ).to_numpy(),
        "hidden_peak_candidates": ((target >= 70.0) & ((target - ref) >= 18.0)).fillna(False).to_numpy(),
        "overpredicted_dip_candidates": ((target <= 10.0) & (ref >= 55.0)).fillna(False).to_numpy(),
        "high_wind_18_plus": (rews >= 18.0).fillna(False).to_numpy(),
        "low_power": (target <= 10.0).fillna(False).to_numpy(),
    }
    return masks


def evaluate_slices(
    df: pd.DataFrame,
    pred,
    reference_pred,
    experiment_id: str,
) -> pd.DataFrame:
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").to_numpy(dtype=float)
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(reference_pred, dtype=float)
    rows: list[dict] = []
    for name, mask in slice_masks(df, ref).items():
        mask = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(pred) & np.isfinite(ref)
        n = int(mask.sum())
        if n == 0:
            continue
        err = y[mask] - pred[mask]
        ref_err = y[mask] - ref[mask]
        mae = float(mean_absolute_error(y[mask], pred[mask]))
        ref_mae = float(mean_absolute_error(y[mask], ref[mask]))
        rows.append(
            {
                "experiment_id": experiment_id,
                "slice_name": name,
                "rows": n,
                "row_share": float(n / len(df)),
                "mae_mw": mae,
                "nmae_pct": mae / FARM_CAPACITY_MW * 100.0,
                "bias_mw": float(np.mean(err)),
                "underprediction_rate": float(np.mean(err > 0)),
                "reference_mae_mw": ref_mae,
                "reference_nmae_pct": ref_mae / FARM_CAPACITY_MW * 100.0,
                "delta_mae_mw": mae - ref_mae,
                "delta_nmae_pct": (mae - ref_mae) / FARM_CAPACITY_MW * 100.0,
                "reference_bias_mw": float(np.mean(ref_err)),
            }
        )
    return pd.DataFrame(rows)


def correction_diagnostics(pred, reference_pred) -> dict:
    corr = np.asarray(pred, dtype=float) - np.asarray(reference_pred, dtype=float)
    abs_corr = np.abs(corr)
    return {
        "correction_mean_mw": float(np.mean(corr)),
        "correction_std_mw": float(np.std(corr)),
        "correction_p01_mw": float(np.percentile(corr, 1)),
        "correction_p05_mw": float(np.percentile(corr, 5)),
        "correction_p50_mw": float(np.percentile(corr, 50)),
        "correction_p95_mw": float(np.percentile(corr, 95)),
        "correction_p99_mw": float(np.percentile(corr, 99)),
        "correction_abs_p95_mw": float(np.percentile(abs_corr, 95)),
        "correction_abs_max_mw": float(np.max(abs_corr)),
        "share_nonzero_correction": float(np.mean(abs_corr > 1e-6)),
        "share_positive_correction": float(np.mean(corr > 1e-6)),
        "share_negative_correction": float(np.mean(corr < -1e-6)),
    }


def feature_drift(train: pd.DataFrame, valid: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        tr = pd.to_numeric(train[col], errors="coerce") if col in train.columns else pd.Series(dtype=float)
        va = pd.to_numeric(valid[col], errors="coerce") if col in valid.columns else pd.Series(dtype=float)
        rows.append(
            {
                "feature": col,
                "train_mean": float(tr.mean()) if len(tr) else np.nan,
                "valid_mean": float(va.mean()) if len(va) else np.nan,
                "mean_diff_valid_minus_train": float(va.mean() - tr.mean()) if len(tr) and len(va) else np.nan,
                "train_std": float(tr.std()) if len(tr) else np.nan,
                "valid_std": float(va.std()) if len(va) else np.nan,
                "train_nan_share": float(tr.isna().mean()) if len(tr) else np.nan,
                "valid_nan_share": float(va.isna().mean()) if len(va) else np.nan,
                "train_p01": float(tr.quantile(0.01)) if len(tr) else np.nan,
                "valid_p01": float(va.quantile(0.01)) if len(va) else np.nan,
                "train_p50": float(tr.quantile(0.50)) if len(tr) else np.nan,
                "valid_p50": float(va.quantile(0.50)) if len(va) else np.nan,
                "train_p99": float(tr.quantile(0.99)) if len(tr) else np.nan,
                "valid_p99": float(va.quantile(0.99)) if len(va) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def timestamp_gap_diagnostics(df: pd.DataFrame) -> dict:
    dt = pd.to_datetime(df[TIME_COL]).sort_values().reset_index(drop=True)
    gaps = (dt - dt.shift(1)).dt.total_seconds().div(3600.0)
    large = gaps[gaps > 1.0]
    return {
        "rows": int(len(df)),
        "first_timestamp_sorted": str(dt.iloc[0]) if len(dt) else None,
        "last_timestamp_sorted": str(dt.iloc[-1]) if len(dt) else None,
        "large_gap_count": int(len(large)),
        "large_gap_hours_min": float(large.min()) if len(large) else 0.0,
        "large_gap_hours_max": float(large.max()) if len(large) else 0.0,
        "large_gap_hours_sum": float(large.sum()) if len(large) else 0.0,
    }
