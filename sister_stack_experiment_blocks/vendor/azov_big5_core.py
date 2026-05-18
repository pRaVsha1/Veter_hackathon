from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from catboost import CatBoostRegressor, CatBoostClassifier, Pool
except Exception:  # pragma: no cover
    CatBoostRegressor = None
    CatBoostClassifier = None
    Pool = None

# Reuse the already-tested feature engineering from the previous advanced archive.
from azov_exp_core import (  # noqa: E402
    ExperimentConfig,
    N_TURBINES_TOTAL,
    RATED_POWER_ONE_MW,
    FARM_CAPACITY_MW,
    HUB_HEIGHT_M,
    ROTOR_DIAMETER_M,
    TARGET_COL,
    SUBMISSION_COL,
    TIME_COL,
    REPAIR_COL,
    V_CURVE_MS,
    P_CURVE_KW,
    SPEED_BINS,
    read_dataset,
    sort_with_row_id,
    add_base_features,
    fit_calibrator,
    apply_calibrator,
    prepare_features,
    split_indices_time,
    score_metrics,
    train_catboost_residual,
    predict_final,
    clip_predictions,
    interp_power_curve,
)

EPS = 1e-6

PHASE_V2_COLS = [
    "baseline_mw_raw",
    "baseline_mw",
    "rews_density_corrected_speed",
    "rews_speed_mps",
    "wind_speed_80m",
    "wind_speed_120m",
    "density_corrected_speed",
]


@dataclass
class Big5Config:
    name: str
    description: str
    mode: str  # phase_v2|speedcorr_features|peak_correction|alt_model
    # shared physics / FE
    baseline_source: str = "rews_density"
    baseline_capacity: str = "active"
    clip_mode: str = "total"
    baseline_calibration: str = "residual_bins"
    direction_deg1000: bool = True
    drop_180_features: bool = True
    phase_v2: bool = True
    phase_lags: Tuple[int, ...] = (1, 2, 3, 4)
    phase_leads: Tuple[int, ...] = (1, 2, 3, 4)
    phase_windows: Tuple[int, ...] = (3, 5, 7)
    gap_context_features: bool = False
    gap_guarded_rolls: bool = False
    # speed correction features
    speedcorr_features: bool = False
    speedcorr_iterations: int = 700
    speedcorr_depth: int = 6
    speedcorr_lr: float = 0.03
    speedcorr_oof_folds: int = 5
    speedcorr_delta_clip: float = 2.0
    # peak correction
    peak_lambda: float = 0.25
    peak_prob_threshold: float = 0.65
    peak_error_threshold_mw: float = 6.0
    peak_iterations: int = 800
    peak_depth: int = 6
    # alternative model
    alt_model_type: str = "histgbm"  # histgbm|xgboost
    notes: str = ""


EXPERIMENTS: Dict[str, Big5Config] = {
    "exp23_phase_v2": Big5Config(
        name="exp23_phase_v2",
        mode="phase_v2",
        description="Single CatBoost champion-like model with expanded NWP phase features: leads/lags up to 4h and 7h local windows.",
    ),
    "exp24_phase_v2_speedcorr_features": Big5Config(
        name="exp24_phase_v2_speedcorr_features",
        mode="speedcorr_features",
        description="Single CatBoost model with exp23 features plus OOF speed-correction model outputs as features, not as separate final architecture.",
        speedcorr_features=True,
    ),
    "exp25_peak_correction_phase_v2": Big5Config(
        name="exp25_peak_correction_phase_v2",
        mode="peak_correction",
        description="Exp23-like base model plus conservative peak correction layer for positive underprediction peaks in ramp zone.",
    ),
    "exp26_alt_histgbm_phase_v2": Big5Config(
        name="exp26_alt_histgbm_phase_v2",
        mode="alt_model",
        description="Alternative non-CatBoost residual model on the same phase-v2 feature table using sklearn HistGradientBoostingRegressor.",
        alt_model_type="histgbm",
    ),
    "exp27_phase_v2_speedcorr_features_wide": Big5Config(
        name="exp27_phase_v2_speedcorr_features_wide",
        mode="speedcorr_features",
        description="Speed-correction features with wider phase window up to +/-6h and 9h local windows.",
        speedcorr_features=True,
        phase_lags=(1, 2, 3, 4, 5, 6),
        phase_leads=(1, 2, 3, 4, 5, 6),
        phase_windows=(3, 5, 7, 9),
    ),
    "exp28_gap_guarded_peak_correction_phase_v2": Big5Config(
        name="exp28_gap_guarded_peak_correction_phase_v2",
        mode="peak_correction",
        description="Exp25 peak-correction model with gap-guarded base rolling windows and compact segment context features.",
        gap_context_features=True,
        gap_guarded_rolls=True,
    ),
}


def base_experiment_config(cfg: Big5Config) -> ExperimentConfig:
    return ExperimentConfig(
        name=cfg.name,
        description=cfg.description,
        direction_deg1000=cfg.direction_deg1000,
        baseline_calibration=cfg.baseline_calibration,
        phase_features=False,  # we add phase-v2 manually
        no_ridge=True,
        drop_180_features=cfg.drop_180_features,
        baseline_source=cfg.baseline_source,
        baseline_capacity=cfg.baseline_capacity,
        clip_mode=cfg.clip_mode,
        gap_context_features=cfg.gap_context_features,
        gap_guarded_rolls=cfg.gap_guarded_rolls,
    )


# -------------------- gap-safe phase features --------------------
def _safe_shift(df: pd.DataFrame, col: str, periods: int) -> pd.Series:
    """Shift only across continuous 1h neighbors. If a gap exists, return NaN for that row."""
    if periods == 0:
        return df[col]
    shifted = df[col].shift(periods)
    dt = df[TIME_COL]
    if periods > 0:  # lag: current time - lagged time must be periods hours
        ok = (dt - dt.shift(periods)) == pd.Timedelta(hours=periods)
    else:  # lead: lead time - current time must be -periods hours
        k = -periods
        ok = (dt.shift(-k) - dt) == pd.Timedelta(hours=k)
    return shifted.where(ok, np.nan)


def add_phase_v2_features(
    df: pd.DataFrame,
    cols: Optional[Sequence[str]] = None,
    lags: Sequence[int] = (1, 2, 3, 4),
    leads: Sequence[int] = (1, 2, 3, 4),
    windows: Sequence[int] = (3, 5, 7),
) -> pd.DataFrame:
    """Add horizon-aware NWP features.

    These use only weather/physics rows from the supplied forecast horizon, never target. Lead features are
    acceptable in a batch/NWP-horizon setting where the full weather forecast trajectory is available.
    """
    df = df.copy()
    cols = [c for c in (cols or PHASE_V2_COLS) if c in df.columns]
    for col in cols:
        # fixed leads/lags
        lag_cols = []
        lead_cols = []
        for lag in lags:
            c = f"{col}_lag{lag}h"
            df[c] = _safe_shift(df, col, lag)
            lag_cols.append(c)
        for lead in leads:
            c = f"{col}_lead{lead}h"
            df[c] = _safe_shift(df, col, -lead)
            lead_cols.append(c)
        # deltas / slopes
        if 1 in lags:
            df[f"{col}_delta_lag1h"] = df[col] - df[f"{col}_lag1h"]
        if 1 in leads:
            df[f"{col}_delta_lead1h"] = df[f"{col}_lead1h"] - df[col]
        if 2 in leads and 2 in lags:
            df[f"{col}_slope_around_2h"] = (df[f"{col}_lead2h"] - df[f"{col}_lag2h"]) / 4.0
        # local windows: past, future, centered
        for w in windows:
            past_members = [df[col]] + [_safe_shift(df, col, k) for k in range(1, w)]
            future_members = [df[col]] + [_safe_shift(df, col, -k) for k in range(1, w)]
            half = max(1, w // 2)
            center_members = [_safe_shift(df, col, k) for k in range(half, 0, -1)] + [df[col]] + [_safe_shift(df, col, -k) for k in range(1, half + 1)]
            past = pd.concat(past_members, axis=1)
            future = pd.concat(future_members, axis=1)
            center = pd.concat(center_members, axis=1)
            df[f"{col}_past_max_{w}h"] = past.max(axis=1, skipna=True)
            df[f"{col}_past_min_{w}h"] = past.min(axis=1, skipna=True)
            df[f"{col}_past_mean_{w}h"] = past.mean(axis=1, skipna=True)
            df[f"{col}_future_max_{w}h"] = future.max(axis=1, skipna=True)
            df[f"{col}_future_min_{w}h"] = future.min(axis=1, skipna=True)
            df[f"{col}_future_mean_{w}h"] = future.mean(axis=1, skipna=True)
            df[f"{col}_center_max_{w}h"] = center.max(axis=1, skipna=True)
            df[f"{col}_center_min_{w}h"] = center.min(axis=1, skipna=True)
            df[f"{col}_center_mean_{w}h"] = center.mean(axis=1, skipna=True)
            df[f"{col}_minus_center_max_{w}h"] = df[col] - df[f"{col}_center_max_{w}h"]
            df[f"{col}_near_local_max_{w}h"] = (df[col] >= df[f"{col}_center_max_{w}h"] - 1e-9).astype(float)
        # direction of local change
        if 1 in leads and 1 in lags:
            df[f"{col}_is_rising_around"] = ((df[f"{col}_lead1h"] > df[col]) & (df[col] > df[f"{col}_lag1h"])).astype(float)
            df[f"{col}_is_falling_around"] = ((df[f"{col}_lead1h"] < df[col]) & (df[col] < df[f"{col}_lag1h"])).astype(float)
    return df


# -------------------- speed correction as features --------------------
def ramp_weight(v: pd.Series | np.ndarray) -> np.ndarray:
    """Soft weight for the 3-11 m/s ramp zone; full strength around 5-10 m/s."""
    v = np.asarray(v, dtype=float)
    w = np.zeros_like(v, dtype=float)
    w = np.where((v >= 3) & (v < 5), (v - 3) / 2.0, w)
    w = np.where((v >= 5) & (v <= 10), 1.0, w)
    w = np.where((v > 10) & (v <= 11.5), (11.5 - v) / 1.5, w)
    return np.clip(w, 0, 1)


# monotonic part for inverse curve
V_INV = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=float)
P_INV = np.array([0, 0, 0, 45, 175, 440, 810, 1325, 1995, 2695, 3200, 3400, 3450, 3465], dtype=float)
# remove duplicates in power for inverse interpolation; keep first 0 and then positive values
P_INV_UNIQ = np.array([0, 45, 175, 440, 810, 1325, 1995, 2695, 3200, 3400, 3450, 3465], dtype=float)
V_INV_UNIQ = np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=float)


def inverse_power_curve_ramp(p_one_kw: np.ndarray) -> np.ndarray:
    p = np.asarray(p_one_kw, dtype=float)
    p_clip = np.clip(p, P_INV_UNIQ[0], P_INV_UNIQ[-1])
    return np.interp(p_clip, P_INV_UNIQ, V_INV_UNIQ)


def speedcorr_delta_target(df: pd.DataFrame, y: np.ndarray, delta_clip: float = 2.0) -> np.ndarray:
    """Target delta_v = v_target - baseline_speed, only meaningful in ramp. Uses calibration_mw to isolate curve part."""
    y = np.asarray(y, dtype=float)
    n_active = df["active_turbines"].astype(float).clip(lower=1).values
    # subtract residual-bin MW calibration before inverse curve so inverse targets turbine curve component
    cal = df.get("baseline_calibration_mw", pd.Series(0.0, index=df.index)).astype(float).values
    p_target_one_kw = (y - cal) * 1000.0 / n_active
    p_target_one_kw = np.clip(p_target_one_kw, 0.0, 3465.0)
    v_target = inverse_power_curve_ramp(p_target_one_kw)
    delta = v_target - df["baseline_speed_mps"].astype(float).values
    return np.clip(delta, -delta_clip, delta_clip)


def get_speedcorr_training_features(df: pd.DataFrame) -> List[str]:
    # Use already-generated NWP/physics features, but avoid the speedcorr target and target columns.
    X, features = prepare_features(df, has_target=True)
    banned = {"baseline_mw", "baseline_mw_raw", "baseline_calibration_mw"}
    # Keep baseline_speed and phase features; remove calibration target-like fields only if desired.
    return [c for c in features if c not in banned and not c.startswith("speedcorr_")]


def add_speedcorr_features(
    feat_train: pd.DataFrame,
    feat_test: pd.DataFrame,
    cfg: Big5Config,
    iterations: Optional[int] = None,
    random_seed: int = 42,
    verbose: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    if CatBoostRegressor is None:
        raise ImportError("catboost is required for speed-correction features")
    feat_train = feat_train.copy()
    feat_test = feat_test.copy()
    features = get_speedcorr_training_features(feat_train)
    y = feat_train[TARGET_COL].astype(float).values
    delta = speedcorr_delta_target(feat_train, y, cfg.speedcorr_delta_clip)
    w = ramp_weight(feat_train["baseline_speed_mps"].values)
    ramp_mask = w > 0.05
    n = len(feat_train)
    oof = np.zeros(n, dtype=float)
    oof[:] = np.nan
    folds = np.array_split(np.arange(n), cfg.speedcorr_oof_folds)
    iters = int(iterations or cfg.speedcorr_iterations)
    fold_info = []
    for i, val_idx in enumerate(folds):
        train_idx = np.setdiff1d(np.arange(n), val_idx)
        train_idx = train_idx[ramp_mask[train_idx]]
        if len(train_idx) < 200:
            train_idx = np.setdiff1d(np.arange(n), val_idx)
        model = CatBoostRegressor(
            loss_function="MAE",
            eval_metric="MAE",
            iterations=iters,
            learning_rate=cfg.speedcorr_lr,
            depth=cfg.speedcorr_depth,
            l2_leaf_reg=8.0,
            random_seed=random_seed + i,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(Pool(feat_train.iloc[train_idx][features].replace([np.inf, -np.inf], np.nan), delta[train_idx], weight=np.maximum(w[train_idx], 0.1)))
        oof[val_idx] = model.predict(feat_train.iloc[val_idx][features].replace([np.inf, -np.inf], np.nan))
        fold_info.append({"fold": i, "n_train": int(len(train_idx)), "n_valid": int(len(val_idx)), "trees": int(model.tree_count_)})
    oof = np.nan_to_num(oof, nan=0.0)
    # Full model for test and saved inference.
    full_idx = np.where(ramp_mask)[0]
    if len(full_idx) < 200:
        full_idx = np.arange(n)
    full_model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=iters,
        learning_rate=cfg.speedcorr_lr,
        depth=cfg.speedcorr_depth,
        l2_leaf_reg=8.0,
        random_seed=random_seed,
        allow_writing_files=False,
        verbose=verbose,
    )
    full_model.fit(Pool(feat_train.iloc[full_idx][features].replace([np.inf, -np.inf], np.nan), delta[full_idx], weight=np.maximum(w[full_idx], 0.1)))
    test_delta = full_model.predict(feat_test[features].replace([np.inf, -np.inf], np.nan))

    # Add derived features.
    def attach(df: pd.DataFrame, delta_pred: np.ndarray) -> pd.DataFrame:
        df = df.copy()
        ww = ramp_weight(df["baseline_speed_mps"].values)
        delta_pred = np.clip(np.asarray(delta_pred, dtype=float), -cfg.speedcorr_delta_clip, cfg.speedcorr_delta_clip)
        df["speedcorr_delta_v_pred"] = delta_pred
        df["speedcorr_ramp_weight"] = ww
        df["speedcorr_v_adj"] = df["baseline_speed_mps"].astype(float).values + ww * delta_pred
        df["speedcorr_v_adj"] = np.clip(df["speedcorr_v_adj"], 0.0, 25.0)
        p_one = interp_power_curve(df["speedcorr_v_adj"].values)
        cap_turbines = df["active_turbines"].astype(float).values if cfg.baseline_capacity == "active" else np.full(len(df), N_TURBINES_TOTAL)
        df["speedcorr_power_mw_raw"] = p_one * cap_turbines / 1000.0
        df["speedcorr_power_mw_cal"] = df["speedcorr_power_mw_raw"] + df.get("baseline_calibration_mw", 0.0)
        df["speedcorr_power_mw_cal"] = clip_predictions(df["speedcorr_power_mw_cal"].values, df, cfg.clip_mode)
        df["speedcorr_minus_baseline_mw"] = df["speedcorr_power_mw_cal"] - df["baseline_mw"]
        return df

    feat_train = attach(feat_train, oof)
    feat_test = attach(feat_test, test_delta)
    meta = {
        "speedcorr_features": features,
        "speedcorr_fold_info": fold_info,
        "speedcorr_iterations": iters,
        "speedcorr_tree_count": int(full_model.tree_count_),
        "oof_delta_mae_ramp": float(mean_absolute_error(delta[ramp_mask], oof[ramp_mask])) if ramp_mask.any() else None,
        "model": full_model,
    }
    return feat_train, feat_test, meta


# -------------------- shared feature table builder --------------------
def build_feature_tables(
    train_csv: str | Path,
    test_csv: str | Path,
    cfg: Big5Config,
    max_train_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
    add_speedcorr: bool = False,
    random_seed: int = 42,
    verbose: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame, ExperimentConfig, Dict[str, Any], Dict[str, Any]]:
    raw_train = read_dataset(train_csv, has_target=True, max_rows=max_train_rows)
    raw_test = read_dataset(test_csv, has_target=False, max_rows=max_test_rows)
    raw_train["__row_id"] = np.arange(len(raw_train))
    raw_test["__row_id"] = np.arange(len(raw_test))
    base_cfg = base_experiment_config(cfg)
    feat_train = add_base_features(raw_train, config=base_cfg, has_target=True)
    feat_test = add_base_features(raw_test, config=base_cfg, has_target=False)
    calibrator = fit_calibrator(feat_train, feat_train[TARGET_COL], base_cfg)
    feat_train = apply_calibrator(feat_train, calibrator)
    feat_test = apply_calibrator(feat_test, calibrator)
    if cfg.phase_v2:
        feat_train = add_phase_v2_features(feat_train, lags=cfg.phase_lags, leads=cfg.phase_leads, windows=cfg.phase_windows)
        feat_test = add_phase_v2_features(feat_test, lags=cfg.phase_lags, leads=cfg.phase_leads, windows=cfg.phase_windows)
    meta: Dict[str, Any] = {"calibrator": calibrator}
    if add_speedcorr or cfg.speedcorr_features:
        feat_train, feat_test, sc_meta = add_speedcorr_features(feat_train, feat_test, cfg, random_seed=random_seed, verbose=verbose)
        # Save model object separately; remove from JSON metadata later.
        meta["speedcorr_meta"] = {k: v for k, v in sc_meta.items() if k != "model"}
        meta["speedcorr_model"] = sc_meta["model"]
        meta["speedcorr_features"] = sc_meta["speedcorr_features"]
    return feat_train, feat_test, base_cfg, calibrator, meta


# -------------------- CatBoost phase / speedcorr-features experiment --------------------
def fit_catboost_big5(
    train_csv: str | Path,
    test_csv: str | Path,
    out_dir: str | Path,
    cfg: Big5Config,
    iterations: int = 3000,
    final_iterations: int = 650,
    learning_rate: float = 0.03,
    depth: int = 8,
    l2_leaf_reg: float = 8.0,
    random_seed: int = 42,
    max_train_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
    verbose: int = 200,
    oof_folds: int = 5,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_train, feat_test, base_cfg, calibrator, meta = build_feature_tables(
        train_csv, test_csv, cfg,
        max_train_rows=max_train_rows,
        max_test_rows=max_test_rows,
        add_speedcorr=cfg.speedcorr_features,
        random_seed=random_seed,
        verbose=verbose,
    )
    tr_idx, va_idx, te_idx = split_indices_time(feat_train)
    _, features = prepare_features(feat_train, has_target=True)
    model_holdout = train_catboost_residual(
        feat_train.iloc[tr_idx], feat_train.iloc[va_idx], features,
        iterations=iterations, learning_rate=learning_rate, depth=depth,
        l2_leaf_reg=l2_leaf_reg, random_seed=random_seed, verbose=verbose,
    )
    best_iter = model_holdout.get_best_iteration() or model_holdout.tree_count_
    metrics: Dict[str, Any] = {}
    pred_all = np.full(len(feat_train), np.nan)
    for split_name, idx in {"train": tr_idx, "valid": va_idx, "test": te_idx}.items():
        dfp = feat_train.iloc[idx]
        base_pred = clip_predictions(dfp["baseline_mw"].values, dfp, base_cfg.clip_mode)
        final_pred = predict_final(model_holdout, dfp, features, base_cfg)
        pred_all[idx] = final_pred
        y = dfp[TARGET_COL].astype(float).values
        metrics[f"baseline_{split_name}"] = score_metrics(y, base_pred)
        metrics[f"final_{split_name}"] = score_metrics(y, final_pred)

    # Final model on all train.
    model_final = train_catboost_residual(
        feat_train, None, features,
        iterations=final_iterations, learning_rate=learning_rate, depth=depth,
        l2_leaf_reg=l2_leaf_reg, random_seed=random_seed, early_stopping_rounds=0, verbose=verbose,
    )
    for c in features:
        if c not in feat_test.columns:
            feat_test[c] = np.nan
    pred_test = predict_final(model_final, feat_test, features, base_cfg)
    test_out = feat_test[["__row_id", TIME_COL, "baseline_mw_raw", "baseline_calibration_mw", "baseline_mw", "baseline_speed_mps", "available_capacity_mw", REPAIR_COL]].copy()
    if "speedcorr_power_mw_cal" in feat_test.columns:
        for c in ["speedcorr_delta_v_pred", "speedcorr_v_adj", "speedcorr_power_mw_cal", "speedcorr_minus_baseline_mw"]:
            test_out[c] = feat_test[c].values
    test_out["prediction_mw"] = pred_test
    test_out = test_out.sort_values("__row_id").reset_index(drop=True)
    submission = pd.DataFrame({SUBMISSION_COL: test_out["prediction_mw"].values})
    submission.to_csv(out_dir / "submission.csv", index=False)
    test_out.to_csv(out_dir / "test_predictions_full.csv", index=False)

    model_final.save_model(str(out_dir / "catboost_final_model.cbm"))
    if "speedcorr_model" in meta:
        meta["speedcorr_model"].save_model(str(out_dir / "speedcorr_model.cbm"))
    with open(out_dir / "calibrator_final.pkl", "wb") as f:
        pickle.dump(calibrator, f)
    with open(out_dir / "config_big5.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    with open(out_dir / "features.json", "w", encoding="utf-8") as f:
        json.dump(features, f, ensure_ascii=False, indent=2)

    # feature importance
    try:
        fi = pd.DataFrame({"feature": features, "importance": model_holdout.get_feature_importance(Pool(feat_train.iloc[va_idx][features], feat_train.iloc[va_idx][TARGET_COL] - feat_train.iloc[va_idx]["baseline_mw"]))})
        fi = fi.sort_values("importance", ascending=False)
        fi.to_csv(out_dir / "feature_importance_holdout.csv", index=False)
    except Exception:
        pass
    holdout = feat_train[[TIME_COL, TARGET_COL, "baseline_mw", "baseline_mw_raw", "baseline_calibration_mw", "baseline_speed_mps"]].copy()
    holdout["pred_final_mw"] = pred_all
    holdout["split"] = ""
    for split_name, idx in {"train": tr_idx, "valid": va_idx, "test": te_idx}.items():
        holdout.loc[holdout.index[idx], "split"] = split_name
    holdout.to_csv(out_dir / "holdout_predictions.csv", index=False)

    diag = {
        "experiment": asdict(cfg),
        "metrics": metrics,
        "holdout_best_iteration": int(best_iter),
        "final_iterations": int(final_iterations),
        "n_features": int(len(features)),
        "prediction_min_mw": float(np.nanmin(test_out["prediction_mw"])),
        "prediction_max_mw": float(np.nanmax(test_out["prediction_mw"])),
        "prediction_mean_mw": float(np.nanmean(test_out["prediction_mw"])),
        "prediction_na_count": int(test_out["prediction_mw"].isna().sum()),
        "submission_rows_match_test": bool(len(submission) == len(feat_test)),
        "meta": {k: v for k, v in meta.items() if k not in {"speedcorr_model", "calibrator"}},
    }
    with open(out_dir / "metrics_and_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
    _write_metrics_csv(out_dir, metrics)
    return diag


# -------------------- alternative model --------------------
def fit_alt_model_big5(
    train_csv: str | Path,
    test_csv: str | Path,
    out_dir: str | Path,
    cfg: Big5Config,
    final_iterations: int = 650,
    random_seed: int = 42,
    max_train_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_train, feat_test, base_cfg, calibrator, meta = build_feature_tables(
        train_csv, test_csv, cfg, max_train_rows=max_train_rows, max_test_rows=max_test_rows, random_seed=random_seed
    )
    tr_idx, va_idx, te_idx = split_indices_time(feat_train)
    X, features = prepare_features(feat_train, has_target=True)
    y_res = feat_train[TARGET_COL].astype(float).values - feat_train["baseline_mw"].astype(float).values

    # HistGBR supports NaN. It is a different model family and can be useful for blending even if weaker.
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=int(final_iterations),
        learning_rate=0.04,
        max_leaf_nodes=63,
        l2_regularization=0.05,
        random_state=random_seed,
    )
    model.fit(X.iloc[tr_idx], y_res[tr_idx])
    metrics: Dict[str, Any] = {}
    pred_all = np.full(len(feat_train), np.nan)
    for split_name, idx in {"train": tr_idx, "valid": va_idx, "test": te_idx}.items():
        res = model.predict(X.iloc[idx])
        pred = clip_predictions(feat_train.iloc[idx]["baseline_mw"].values + res, feat_train.iloc[idx], base_cfg.clip_mode)
        pred_all[idx] = pred
        metrics[f"final_{split_name}"] = score_metrics(feat_train.iloc[idx][TARGET_COL].values, pred)
        metrics[f"baseline_{split_name}"] = score_metrics(feat_train.iloc[idx][TARGET_COL].values, feat_train.iloc[idx]["baseline_mw"].values)
    # Final refit on all train
    model.fit(X, y_res)
    for c in features:
        if c not in feat_test.columns:
            feat_test[c] = np.nan
    res_test = model.predict(feat_test[features].replace([np.inf, -np.inf], np.nan))
    pred_test = clip_predictions(feat_test["baseline_mw"].values + res_test, feat_test, base_cfg.clip_mode)
    test_out = feat_test[["__row_id", TIME_COL, "baseline_mw_raw", "baseline_calibration_mw", "baseline_mw", "baseline_speed_mps"]].copy()
    test_out["prediction_mw"] = pred_test
    test_out = test_out.sort_values("__row_id").reset_index(drop=True)
    pd.DataFrame({SUBMISSION_COL: test_out["prediction_mw"].values}).to_csv(out_dir / "submission.csv", index=False)
    test_out.to_csv(out_dir / "test_predictions_full.csv", index=False)
    with open(out_dir / "alt_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(out_dir / "config_big5.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    with open(out_dir / "features.json", "w", encoding="utf-8") as f:
        json.dump(features, f, ensure_ascii=False, indent=2)
    diag = {
        "experiment": asdict(cfg),
        "model_type": "HistGradientBoostingRegressor",
        "metrics": metrics,
        "n_features": len(features),
        "prediction_mean_mw": float(np.mean(test_out["prediction_mw"])),
        "prediction_min_mw": float(np.min(test_out["prediction_mw"])),
        "prediction_max_mw": float(np.max(test_out["prediction_mw"])),
        "submission_rows_match_test": bool(len(test_out) == len(feat_test)),
    }
    with open(out_dir / "metrics_and_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
    _write_metrics_csv(out_dir, metrics)
    return diag


# -------------------- peak correction experiment --------------------
def _fit_base_oof_predictions(
    feat_train: pd.DataFrame,
    base_cfg: ExperimentConfig,
    features: List[str],
    iterations: int,
    learning_rate: float,
    depth: int,
    random_seed: int,
    folds: int = 5,
    verbose: int = 0,
) -> np.ndarray:
    n = len(feat_train)
    oof = np.full(n, np.nan)
    fold_indices = np.array_split(np.arange(n), folds)
    for i, val_idx in enumerate(fold_indices):
        train_idx = np.setdiff1d(np.arange(n), val_idx)
        print(f"[exp25] internal OOF fold {i + 1}/{len(fold_indices)}: train={len(train_idx)}, valid={len(val_idx)}")
        model = train_catboost_residual(
            feat_train.iloc[train_idx], None, features,
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=8.0,
            random_seed=random_seed + i,
            early_stopping_rounds=0,
            verbose=verbose,
        )
        oof[val_idx] = predict_final(model, feat_train.iloc[val_idx], features, base_cfg)
    return oof


def _catboost_selected_tree_count(model: Any, fallback: int, min_iterations: int = 50) -> int:
    best = model.get_best_iteration() if hasattr(model, "get_best_iteration") else None
    if best is not None and int(best) >= 0:
        selected = int(best) + 1
    else:
        selected = getattr(model, "tree_count_", None)
        if selected is None:
            selected = fallback
        selected = int(selected)
    return int(max(min_iterations, min(int(fallback), selected)))


def _auto_eval_indices(n: int, train_frac: float = 0.80, min_train: int = 1000, min_eval: int = 500) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if n < min_train + min_eval:
        return None, None
    n_train = int(n * train_frac)
    n_train = max(min_train, min(n_train, n - min_eval))
    idx = np.arange(n)
    return idx[:n_train], idx[n_train:]


def _select_base_iterations(
    feat_train: pd.DataFrame,
    features: List[str],
    max_iterations: int,
    learning_rate: float,
    depth: int,
    l2_leaf_reg: float,
    random_seed: int,
    verbose: int,
    train_frac: float,
    od_wait: int,
    min_iterations: int,
) -> Dict[str, Any]:
    tr_idx, va_idx = _auto_eval_indices(len(feat_train), train_frac=train_frac)
    meta: Dict[str, Any] = {
        "model": "base_residual_catboost",
        "max_iterations": int(max_iterations),
        "selected_iterations": int(max_iterations),
    }
    if tr_idx is None or va_idx is None:
        meta["status"] = "skipped_small_dataset"
        return meta
    model = train_catboost_residual(
        feat_train.iloc[tr_idx],
        feat_train.iloc[va_idx],
        features,
        iterations=max_iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=random_seed,
        early_stopping_rounds=od_wait,
        verbose=verbose,
    )
    selected = _catboost_selected_tree_count(model, max_iterations, min_iterations=min_iterations)
    meta.update(
        {
            "status": "selected",
            "train_rows": int(len(tr_idx)),
            "eval_rows": int(len(va_idx)),
            "selected_iterations": selected,
            "probe_tree_count": int(getattr(model, "tree_count_", selected)),
        }
    )
    return meta


def _select_peak_classifier_iterations(
    X: pd.DataFrame,
    y: np.ndarray,
    max_iterations: int,
    depth: int,
    random_seed: int,
    verbose: int,
    train_frac: float,
    od_wait: int,
    min_iterations: int,
) -> Dict[str, Any]:
    tr_idx, va_idx = _auto_eval_indices(len(X), train_frac=train_frac)
    meta: Dict[str, Any] = {
        "model": "peak_classifier_catboost",
        "max_iterations": int(max_iterations),
        "selected_iterations": int(max_iterations),
    }
    if tr_idx is None or va_idx is None:
        meta["status"] = "skipped_small_dataset"
        return meta
    if len(np.unique(y[tr_idx])) < 2:
        meta["status"] = "skipped_one_class_train_split"
        return meta
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=max_iterations,
        learning_rate=0.03,
        depth=depth,
        l2_leaf_reg=10.0,
        random_seed=random_seed,
        allow_writing_files=False,
        verbose=verbose,
        auto_class_weights="Balanced",
        od_type="Iter",
        od_wait=od_wait,
    )
    model.fit(Pool(X.iloc[tr_idx], y[tr_idx]), eval_set=Pool(X.iloc[va_idx], y[va_idx]), use_best_model=True)
    selected = _catboost_selected_tree_count(model, max_iterations, min_iterations=min_iterations)
    meta.update(
        {
            "status": "selected",
            "train_rows": int(len(tr_idx)),
            "eval_rows": int(len(va_idx)),
            "selected_iterations": selected,
            "probe_tree_count": int(getattr(model, "tree_count_", selected)),
        }
    )
    return meta


def _select_peak_regressor_iterations(
    X: pd.DataFrame,
    y: np.ndarray,
    max_iterations: int,
    depth: int,
    random_seed: int,
    verbose: int,
    train_frac: float,
    od_wait: int,
    min_iterations: int,
) -> Dict[str, Any]:
    tr_idx, va_idx = _auto_eval_indices(len(X), train_frac=train_frac)
    meta: Dict[str, Any] = {
        "model": "peak_size_catboost",
        "max_iterations": int(max_iterations),
        "selected_iterations": int(max_iterations),
    }
    if tr_idx is None or va_idx is None:
        meta["status"] = "skipped_small_dataset"
        return meta
    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=max_iterations,
        learning_rate=0.03,
        depth=depth,
        l2_leaf_reg=10.0,
        random_seed=random_seed,
        allow_writing_files=False,
        verbose=verbose,
        od_type="Iter",
        od_wait=od_wait,
    )
    model.fit(Pool(X.iloc[tr_idx], y[tr_idx]), eval_set=Pool(X.iloc[va_idx], y[va_idx]), use_best_model=True)
    selected = _catboost_selected_tree_count(model, max_iterations, min_iterations=min_iterations)
    meta.update(
        {
            "status": "selected",
            "train_rows": int(len(tr_idx)),
            "eval_rows": int(len(va_idx)),
            "selected_iterations": selected,
            "probe_tree_count": int(getattr(model, "tree_count_", selected)),
        }
    )
    return meta


def fit_peak_correction_big5(
    train_csv: str | Path,
    test_csv: str | Path,
    out_dir: str | Path,
    cfg: Big5Config,
    iterations: int = 1200,
    final_iterations: int = 650,
    learning_rate: float = 0.03,
    depth: int = 8,
    random_seed: int = 42,
    max_train_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
    verbose: int = 200,
    oof_folds: int = 5,
    auto_select_iterations: bool = False,
    auto_select_peak_iterations: Optional[bool] = None,
    auto_iteration_train_frac: float = 0.80,
    auto_iteration_od_wait: int = 200,
    auto_iteration_min_iterations: int = 50,
) -> Dict[str, Any]:
    if CatBoostRegressor is None or CatBoostClassifier is None:
        raise ImportError("catboost is required for peak correction")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_train, feat_test, base_cfg, calibrator, meta = build_feature_tables(
        train_csv, test_csv, cfg, max_train_rows=max_train_rows, max_test_rows=max_test_rows, random_seed=random_seed, verbose=verbose
    )
    _, features = prepare_features(feat_train, has_target=True)
    if auto_select_peak_iterations is None:
        auto_select_peak_iterations = auto_select_iterations
    selection_meta: Dict[str, Any] = {
        "enabled": bool(auto_select_iterations),
        "peak_enabled": bool(auto_select_peak_iterations),
        "train_frac": float(auto_iteration_train_frac),
        "od_wait": int(auto_iteration_od_wait),
        "min_iterations": int(auto_iteration_min_iterations),
    }
    base_iterations = int(iterations)
    base_final_iterations = int(final_iterations)
    if auto_select_iterations:
        base_selection = _select_base_iterations(
            feat_train,
            features,
            max_iterations=int(iterations),
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=8.0,
            random_seed=random_seed,
            verbose=verbose,
            train_frac=auto_iteration_train_frac,
            od_wait=auto_iteration_od_wait,
            min_iterations=auto_iteration_min_iterations,
        )
        selection_meta["base"] = base_selection
        base_iterations = int(base_selection["selected_iterations"])
        base_final_iterations = base_iterations
    # OOF base predictions for peak labels and sister-stacker train features.
    # Keep this visible: otherwise long CatBoost folds look like a frozen preprocessing step.
    print(f"[exp25] internal base OOF: folds={oof_folds}, rows={len(feat_train)}, features={len(features)}, iterations={base_iterations}")
    oof_base = _fit_base_oof_predictions(
        feat_train,
        base_cfg,
        features,
        base_iterations,
        learning_rate,
        depth,
        random_seed,
        folds=oof_folds,
        verbose=verbose,
    )
    y = feat_train[TARGET_COL].astype(float).values
    # Persist OOF base predictions immediately. The sister stacker must use these,
    # not predictions from a model fitted on the same training rows.
    train_oof_out = feat_train[["__row_id", TIME_COL, TARGET_COL, "baseline_mw", "baseline_speed_mps"]].copy()
    train_oof_out["oof_base_prediction_mw"] = clip_predictions(oof_base, feat_train, base_cfg.clip_mode)
    train_oof_out = train_oof_out.sort_values("__row_id").reset_index(drop=True)
    train_oof_out.to_csv(out_dir / "train_predictions_oof.csv", index=False)

    err = y - oof_base
    speed = feat_train["baseline_speed_mps"].values
    ramp = (speed >= 5.0) & (speed <= 11.0)
    # Conservative positive peak definition.
    threshold = max(cfg.peak_error_threshold_mw, float(np.nanquantile(err[ramp], 0.80)) if ramp.any() else cfg.peak_error_threshold_mw)
    peak_y = ((err > threshold) & ramp).astype(int)
    peak_size = np.maximum(0.0, err)
    X = feat_train[features].replace([np.inf, -np.inf], np.nan)
    peak_classifier_iterations = int(cfg.peak_iterations)
    peak_regressor_iterations = int(cfg.peak_iterations)
    if auto_select_peak_iterations:
        clf_selection = _select_peak_classifier_iterations(
            X,
            peak_y,
            max_iterations=int(cfg.peak_iterations),
            depth=int(cfg.peak_depth),
            random_seed=random_seed,
            verbose=verbose,
            train_frac=auto_iteration_train_frac,
            od_wait=auto_iteration_od_wait,
            min_iterations=auto_iteration_min_iterations,
        )
        reg_selection = _select_peak_regressor_iterations(
            X,
            peak_size,
            max_iterations=int(cfg.peak_iterations),
            depth=int(cfg.peak_depth),
            random_seed=random_seed + 101,
            verbose=verbose,
            train_frac=auto_iteration_train_frac,
            od_wait=auto_iteration_od_wait,
            min_iterations=auto_iteration_min_iterations,
        )
        selection_meta["peak_classifier"] = clf_selection
        selection_meta["peak_regressor"] = reg_selection
        peak_classifier_iterations = int(clf_selection["selected_iterations"])
        peak_regressor_iterations = int(reg_selection["selected_iterations"])
    # Classifier: peak probability.
    clf = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=peak_classifier_iterations,
        learning_rate=0.03,
        depth=cfg.peak_depth,
        l2_leaf_reg=10.0,
        random_seed=random_seed,
        allow_writing_files=False,
        verbose=verbose,
        auto_class_weights="Balanced",
    )
    clf.fit(Pool(X, peak_y))
    # Regressor: positive peak size. Train on all with zero for non-peaks for stability.
    reg = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=peak_regressor_iterations,
        learning_rate=0.03,
        depth=cfg.peak_depth,
        l2_leaf_reg=10.0,
        random_seed=random_seed + 101,
        allow_writing_files=False,
        verbose=verbose,
    )
    reg.fit(Pool(X, peak_size))
    # Final base model on full train.
    base_model = train_catboost_residual(
        feat_train, None, features,
        iterations=base_final_iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=8.0,
        random_seed=random_seed,
        early_stopping_rounds=0,
        verbose=verbose,
    )
    for c in features:
        if c not in feat_test.columns:
            feat_test[c] = np.nan
    X_test = feat_test[features].replace([np.inf, -np.inf], np.nan)
    base_pred_test = predict_final(base_model, feat_test, features, base_cfg)
    prob = clf.predict_proba(X_test)[:, 1]
    size = np.maximum(0.0, reg.predict(X_test))
    rw = ramp_weight(feat_test["baseline_speed_mps"].values)
    add = cfg.peak_lambda * prob * size * rw * (prob >= cfg.peak_prob_threshold)
    pred_test = clip_predictions(base_pred_test + add, feat_test, base_cfg.clip_mode)
    test_out = feat_test[["__row_id", TIME_COL, "baseline_mw", "baseline_speed_mps"]].copy()
    test_out["base_prediction_mw"] = base_pred_test
    test_out["peak_prob"] = prob
    test_out["peak_size_pred_mw"] = size
    test_out["peak_add_mw"] = add
    test_out["prediction_mw"] = pred_test
    test_out = test_out.sort_values("__row_id").reset_index(drop=True)
    pd.DataFrame({SUBMISSION_COL: test_out["prediction_mw"].values}).to_csv(out_dir / "submission.csv", index=False)
    test_out.to_csv(out_dir / "test_predictions_full.csv", index=False)
    base_model.save_model(str(out_dir / "base_catboost_model.cbm"))
    clf.save_model(str(out_dir / "peak_classifier.cbm"))
    reg.save_model(str(out_dir / "peak_size_regressor.cbm"))
    with open(out_dir / "config_big5.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    with open(out_dir / "features.json", "w", encoding="utf-8") as f:
        json.dump(features, f, ensure_ascii=False, indent=2)
    # OOF diagnostic metrics before/after simulated peak on train using OOF base + in-sample peak models (diagnostic only)
    diag = {
        "experiment": asdict(cfg),
        "peak_threshold_mw": float(threshold),
        "peak_rate": float(peak_y.mean()),
        "oof_base_score_pct": float(mean_absolute_error(y, oof_base) / FARM_CAPACITY_MW * 100.0),
        "oof_folds": int(oof_folds),
        "base_oof_iterations": int(base_iterations),
        "base_final_iterations": int(base_final_iterations),
        "peak_classifier_iterations": int(peak_classifier_iterations),
        "peak_regressor_iterations": int(peak_regressor_iterations),
        "auto_iteration_selection": selection_meta,
        "train_oof_path": str(out_dir / "train_predictions_oof.csv"),
        "prediction_mean_mw": float(test_out["prediction_mw"].mean()),
        "peak_add_mean_mw": float(test_out["peak_add_mw"].mean()),
        "peak_add_nonzero_count": int((test_out["peak_add_mw"] > 0).sum()),
        "submission_rows_match_test": bool(len(test_out) == len(feat_test)),
    }
    with open(out_dir / "metrics_and_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
    return diag


# -------------------- blend helpers --------------------
def read_submission(path: str | Path) -> pd.Series:
    df = pd.read_csv(path)
    if SUBMISSION_COL in df.columns:
        return df[SUBMISSION_COL].astype(float)
    if len(df.columns) != 1:
        raise ValueError(f"Expected one-column submission at {path}, got columns: {list(df.columns)}")
    return df.iloc[:, 0].astype(float)


def write_blend(sources: List[Tuple[str, Path, float]], out_path: str | Path) -> Dict[str, Any]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds = []
    weights = []
    names = []
    for name, path, w in sources:
        s = read_submission(path)
        preds.append(s.values)
        weights.append(float(w))
        names.append(name)
    n = len(preds[0])
    if any(len(p) != n for p in preds):
        raise ValueError("All submissions must have the same number of rows")
    weights_arr = np.asarray(weights, dtype=float)
    weights_arr = weights_arr / weights_arr.sum()
    arr = np.vstack(preds)
    blend = np.average(arr, axis=0, weights=weights_arr)
    blend = np.clip(blend, 0.0, FARM_CAPACITY_MW)
    pd.DataFrame({SUBMISSION_COL: blend}).to_csv(out_path, index=False)
    meta = {
        "out_path": str(out_path),
        "n_rows": int(n),
        "sources": [{"name": n, "path": str(p), "weight": float(w)} for n, p, w in sources],
        "normalized_weights": weights_arr.tolist(),
        "prediction_mean_mw": float(blend.mean()),
        "prediction_min_mw": float(blend.min()),
        "prediction_max_mw": float(blend.max()),
    }
    with open(out_path.parent / "blend_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _write_metrics_csv(out_dir: Path, metrics: Dict[str, Any]) -> None:
    rows = []
    for k, m in metrics.items():
        if not isinstance(m, dict):
            continue
        method, split = k.rsplit("_", 1)
        rows.append({"method": method, "split": split, **m})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "metrics_summary.csv", index=False)


def run_experiment(
    exp_name: str,
    train_csv: str | Path,
    test_csv: str | Path,
    out_dir: str | Path,
    iterations: int = 3000,
    final_iterations: int = 650,
    learning_rate: float = 0.03,
    depth: int = 8,
    random_seed: int = 42,
    max_train_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
    verbose: int = 200,
    oof_folds: int = 5,
) -> Dict[str, Any]:
    if exp_name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment {exp_name}. Available: {list(EXPERIMENTS)}")
    cfg = EXPERIMENTS[exp_name]
    if cfg.mode in {"phase_v2", "speedcorr_features"}:
        return fit_catboost_big5(train_csv, test_csv, out_dir, cfg, iterations, final_iterations, learning_rate, depth, random_seed=random_seed, max_train_rows=max_train_rows, max_test_rows=max_test_rows, verbose=verbose)
    if cfg.mode == "peak_correction":
        return fit_peak_correction_big5(train_csv, test_csv, out_dir, cfg, iterations=min(iterations, 1600), final_iterations=final_iterations, learning_rate=learning_rate, depth=depth, random_seed=random_seed, max_train_rows=max_train_rows, max_test_rows=max_test_rows, verbose=verbose)
    if cfg.mode == "alt_model":
        return fit_alt_model_big5(train_csv, test_csv, out_dir, cfg, final_iterations=final_iterations, random_seed=random_seed, max_train_rows=max_train_rows, max_test_rows=max_test_rows)
    raise ValueError(f"Unsupported mode: {cfg.mode}")
