from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from advanced_stacker_experiments.run_advanced_stacker_experiments import (  # noqa: E402
    REPAIR_COL,
    TARGET_COL,
    TIME_COL,
    add_wind_direction_sincos,
    experiment_specs,
    make_raw_weather_feature_frame,
    read_source_predictions,
    run_experiment,
)
from wind_delta_experiments.power_curve_utils import (  # noqa: E402
    FARM_CAPACITY_MW,
    N_TURBINES_TOTAL,
    RATED_POWER_ONE_MW,
    farm_power_mw_from_speed,
    inverse_farm_power_to_speed,
)

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
warnings.filterwarnings("ignore", category=PerformanceWarning)

SOURCE_ALIASES = {
    "competition": "competition_openmeteo",
    "comp": "competition_openmeteo",
    "competition_openmeteo": "competition_openmeteo",
    "gfs": "gfs_global",
    "gfs_global": "gfs_global",
    "icon": "icon_global",
    "icon_global": "icon_global",
    "gem": "gem_global",
    "gem_global": "gem_global",
}

SPEED_BINS = np.array([0, 3, 5, 6, 7, 8, 9, 10, 11, 13, 18, 25, 40], dtype=float)
DISAGREEMENT_BINS = np.array([-0.01, 5, 12, 18, 35, 1000], dtype=float)
PRED_BINS = np.array([-0.01, 10, 25, 45, 65, 80, FARM_CAPACITY_MW + 1], dtype=float)


def resolve_sister_stack_dir(path_text: str) -> Path:
    requested = Path(path_text)
    if requested.exists():
        return requested
    candidates = [
        REPO_ROOT / path_text,
        REPO_ROOT / "sister_stacking_best_7517_solution_20260516_02" / "data" / "sister_stack",
        REPO_ROOT / "sister_stack_stacker_experiment_blocks" / "data" / "sister_stack",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find sister_stack_dir: {path_text}")


def resolve_sources(text: str) -> list[str]:
    out = []
    for part in text.split(","):
        key = part.strip()
        if not key:
            continue
        out.append(SOURCE_ALIASES.get(key, key))
    return out


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_submission(pred: np.ndarray, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = np.clip(np.asarray(pred, dtype=float), 0.0, FARM_CAPACITY_MW)
    sub = pd.DataFrame({"Выработка. Результирующий рассчет": pred})
    path = out_dir / "submission.csv"
    sub.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
    return path


def nmae_pct(y_true, pred) -> float:
    return mean_absolute_error(y_true, pred) / FARM_CAPACITY_MW * 100.0


def blocked_folds(n: int, folds: int = 5, purge: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n)
    blocks = np.array_split(idx, folds)
    out = []
    for block in blocks:
        valid = block
        train_mask = np.ones(n, dtype=bool)
        lo = max(0, int(valid[0]) - purge)
        hi = min(n, int(valid[-1]) + purge + 1)
        train_mask[lo:hi] = False
        out.append((idx[train_mask], valid))
    return out


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    banned = {TIME_COL, TARGET_COL}
    return [
        c for c in df.columns
        if c not in banned
        and not c.startswith("_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def calc_alpha(v_low, h_low: float, v_high, h_high: float) -> pd.Series:
    v_low = pd.to_numeric(v_low, errors="coerce")
    v_high = pd.to_numeric(v_high, errors="coerce")
    alpha = pd.Series(np.nan, index=v_low.index, dtype=float)
    mask = (v_low > 0) & (v_high > 0)
    alpha.loc[mask] = np.log(v_high.loc[mask] / v_low.loc[mask]) / np.log(h_high / h_low)
    return alpha.clip(-0.5, 1.0)


def estimate_rews_raw(raw: pd.DataFrame) -> pd.Series:
    v80 = pd.to_numeric(raw["wind_speed_80m"], errors="coerce")
    v120 = pd.to_numeric(raw["wind_speed_120m"], errors="coerce")
    alpha = calc_alpha(v80, 80.0, v120, 120.0).fillna(0.14)
    heights = np.linspace(18.0, 150.0, 17)
    vals = [(v80 * (h / 80.0) ** alpha).clip(lower=0) ** 3 for h in heights]
    return (pd.concat(vals, axis=1).mean(axis=1)) ** (1.0 / 3.0)


def add_physics_speed_features(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    v80 = pd.to_numeric(out["wind_speed_80m"], errors="coerce")
    v120 = pd.to_numeric(out["wind_speed_120m"], errors="coerce")
    alpha = calc_alpha(v80, 80.0, v120, 120.0).fillna(0.14)
    out["wind_speed_84m"] = v80 * (84.0 / 80.0) ** alpha
    out["rews_raw"] = estimate_rews_raw(out)
    t80 = pd.to_numeric(out["temperature_80m"], errors="coerce")
    t120 = pd.to_numeric(out["temperature_120m"], errors="coerce")
    out["temperature_84m"] = t80 + (84.0 - 80.0) * (t120 - t80) / 40.0
    p_pa = pd.to_numeric(out["pressure_msl"], errors="coerce") * 100.0
    t_k = out["temperature_84m"] + 273.15
    out["pressure_hub_pa"] = p_pa * np.exp(-9.80665 * 84.0 / (287.05 * t_k.clip(lower=200)))
    out["air_density"] = out["pressure_hub_pa"] / (287.05 * t_k.clip(lower=200))
    out["v_source_ms"] = out["rews_raw"] * (out["air_density"] / 1.225) ** (1.0 / 3.0)
    out["rews_minus_hub"] = out["rews_raw"] - out["wind_speed_84m"]
    out["rews_to_hub_ratio"] = out["rews_raw"] / out["wind_speed_84m"].clip(lower=1e-6)
    out["shear_80_120"] = (v120 - v80) / out["wind_speed_84m"].clip(lower=1e-6)
    if "wind_speed_10m" in out.columns:
        v10 = pd.to_numeric(out["wind_speed_10m"], errors="coerce")
        out["shear_10_80"] = (v80 - v10) / out["wind_speed_84m"].clip(lower=1e-6)
    return out


def safe_shift_by_hours(df: pd.DataFrame, col: str, periods: int) -> pd.Series:
    if periods == 0:
        return df[col]
    shifted = df[col].shift(periods)
    dt = pd.to_datetime(df[TIME_COL])
    if periods > 0:
        ok = (dt - dt.shift(periods)) == pd.Timedelta(hours=periods)
    else:
        ok = (dt.shift(-periods) - dt) == pd.Timedelta(hours=-periods)
    return shifted.where(ok, np.nan)


def add_gap_safe_phase_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col not in out.columns:
            continue
        for k in [1, 2, 3, 4, 6]:
            out[f"{col}_lag{k}h"] = safe_shift_by_hours(out, col, k)
            out[f"{col}_lead{k}h"] = safe_shift_by_hours(out, col, -k)
        out[f"{col}_delta_lag1h"] = out[col] - out[f"{col}_lag1h"]
        out[f"{col}_delta_lead1h"] = out[f"{col}_lead1h"] - out[col]
        for w in [3, 5, 7]:
            members = [out[col]]
            members += [safe_shift_by_hours(out, col, k) for k in range(1, w)]
            past = pd.concat(members, axis=1)
            half = max(1, w // 2)
            center = pd.concat(
                [safe_shift_by_hours(out, col, k) for k in range(half, 0, -1)]
                + [out[col]]
                + [safe_shift_by_hours(out, col, -k) for k in range(1, half + 1)],
                axis=1,
            )
            out[f"{col}_past_max_{w}h"] = past.max(axis=1, skipna=True)
            out[f"{col}_past_min_{w}h"] = past.min(axis=1, skipna=True)
            out[f"{col}_past_mean_{w}h"] = past.mean(axis=1, skipna=True)
            out[f"{col}_center_max_{w}h"] = center.max(axis=1, skipna=True)
            out[f"{col}_center_min_{w}h"] = center.min(axis=1, skipna=True)
            out[f"{col}_center_mean_{w}h"] = center.mean(axis=1, skipna=True)
        out[f"{col}_is_rising_around"] = ((out[f"{col}_lead1h"] > out[col]) & (out[col] > out[f"{col}_lag1h"])).astype(float)
        out[f"{col}_is_falling_around"] = ((out[f"{col}_lead1h"] < out[col]) & (out[col] < out[f"{col}_lag1h"])).astype(float)
    return out


def active_turbines_from_raw(raw: pd.DataFrame) -> pd.Series:
    if REPAIR_COL in raw.columns:
        repair = pd.to_numeric(raw[REPAIR_COL], errors="coerce").fillna(0.0).clip(0, N_TURBINES_TOTAL)
        return (N_TURBINES_TOTAL - repair).clip(0, N_TURBINES_TOTAL)
    return pd.Series(float(N_TURBINES_TOTAL), index=raw.index)


def load_raw_source(sister_stack_dir: Path, source: str, split: str) -> pd.DataFrame:
    path = sister_stack_dir / "prepared" / source / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path)
    raw[TIME_COL] = pd.to_datetime(raw[TIME_COL])
    raw = raw.sort_values(TIME_COL).reset_index(drop=True)
    raw = add_physics_speed_features(raw)
    raw = add_wind_direction_sincos(raw, normalize=True, sectors=True)
    raw["active_turbines"] = active_turbines_from_raw(raw)
    raw["available_capacity_mw"] = raw["active_turbines"] * RATED_POWER_ONE_MW
    dt = raw[TIME_COL]
    raw["hour"] = dt.dt.hour.astype(float)
    raw["month"] = dt.dt.month.astype(float)
    raw["dayofyear"] = dt.dt.dayofyear.astype(float)
    raw["hour_sin"] = np.sin(2 * np.pi * raw["hour"] / 24.0)
    raw["hour_cos"] = np.cos(2 * np.pi * raw["hour"] / 24.0)
    raw["month_sin"] = np.sin(2 * np.pi * raw["month"] / 12.0)
    raw["month_cos"] = np.cos(2 * np.pi * raw["month"] / 12.0)
    raw = add_gap_safe_phase_features(raw, ["v_source_ms", "rews_raw", "wind_speed_80m", "wind_speed_120m"])
    return raw


def load_all_raw(sister_stack_dir: Path, sources: list[str], split: str) -> dict[str, pd.DataFrame]:
    return {source: load_raw_source(sister_stack_dir, source, split) for source in sources}


def add_source_disagreement(train_df: pd.DataFrame, valid_df: pd.DataFrame, pred_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    def attach(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        vals = out[pred_cols].astype(float)
        out["source_pred_mean"] = vals.mean(axis=1)
        out["source_pred_std"] = vals.std(axis=1).fillna(0.0)
        out["source_pred_min"] = vals.min(axis=1)
        out["source_pred_max"] = vals.max(axis=1)
        out["source_pred_range"] = out["source_pred_max"] - out["source_pred_min"]
        return out
    return attach(train_df), attach(valid_df)


def build_label_frame(base_df: pd.DataFrame, raw_by_source: dict[str, pd.DataFrame], sources: list[str]) -> pd.DataFrame:
    comp_raw = raw_by_source["competition_openmeteo"] if "competition_openmeteo" in raw_by_source else next(iter(raw_by_source.values()))
    meta = comp_raw[[TIME_COL, "active_turbines", "available_capacity_mw"]].copy()
    out = base_df[[TIME_COL, TARGET_COL]].merge(meta, on=TIME_COL, how="left", sort=False)
    out["active_turbines"] = out["active_turbines"].fillna(N_TURBINES_TOTAL)
    out["available_capacity_mw"] = out["available_capacity_mw"].fillna(FARM_CAPACITY_MW)
    out["v_eff_label_ms"], out["valid_inverse_mask"] = inverse_farm_power_to_speed(
        out[TARGET_COL].astype(float).to_numpy(),
        out["active_turbines"].astype(float).to_numpy(),
    )
    target_frac = out[TARGET_COL].astype(float) / out["available_capacity_mw"].clip(lower=1e-6)
    out["target_frac"] = target_frac
    out["inverse_label_quality"] = np.select(
        [
            out["active_turbines"] <= 0,
            target_frac < 0.03,
            (target_frac >= 0.03) & (target_frac <= 0.90),
            (target_frac > 0.90) & (target_frac <= 0.98),
            target_frac > 0.98,
        ],
        ["invalid", "low_power", "ramp_valid", "near_rated", "rated_ambiguous"],
        default="invalid",
    )
    for source in sources:
        src = raw_by_source[source][[TIME_COL, "v_source_ms"]].rename(columns={"v_source_ms": f"v_source_{source}_ms"})
        out = out.merge(src, on=TIME_COL, how="left", sort=False)
        v_source = out[f"v_source_{source}_ms"].astype(float)
        weight = np.zeros(len(out), dtype=float)
        quality = out["inverse_label_quality"].astype(str)
        ramp_valid = quality == "ramp_valid"
        low_power = quality == "low_power"
        near_rated = quality == "near_rated"
        rated_ambiguous = quality == "rated_ambiguous"
        shutdown_like = (target_frac <= 0.10) & (v_source >= 10.0)

        # The inverse power curve is informative mostly on the rising ramp.
        # Low-power, rated plateau and shutdown-like rows get little or no weight.
        ramp_zone = (v_source >= 5.0) & (v_source <= 12.0)
        weight[ramp_valid & ramp_zone] = 1.0
        weight[ramp_valid & ~ramp_zone] = 0.35
        weight[low_power] = 0.05
        weight[near_rated] = 0.20
        weight[rated_ambiguous] = 0.0
        weight[shutdown_like] = 0.0
        weight[~out["valid_inverse_mask"].astype(bool).to_numpy()] = 0.0
        out[f"sample_weight_{source}"] = weight
        out[f"delta_v_label_{source}_ms"] = out["v_eff_label_ms"] - v_source
    return out


def source_feature_frame(
    base_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    source: str,
    pred_cols: list[str],
) -> pd.DataFrame:
    raw_numeric = raw_df[[TIME_COL] + numeric_feature_columns(raw_df)].copy()
    out = base_df[[TIME_COL] + pred_cols + ["source_pred_mean", "source_pred_std", "source_pred_range"]].merge(
        raw_numeric, on=TIME_COL, how="left", sort=False
    )
    out["source_name_idx"] = float(["competition_openmeteo", "gfs_global", "icon_global", "gem_global"].index(source))
    X = out[numeric_feature_columns(out)].replace([np.inf, -np.inf], np.nan)
    return X


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return 0.0
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cutoff = w.sum() * 0.5
    return float(v[np.searchsorted(np.cumsum(w), cutoff)])


def fit_table_delta(train_feat: pd.DataFrame, y_delta: np.ndarray, weights: np.ndarray) -> dict:
    v = train_feat["v_source_ms"].astype(float).to_numpy()
    speed_bin = np.digitize(v, SPEED_BINS, right=False) - 1
    table = {}
    global_med = weighted_median(y_delta, weights)
    for b in sorted(set(speed_bin[np.isfinite(v)])):
        m = speed_bin == b
        if np.sum(m & (weights > 0)) >= 30:
            table[int(b)] = weighted_median(y_delta[m], weights[m])
    return {"global": global_med, "table": table}


def predict_table_delta(model: dict, feat: pd.DataFrame) -> np.ndarray:
    v = feat["v_source_ms"].astype(float).to_numpy()
    bins = np.digitize(v, SPEED_BINS, right=False) - 1
    return np.array([model["table"].get(int(b), model["global"]) for b in bins], dtype=float)


def make_delta_model(model_name: str, smoke: bool, seed: int):
    if model_name != "histgbm":
        raise ValueError(model_name)
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.035,
        max_iter=40 if smoke else 160,
        max_leaf_nodes=7 if smoke else 11,
        min_samples_leaf=180 if smoke else 120,
        l2_regularization=0.1,
        random_state=seed,
        early_stopping=False,
    )


def apply_delta(v_source: np.ndarray, delta: np.ndarray, active: np.ndarray, cap: float = 2.0, alpha: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    delta = np.asarray(delta, dtype=float)
    delta = np.clip(delta, -cap, cap) * alpha
    v_adj = np.clip(np.asarray(v_source, dtype=float) + delta, 0.0, 25.0)
    pred = farm_power_mw_from_speed(v_adj, active)
    return delta, np.clip(pred, 0.0, FARM_CAPACITY_MW)


def run_per_source_delta(
    exp_id: str,
    model_kind: str,
    base_train: pd.DataFrame,
    base_valid: pd.DataFrame,
    raw_train: dict[str, pd.DataFrame],
    raw_valid: dict[str, pd.DataFrame],
    labels: pd.DataFrame,
    sources: list[str],
    pred_cols: list[str],
    out_dir: Path,
    smoke: bool,
    seed: int,
) -> dict:
    folds = blocked_folds(len(base_train), folds=2 if smoke else 5, purge=6)
    models_dir = out_dir / exp_id / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    train_outputs = labels[[TIME_COL, TARGET_COL, "v_eff_label_ms", "inverse_label_quality"]].copy()
    valid_outputs = base_valid[[TIME_COL]].copy()
    diagnostics = []
    for source in sources:
        X_train = source_feature_frame(base_train, raw_train[source], source, pred_cols)
        X_valid = source_feature_frame(base_valid, raw_valid[source], source, pred_cols)
        y_delta = labels[f"delta_v_label_{source}_ms"].astype(float).to_numpy()
        weights = labels[f"sample_weight_{source}"].astype(float).to_numpy()
        oof_delta = np.full(len(base_train), np.nan)
        feature_columns = list(X_train.columns)
        for fold_id, (tr_idx, va_idx) in enumerate(folds):
            tr_mask = np.isfinite(y_delta[tr_idx]) & (weights[tr_idx] > 0)
            if model_kind == "table":
                model = fit_table_delta(X_train.iloc[tr_idx].reset_index(drop=True), y_delta[tr_idx], weights[tr_idx])
                pred_delta = predict_table_delta(model, X_train.iloc[va_idx])
                save_json(models_dir / f"{source}_fold{fold_id}_table_delta.json", model)
            else:
                model = make_delta_model("histgbm", smoke=smoke, seed=seed + fold_id)
                model.fit(X_train.iloc[tr_idx].iloc[tr_mask], y_delta[tr_idx][tr_mask], sample_weight=weights[tr_idx][tr_mask])
                pred_delta = model.predict(X_train.iloc[va_idx])
                with (models_dir / f"{source}_fold{fold_id}_histgbm_delta.pkl").open("wb") as f:
                    pickle.dump(
                        {
                            "model_kind": model_kind,
                            "source": source,
                            "fold_id": int(fold_id),
                            "feature_columns": feature_columns,
                            "model": model,
                        },
                        f,
                    )
            oof_delta[va_idx] = pred_delta
        full_mask = np.isfinite(y_delta) & (weights > 0)
        if model_kind == "table":
            full_model = fit_table_delta(X_train, y_delta, weights)
            valid_delta = predict_table_delta(full_model, X_valid)
            save_json(models_dir / f"{source}_full_table_delta.json", full_model)
        else:
            full_model = make_delta_model("histgbm", smoke=smoke, seed=seed + 999)
            full_model.fit(X_train.loc[full_mask], y_delta[full_mask], sample_weight=weights[full_mask])
            valid_delta = full_model.predict(X_valid)
            with (models_dir / f"{source}_full_histgbm_delta.pkl").open("wb") as f:
                pickle.dump(
                    {
                        "model_kind": model_kind,
                        "source": source,
                        "feature_columns": feature_columns,
                        "model": full_model,
                    },
                    f,
                )
        active_train = raw_train[source]["active_turbines"].astype(float).to_numpy()
        active_valid = raw_valid[source]["active_turbines"].astype(float).to_numpy()
        v_train = X_train["v_source_ms"].astype(float).to_numpy()
        v_valid = X_valid["v_source_ms"].astype(float).to_numpy()
        oof_delta, oof_pred = apply_delta(v_train, oof_delta, active_train)
        valid_delta, valid_pred = apply_delta(v_valid, valid_delta, active_valid)
        train_outputs[f"v_source_{source}_ms"] = v_train
        train_outputs[f"delta_v_label_{source}_ms"] = y_delta
        train_outputs[f"delta_v_hat_{source}_ms"] = oof_delta
        train_outputs[f"v_adj_{source}_ms"] = np.clip(v_train + oof_delta, 0.0, 25.0)
        train_outputs[f"pred_precurve_{source}_mw"] = oof_pred
        valid_outputs[f"v_source_{source}_ms"] = v_valid
        valid_outputs[f"delta_v_hat_{source}_ms"] = valid_delta
        valid_outputs[f"v_adj_{source}_ms"] = np.clip(v_valid + valid_delta, 0.0, 25.0)
        valid_outputs[f"pred_precurve_{source}_mw"] = valid_pred
        valid_weight_mask = weights > 0
        diagnostics.append(
            {
                "source": source,
                "delta_v_label_mae": float(np.nanmean(np.abs(y_delta[valid_weight_mask] - oof_delta[valid_weight_mask]))),
                "mean_delta_v_hat": float(np.nanmean(oof_delta)),
                "p95_abs_delta_v_hat": float(np.nanpercentile(np.abs(oof_delta), 95)),
                "share_clipped": float(np.mean(np.abs(oof_delta) >= 1.5)),
                "precurve_oof_nmae": float(nmae_pct(base_train[TARGET_COL].astype(float), oof_pred)),
            }
        )
    pre_cols = [f"pred_precurve_{s}_mw" for s in sources]
    train_outputs["prediction_mw"] = np.clip(train_outputs[pre_cols].mean(axis=1), 0.0, FARM_CAPACITY_MW)
    valid_outputs["prediction_mw"] = np.clip(valid_outputs[pre_cols].mean(axis=1), 0.0, FARM_CAPACITY_MW)
    write_standard_artifacts(exp_id, out_dir, base_train, base_valid, train_outputs, valid_outputs, diagnostics, feature_columns=[])
    return {
        "exp_id": exp_id,
        "train_outputs": train_outputs,
        "valid_outputs": valid_outputs,
        "diagnostics": diagnostics,
    }


def build_precurve_stacker_features(precurve_df: pd.DataFrame, sources: list[str]) -> pd.DataFrame:
    cols = [f"pred_precurve_{s}_mw" for s in sources]
    out = precurve_df[cols].copy()
    vals = out[cols].astype(float)
    out["precurve_mean"] = vals.mean(axis=1)
    out["precurve_std"] = vals.std(axis=1).fillna(0.0)
    out["precurve_min"] = vals.min(axis=1)
    out["precurve_max"] = vals.max(axis=1)
    out["precurve_range"] = out["precurve_max"] - out["precurve_min"]
    return out.replace([np.inf, -np.inf], np.nan)


def fit_ridge_stack(X_train: pd.DataFrame, y: pd.Series, X_valid: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    med = X_train.median(numeric_only=True).fillna(0.0)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0, positive=False))
    model.fit(X_train.fillna(med), y.astype(float))
    artifact = {
        "model_kind": "ridge_precurve_stack",
        "feature_columns": list(X_train.columns),
        "medians": med.to_dict(),
        "model": model,
    }
    return model.predict(X_train.fillna(med)), model.predict(X_valid.fillna(med)), artifact


def run_wd40(precurve, base_train, base_valid, sources, out_dir: Path) -> dict:
    exp_id = "WD40_four_precurve_predictions_e2ridge"
    X_train = build_precurve_stacker_features(precurve["train_outputs"], sources)
    X_valid = build_precurve_stacker_features(precurve["valid_outputs"], sources)
    train_pred, valid_pred, model_artifact = fit_ridge_stack(X_train, base_train[TARGET_COL], X_valid)
    train_outputs = base_train[[TIME_COL, TARGET_COL]].copy()
    valid_outputs = base_valid[[TIME_COL]].copy()
    for c in X_train.columns:
        train_outputs[c] = X_train[c].values
        valid_outputs[c] = X_valid[c].values
    train_outputs["prediction_mw"] = np.clip(train_pred, 0.0, FARM_CAPACITY_MW)
    valid_outputs["prediction_mw"] = np.clip(valid_pred, 0.0, FARM_CAPACITY_MW)
    write_standard_artifacts(exp_id, out_dir, base_train, base_valid, train_outputs, valid_outputs, [], list(X_train.columns))
    models_dir = out_dir / exp_id / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    with (models_dir / "wd40_ridge_stack.pkl").open("wb") as f:
        pickle.dump(model_artifact, f)
    return {"exp_id": exp_id, "train_outputs": train_outputs, "valid_outputs": valid_outputs}


def run_wd51a(precurve, champion, base_train, base_valid, pred_cols, sources, sister_stack_dir: Path, out_dir: Path, smoke: bool) -> dict:
    exp_id = "WD51a_add_pred_precurve_to_E2W_residual"
    train_pre = precurve["train_outputs"]
    valid_pre = precurve["valid_outputs"]
    champ_train = champion["train"]["prediction_mw"].astype(float).to_numpy()
    champ_valid = champion["valid"]["prediction_mw"].astype(float).to_numpy()
    X_raw_train = make_raw_weather_feature_frame(
        base_train, pred_cols, sources, sister_stack_dir, is_train=True, base_pred=champ_train,
        feature_options={"direction_schema_fix": True, "direction_sector": True},
    )
    X_raw_valid = make_raw_weather_feature_frame(
        base_valid, pred_cols, sources, sister_stack_dir, is_train=False, base_pred=champ_valid,
        feature_options={"direction_schema_fix": True, "direction_sector": True},
    )
    for source in sources:
        for suffix in ["pred_precurve", "delta_v_hat", "v_adj"]:
            c = f"{suffix}_{source}_mw" if suffix == "pred_precurve" else f"{suffix}_{source}_ms"
            if c in train_pre.columns:
                X_raw_train[c] = train_pre[c].values
                X_raw_valid[c] = valid_pre[c].values
        X_raw_train[f"precurve_minus_exp25_{source}"] = train_pre[f"pred_precurve_{source}_mw"].values - base_train[f"pred_{source}"].astype(float).values
        X_raw_valid[f"precurve_minus_exp25_{source}"] = valid_pre[f"pred_precurve_{source}_mw"].values - base_valid[f"pred_{source}"].astype(float).values
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.035,
        max_iter=50 if smoke else 180,
        max_leaf_nodes=7 if smoke else 15,
        min_samples_leaf=120 if smoke else 60,
        l2_regularization=0.05,
        random_state=42,
        early_stopping=False,
    )
    residual = base_train[TARGET_COL].astype(float).to_numpy() - champ_train
    model.fit(X_raw_train, residual)
    train_pred = np.clip(champ_train + model.predict(X_raw_train), 0.0, FARM_CAPACITY_MW)
    valid_pred = np.clip(champ_valid + model.predict(X_raw_valid), 0.0, FARM_CAPACITY_MW)
    train_outputs = base_train[[TIME_COL, TARGET_COL]].copy()
    valid_outputs = base_valid[[TIME_COL]].copy()
    train_outputs["pred_champion_mw"] = champ_train
    valid_outputs["pred_champion_mw"] = champ_valid
    train_outputs["prediction_mw"] = train_pred
    valid_outputs["prediction_mw"] = valid_pred
    write_standard_artifacts(exp_id, out_dir, base_train, base_valid, train_outputs, valid_outputs, [], list(X_raw_train.columns))
    return {"exp_id": exp_id, "train_outputs": train_outputs, "valid_outputs": valid_outputs}


def smooth_gate(x: np.ndarray, low: float, high: float, soft: float = 2.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    left = np.clip((x - (low - soft)) / soft, 0.0, 1.0)
    right = np.clip(((high + soft) - x) / soft, 0.0, 1.0)
    return np.minimum(left, right)


def run_blends(candidate, champion, raw_train, raw_valid, base_train, base_valid, out_dir: Path, ask_lb: bool, summary_rows: list[dict]) -> None:
    champ_train = champion["train"]["prediction_mw"].astype(float).to_numpy()
    champ_valid = champion["valid"]["prediction_mw"].astype(float).to_numpy()
    cand_train = candidate["train_outputs"]["prediction_mw"].astype(float).to_numpy()
    cand_valid = candidate["valid_outputs"]["prediction_mw"].astype(float).to_numpy()
    rews_train = np.nanmean([raw_train[s]["v_source_ms"].astype(float).to_numpy() for s in raw_train], axis=0)
    rews_valid = np.nanmean([raw_valid[s]["v_source_ms"].astype(float).to_numpy() for s in raw_valid], axis=0)
    gate_train = smooth_gate(rews_train, 5.0, 12.0)
    gate_valid = smooth_gate(rews_valid, 5.0, 12.0)
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
        exp_id = f"WD54_blend_with_champion_a{int(alpha * 100):03d}"
        train_pred = np.clip(champ_train + alpha * gate_train * (cand_train - champ_train), 0.0, FARM_CAPACITY_MW)
        valid_pred = np.clip(champ_valid + alpha * gate_valid * (cand_valid - champ_valid), 0.0, FARM_CAPACITY_MW)
        train_outputs = base_train[[TIME_COL, TARGET_COL]].copy()
        valid_outputs = base_valid[[TIME_COL]].copy()
        train_outputs["pred_champion_mw"] = champ_train
        train_outputs["pred_candidate_mw"] = cand_train
        train_outputs["blend_gate"] = gate_train
        train_outputs["prediction_mw"] = train_pred
        valid_outputs["pred_champion_mw"] = champ_valid
        valid_outputs["pred_candidate_mw"] = cand_valid
        valid_outputs["blend_gate"] = gate_valid
        valid_outputs["prediction_mw"] = valid_pred
        row = write_standard_artifacts(exp_id, out_dir, base_train, base_valid, train_outputs, valid_outputs, [], ["pred_candidate_mw", "blend_gate"])
        if ask_lb:
            row["leaderboard_score_pct"] = input(f"Public score for {exp_id} (empty to skip): ").strip()
        summary_rows.append(row)


def slice_metrics(base_train: pd.DataFrame, pred: np.ndarray, champion: np.ndarray | None = None, extra: pd.DataFrame | None = None) -> list[dict]:
    y = base_train[TARGET_COL].astype(float).to_numpy()
    pred = np.asarray(pred, dtype=float)
    ctx = base_train.copy()
    if extra is not None:
        for c in extra.columns:
            if c not in ctx.columns and len(extra[c]) == len(ctx):
                ctx[c] = extra[c].values
    vals = ctx[[c for c in ctx.columns if c.startswith("pred_")]].select_dtypes(include=[np.number])
    if "source_pred_range" not in ctx and not vals.empty:
        ctx["source_pred_range"] = vals.max(axis=1) - vals.min(axis=1)
    masks = {"full": np.ones(len(ctx), dtype=bool)}
    if "precurve_mean" in ctx:
        rews = ctx["precurve_mean"]
    elif "v_source_competition_openmeteo_ms" in ctx:
        rews = ctx["v_source_competition_openmeteo_ms"]
    else:
        rews = pd.Series(np.nan, index=ctx.index)
    for lo, hi, name in [(5, 7, "rews_5_7"), (7, 10, "rews_7_10"), (10, 12, "rews_10_12"), (12, 100, "rews_12_plus")]:
        masks[name] = ((rews >= lo) & (rews < hi)).fillna(False).to_numpy()
    if "source_pred_range" in ctx:
        r = ctx["source_pred_range"]
        for lo, hi, name in [(0, 5, "source_disagreement_0_5"), (5, 12, "source_disagreement_5_12"), (12, 18, "source_disagreement_12_18"), (18, 35, "source_disagreement_18_35"), (35, 1000, "source_disagreement_35_plus")]:
            masks[name] = ((r >= lo) & (r < hi)).fillna(False).to_numpy()
    dt = pd.to_datetime(ctx[TIME_COL])
    masks["q1_like"] = dt.dt.month.isin([1, 2, 3]).to_numpy()
    masks["apr_may"] = dt.dt.month.isin([4, 5]).to_numpy()
    masks["apr_may_night_evening"] = (dt.dt.month.isin([4, 5]) & dt.dt.hour.isin([0, 1, 2, 3, 4, 5, 21, 22, 23])).to_numpy()
    rows = []
    total_abs = np.abs(y - pred).sum()
    for name, mask in masks.items():
        if not mask.any():
            continue
        row = {
            "slice": name,
            "rows": int(mask.sum()),
            "row_share": float(mask.mean()),
            "MAE_MW": float(mean_absolute_error(y[mask], pred[mask])),
            "nMAE_pct": float(nmae_pct(y[mask], pred[mask])),
            "bias_MW": float(np.mean(y[mask] - pred[mask])),
            "underprediction_rate": float(np.mean(y[mask] > pred[mask])),
            "MAE_contribution_share": float(np.abs(y[mask] - pred[mask]).sum() / max(total_abs, 1e-9)),
        }
        if champion is not None:
            row["champion_MAE_MW"] = float(mean_absolute_error(y[mask], champion[mask]))
            row["candidate_minus_champion_MAE_MW"] = row["MAE_MW"] - row["champion_MAE_MW"]
        rows.append(row)
    return rows


def write_standard_artifacts(
    exp_id: str,
    out_root: Path,
    base_train: pd.DataFrame,
    base_valid: pd.DataFrame,
    train_outputs: pd.DataFrame,
    valid_outputs: pd.DataFrame,
    diagnostics: list[dict],
    feature_columns: list[str],
) -> dict:
    out_dir = out_root / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_train = train_outputs["prediction_mw"].astype(float).to_numpy()
    pred_valid = valid_outputs["prediction_mw"].astype(float).to_numpy()
    train_outputs["residual_mw"] = base_train[TARGET_COL].astype(float).to_numpy() - pred_train
    train_outputs.to_csv(out_dir / "train_predictions.csv", index=False)
    valid_outputs.to_csv(out_dir / "valid_predictions_full.csv", index=False)
    sub_path = write_submission(pred_valid, out_dir)
    sm = slice_metrics(base_train, pred_train, champion=train_outputs["pred_champion_mw"].to_numpy() if "pred_champion_mw" in train_outputs else None, extra=train_outputs)
    pd.DataFrame(sm).to_csv(out_dir / "slice_metrics.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out_dir / "wind_delta_diagnostics.csv", index=False)
    save_json(out_dir / "feature_columns.json", feature_columns)
    row = {
        "experiment_id": exp_id,
        "full_oof_nmae": float(nmae_pct(base_train[TARGET_COL].astype(float), pred_train)),
        "full_oof_mae": float(mean_absolute_error(base_train[TARGET_COL].astype(float), pred_train)),
        "prediction_mean_mw": float(np.mean(pred_valid)),
        "prediction_min_mw": float(np.min(pred_valid)),
        "prediction_max_mw": float(np.max(pred_valid)),
        "submission_path": str(sub_path),
        "candidate_status": "research_only",
    }
    save_json(out_dir / "experiment_spec.json", {"experiment_id": exp_id})
    save_json(out_dir / "metrics.json", row)
    pd.DataFrame([row]).to_csv(out_dir / "metrics.csv", index=False)
    (out_dir / "README.md").write_text(f"# {exp_id}\n\nSubmission: `{sub_path}`\n", encoding="utf-8")
    return row


def ensure_champion(
    out_root: Path,
    base_train: pd.DataFrame,
    base_valid: pd.DataFrame,
    pred_cols: list[str],
    sources: list[str],
    sister_stack_dir: Path,
    champion_experiment: str,
    auto_iterations: bool,
) -> dict:
    exp_id = "WD00_fixed_best_reference"
    out_dir = out_root / exp_id
    train_path = out_dir / "train_predictions.csv"
    valid_path = out_dir / "valid_predictions_full.csv"
    if not train_path.exists() or not valid_path.exists():
        specs = {s["name"]: s for s in experiment_specs()}
        if champion_experiment not in specs:
            raise KeyError(f"Unknown champion_experiment={champion_experiment}")
        diag = run_experiment(
            specs[champion_experiment],
            base_train,
            base_valid,
            pred_cols,
            sources,
            sister_stack_dir,
            out_root,
            auto_iterations=auto_iterations,
        )
        (out_root / champion_experiment).rename(out_dir)
        diag["experiment_id"] = exp_id
        diag["submission_path"] = str(out_dir / "submission.csv")
        save_json(out_dir / "diagnostics.json", diag)
        save_json(out_dir / "wind_delta_reference_diagnostics.json", diag)
    diag_path = out_dir / "diagnostics.json"
    if diag_path.exists():
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
    else:
        train_df = pd.read_csv(train_path)
        valid_df = pd.read_csv(valid_path)
        train_pred = train_df["prediction_mw"].astype(float).to_numpy()
        valid_pred = valid_df["prediction_mw"].astype(float).to_numpy()
        diag = {
            "experiment_id": exp_id,
            "train_nmae_pct": float(nmae_pct(base_train[TARGET_COL].astype(float), train_pred)),
            "train_mae_mw": float(mean_absolute_error(base_train[TARGET_COL].astype(float), train_pred)),
            "prediction_mean_mw": float(np.mean(valid_pred)),
            "prediction_min_mw": float(np.min(valid_pred)),
            "prediction_max_mw": float(np.max(valid_pred)),
            "submission_path": str(out_dir / "submission.csv"),
        }
    diag["experiment_id"] = exp_id
    diag["submission_path"] = str(out_dir / "submission.csv")
    save_json(diag_path, diag)
    row = {
        "experiment_id": exp_id,
        "full_oof_nmae": diag.get("train_nmae_pct"),
        "full_oof_mae": diag.get("train_mae_mw"),
        "prediction_mean_mw": diag.get("prediction_mean_mw"),
        "prediction_min_mw": diag.get("prediction_min_mw"),
        "prediction_max_mw": diag.get("prediction_max_mw"),
        "submission_path": str(out_dir / "submission.csv"),
        "candidate_status": "reference",
    }
    save_json(out_dir / "metrics.json", row)
    pd.DataFrame([row]).to_csv(out_dir / "metrics.csv", index=False)
    (out_dir / "README.md").write_text(
        f"# {exp_id}\n\nFixed reference submission: `{out_dir / 'submission.csv'}`\n",
        encoding="utf-8",
    )
    return {
        "train": pd.read_csv(train_path),
        "valid": pd.read_csv(valid_path),
    }


def run_inverse_diagnostics(labels: pd.DataFrame, sources: list[str], out_root: Path) -> dict:
    exp_id = "WD10_inverse_label_diagnostics"
    out_dir = out_root / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = labels["inverse_label_quality"].value_counts(dropna=False).rename_axis("quality").reset_index(name="rows")
    summary["row_share"] = summary["rows"] / len(labels)
    summary.to_csv(out_dir / "inverse_label_summary.csv", index=False)
    rows = []
    for source in sources:
        d = labels[f"delta_v_label_{source}_ms"]
        w = labels[f"sample_weight_{source}"]
        rows.append(
            {
                "source": source,
                "weighted_rows": float(w.sum()),
                "mean": float(d[w > 0].mean()),
                "median": float(d[w > 0].median()),
                "std": float(d[w > 0].std()),
                "p01": float(d[w > 0].quantile(0.01)),
                "p99": float(d[w > 0].quantile(0.99)),
                "zero_weight_share": float((w <= 0).mean()),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "delta_v_by_source.csv", index=False)
    save_json(out_dir / "metrics.json", {"experiment_id": exp_id, "status": "diagnostics_only"})
    return {"experiment_id": exp_id, "candidate_status": "diagnostics_only", "submission_path": ""}


def append_summary(summary_path: Path, row: dict) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(summary_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sister_stack_dir", default="sister_stacking_best_7517_solution_20260516_02/data/sister_stack")
    parser.add_argument("--out_dir", default="data/sister_stack/runs/wind_delta")
    parser.add_argument("--sources", default="competition,gfs,icon,gem")
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=[
            "WD00_fixed_best_reference",
            "WD10_inverse_label_diagnostics",
            "WD20_table_delta_per_source",
            "WD30_histgbm_delta_per_source",
            "WD40_four_precurve_predictions_e2ridge",
            "WD51a_add_pred_precurve_to_E2W_residual",
            "WD54_blend_with_champion",
        ],
    )
    parser.add_argument("--champion_experiment", default="D03HW_taper_residual_rews10_15_off")
    parser.add_argument("--ask_lb", action="store_true")
    parser.add_argument("--no_auto_iterations", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sister_stack_dir = resolve_sister_stack_dir(args.sister_stack_dir)
    out_root = Path(args.out_dir)
    sources = resolve_sources(args.sources)
    experiments_text = " ".join(args.experiments) if isinstance(args.experiments, list) else str(args.experiments)
    selected = [x.strip() for x in experiments_text.replace(",", " ").split() if x.strip()]
    summary_path = out_root / "summary.csv"

    base_train, base_valid, pred_cols = read_source_predictions(sister_stack_dir, sources)
    base_train, base_valid = add_source_disagreement(base_train, base_valid, pred_cols)
    raw_train = load_all_raw(sister_stack_dir, sources, "train")
    raw_valid = load_all_raw(sister_stack_dir, sources, "valid")
    labels = build_label_frame(base_train, raw_train, sources)
    champion = ensure_champion(
        out_root,
        base_train,
        base_valid,
        pred_cols,
        sources,
        sister_stack_dir,
        args.champion_experiment,
        auto_iterations=not args.no_auto_iterations,
    )

    cache: dict[str, dict] = {}
    if "WD00_fixed_best_reference" in selected:
        row = json.loads((out_root / "WD00_fixed_best_reference" / "diagnostics.json").read_text(encoding="utf-8"))
        summary_row = {
            "experiment_id": "WD00_fixed_best_reference",
            "full_oof_nmae": row["train_nmae_pct"],
            "full_oof_mae": row["train_mae_mw"],
            "prediction_mean_mw": row["prediction_mean_mw"],
            "prediction_min_mw": row["prediction_min_mw"],
            "prediction_max_mw": row["prediction_max_mw"],
            "submission_path": row["submission_path"],
            "candidate_status": "reference",
        }
        if args.ask_lb:
            summary_row["leaderboard_score_pct"] = input("Public score for WD00_fixed_best_reference (empty to skip): ").strip()
        append_summary(summary_path, summary_row)

    if "WD10_inverse_label_diagnostics" in selected:
        append_summary(summary_path, run_inverse_diagnostics(labels, sources, out_root))

    if "WD20_table_delta_per_source" in selected:
        res = run_per_source_delta("WD20_table_delta_per_source", "table", base_train, base_valid, raw_train, raw_valid, labels, sources, pred_cols, out_root, args.smoke, args.seed)
        row = json.loads((out_root / res["exp_id"] / "metrics.json").read_text(encoding="utf-8"))
        if args.ask_lb:
            row["leaderboard_score_pct"] = input(f"Public score for {res['exp_id']} (empty to skip): ").strip()
        append_summary(summary_path, row)
        cache["WD20"] = res

    if any(x in selected for x in ["WD30_histgbm_delta_per_source", "WD40_four_precurve_predictions_e2ridge", "WD51a_add_pred_precurve_to_E2W_residual", "WD54_blend_with_champion"]):
        res = run_per_source_delta("WD30_histgbm_delta_per_source", "histgbm", base_train, base_valid, raw_train, raw_valid, labels, sources, pred_cols, out_root, args.smoke, args.seed)
        cache["WD30"] = res
        if "WD30_histgbm_delta_per_source" in selected:
            row = json.loads((out_root / res["exp_id"] / "metrics.json").read_text(encoding="utf-8"))
            if args.ask_lb:
                row["leaderboard_score_pct"] = input(f"Public score for {res['exp_id']} (empty to skip): ").strip()
            append_summary(summary_path, row)

    if any(x in selected for x in ["WD40_four_precurve_predictions_e2ridge", "WD54_blend_with_champion"]):
        res40 = run_wd40(cache["WD30"], base_train, base_valid, sources, out_root)
        cache["WD40"] = res40
        if "WD40_four_precurve_predictions_e2ridge" in selected:
            row = json.loads((out_root / res40["exp_id"] / "metrics.json").read_text(encoding="utf-8"))
            if args.ask_lb:
                row["leaderboard_score_pct"] = input(f"Public score for {res40['exp_id']} (empty to skip): ").strip()
            append_summary(summary_path, row)

    if "WD51a_add_pred_precurve_to_E2W_residual" in selected:
        res51 = run_wd51a(cache["WD30"], champion, base_train, base_valid, pred_cols, sources, sister_stack_dir, out_root, args.smoke)
        row = json.loads((out_root / res51["exp_id"] / "metrics.json").read_text(encoding="utf-8"))
        if args.ask_lb:
            row["leaderboard_score_pct"] = input(f"Public score for {res51['exp_id']} (empty to skip): ").strip()
        append_summary(summary_path, row)

    if "WD54_blend_with_champion" in selected:
        blend_rows = []
        run_blends(cache["WD40"], champion, raw_train, raw_valid, base_train, base_valid, out_root, args.ask_lb, blend_rows)
        for row in blend_rows:
            append_summary(summary_path, row)

    print(f"Done. Summary: {summary_path}")


if __name__ == "__main__":
    main()
