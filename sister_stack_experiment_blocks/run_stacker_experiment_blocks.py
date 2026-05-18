from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_sister_stacking import load_config, setup_vendor_path, train_all_sources
from build_sister_inputs import build_sister_inputs
from stacker_model import (
    TIME_COL,
    TARGET_COL,
    SUBMISSION_COL,
    REPAIR_COL,
    FARM_CAPACITY_MW,
    build_stacker_tables,
)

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

PRED_PREFIX = "pred_"


@dataclass
class ExperimentSpec:
    name: str
    block: str
    description: str
    sources: list[str]
    model_type: str = "ridge"
    positive: bool = True
    alpha: float = 1.0
    use_disagreement_features: bool = False
    use_source_phase_features: bool = False
    peak_source: str | None = "competition_openmeteo"
    peak_lambda: float = 1.0
    regime: bool = False
    regime_shrink: float = 0.75
    mae_weights: bool = False
    use_intercept: bool = True


def normalize_sources(sources: Iterable[str]) -> list[str]:
    out = []
    for s in sources:
        key = SOURCE_ALIASES.get(str(s).strip(), str(s).strip())
        if key not in out:
            out.append(key)
    return out


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def make_experiments(selected_blocks: set[str] | None = None) -> list[ExperimentSpec]:
    exps: list[ExperimentSpec] = []

    # Block A: source ablations.
    exps.extend([
        ExperimentSpec("A0_comp_only", "A_source_ablation", "Only competition Open-Meteo source. Checks single-source stacker floor.", ["competition"]),
        ExperimentSpec("A1_comp_gfs", "A_source_ablation", "Competition + GFS. Tests the main external donor.", ["competition", "gfs"]),
        ExperimentSpec("A2_comp_gem", "A_source_ablation", "Competition + GEM. Tests GEM without GFS.", ["competition", "gem"]),
        ExperimentSpec("A3_comp_gfs_gem", "A_source_ablation", "Competition + GFS + GEM. Tests no-ICON stacker.", ["competition", "gfs", "gem"]),
        ExperimentSpec("A4_all4_baseline", "A_source_ablation", "All four sources, reproduces baseline positive Ridge family.", ["competition", "gfs", "icon", "gem"]),
    ])

    # Block B: richer stacker features.
    exps.extend([
        ExperimentSpec("B1_all4_disagreement_ridge", "B_stacker_features", "All sources + disagreement features, Ridge with free signs.", ["competition", "gfs", "icon", "gem"], model_type="ridge", positive=False, use_disagreement_features=True),
        ExperimentSpec("B2_noicon_disagreement_ridge", "B_stacker_features", "No ICON + disagreement features, Ridge with free signs.", ["competition", "gfs", "gem"], model_type="ridge", positive=False, use_disagreement_features=True),
        ExperimentSpec("B3_all4_disagreement_huber", "B_stacker_features", "All sources + disagreement features, robust Huber stacker.", ["competition", "gfs", "icon", "gem"], model_type="huber", positive=False, use_disagreement_features=True),
        ExperimentSpec("B4_noicon_disagreement_huber", "B_stacker_features", "No ICON + disagreement features, robust Huber stacker.", ["competition", "gfs", "gem"], model_type="huber", positive=False, use_disagreement_features=True),
        ExperimentSpec("B5_all4_mae_weights", "B_stacker_features", "MAE-optimized nonnegative weights on all four base predictions.", ["competition", "gfs", "icon", "gem"], mae_weights=True, peak_source="competition_openmeteo"),
        ExperimentSpec("B6_noicon_mae_weights", "B_stacker_features", "MAE-optimized nonnegative weights without ICON.", ["competition", "gfs", "gem"], mae_weights=True, peak_source="competition_openmeteo"),
    ])

    # Block C: peak lambda grid, using no-ICON because ICON weight was almost zero.
    for lam in [0.50, 0.75, 1.00, 1.25, 1.50]:
        suffix = str(lam).replace(".", "")
        exps.append(ExperimentSpec(
            name=f"C_peak_lambda_{suffix}_noicon",
            block="C_peak_lambda_grid",
            description=f"Competition+GFS+GEM positive Ridge with peak_lambda={lam}.",
            sources=["competition", "gfs", "gem"],
            peak_lambda=lam,
        ))

    # Block D: regime-specific stackers with shrinkage to global model.
    for shrink in [0.50, 0.75, 1.00]:
        suffix = str(shrink).replace(".", "")
        exps.append(ExperimentSpec(
            name=f"D_regime_noicon_shrink_{suffix}",
            block="D_regime_stacker",
            description=f"No-ICON regime-specific Ridge stacker with shrinkage={shrink}.",
            sources=["competition", "gfs", "gem"],
            regime=True,
            regime_shrink=shrink,
            positive=True,
        ))
    exps.append(ExperimentSpec(
        name="D_regime_all4_shrink_075",
        block="D_regime_stacker",
        description="All-four regime-specific Ridge stacker with shrinkage=0.75.",
        sources=["competition", "gfs", "icon", "gem"],
        regime=True,
        regime_shrink=0.75,
        positive=True,
    ))

    # Block E: phase features over source-level predictions.
    exps.extend([
        ExperimentSpec("E1_noicon_source_phase_ridge", "E_source_prediction_phase", "No ICON + lead/lag/rolling features over source predictions, Ridge free signs.", ["competition", "gfs", "gem"], model_type="ridge", positive=False, use_disagreement_features=True, use_source_phase_features=True),
        ExperimentSpec("E2_all4_source_phase_ridge", "E_source_prediction_phase", "All sources + lead/lag/rolling features over source predictions, Ridge free signs.", ["competition", "gfs", "icon", "gem"], model_type="ridge", positive=False, use_disagreement_features=True, use_source_phase_features=True),
        ExperimentSpec("E3_noicon_source_phase_huber", "E_source_prediction_phase", "No ICON + source prediction phase features, Huber stacker.", ["competition", "gfs", "gem"], model_type="huber", positive=False, use_disagreement_features=True, use_source_phase_features=True),
        ExperimentSpec("E4_all4_source_phase_huber", "E_source_prediction_phase", "All sources + source prediction phase features, Huber stacker.", ["competition", "gfs", "icon", "gem"], model_type="huber", positive=False, use_disagreement_features=True, use_source_phase_features=True),
    ])

    if selected_blocks:
        exps = [e for e in exps if e.block in selected_blocks or e.name in selected_blocks]
    return exps


def select_source_meta(source_pred_meta: list[dict[str, Any]], sources: list[str]) -> list[dict[str, Any]]:
    wanted = set(normalize_sources(sources))
    selected = [m for m in source_pred_meta if m.get("source") in wanted]
    missing = sorted(wanted - {m.get("source") for m in selected})
    if missing:
        raise ValueError(f"Missing source predictions for {missing}. Available={[m.get('source') for m in source_pred_meta]}")
    return selected


def get_competition_paths(prepared_manifest: dict[str, Any]) -> tuple[str | None, str | None]:
    comp = next((s for s in prepared_manifest.get("sources", []) if s.get("source") == "competition_openmeteo"), None)
    if comp is None:
        return None, None
    return comp.get("train_path"), comp.get("valid_path")


def build_tables_for_spec(spec: ExperimentSpec, source_pred_meta: list[dict[str, Any]], prepared_manifest: dict[str, Any], exp_dir: Path) -> tuple[Path, Path, list[str]]:
    selected = select_source_meta(source_pred_meta, spec.sources)
    comp_train, comp_valid = get_competition_paths(prepared_manifest)
    table_dir = exp_dir / "tables"
    return build_stacker_tables(selected, table_dir, comp_train, comp_valid)


def add_disagreement_features(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["pred_mean"] = out[pred_cols].mean(axis=1)
    out["pred_std"] = out[pred_cols].std(axis=1).fillna(0.0)
    out["pred_min"] = out[pred_cols].min(axis=1)
    out["pred_max"] = out[pred_cols].max(axis=1)
    out["pred_range"] = out["pred_max"] - out["pred_min"]
    comp = "pred_competition_openmeteo"
    if comp in out.columns:
        for col in pred_cols:
            if col == comp:
                continue
            out[f"{col}_minus_competition"] = out[col] - out[comp]
        out["pred_max_minus_competition"] = out["pred_max"] - out[comp]
        out["competition_minus_pred_min"] = out[comp] - out["pred_min"]
    return out


def _safe_shift(sorted_df: pd.DataFrame, col: str, steps: int) -> pd.Series:
    shifted = sorted_df[col].shift(-steps)
    shifted_time = sorted_df[TIME_COL].shift(-steps)
    dt_hours = (shifted_time - sorted_df[TIME_COL]).dt.total_seconds() / 3600.0
    ok = np.isclose(dt_hours, float(steps), equal_nan=False)
    shifted = shifted.where(ok, np.nan)
    return shifted


def _safe_lag(sorted_df: pd.DataFrame, col: str, steps: int) -> pd.Series:
    shifted = sorted_df[col].shift(steps)
    shifted_time = sorted_df[TIME_COL].shift(steps)
    dt_hours = (sorted_df[TIME_COL] - shifted_time).dt.total_seconds() / 3600.0
    ok = np.isclose(dt_hours, float(steps), equal_nan=False)
    shifted = shifted.where(ok, np.nan)
    return shifted


def add_source_prediction_phase_features(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    # Preserve row order for valid; build temporal features on sorted copy and then restore.
    src = df.copy()
    src["__row_order"] = np.arange(len(src))
    s = src.sort_values(TIME_COL).reset_index(drop=True)
    new_cols: dict[str, pd.Series] = {}
    for col in pred_cols + ["pred_mean", "pred_max", "pred_min"]:
        if col not in s.columns:
            continue
        for k in [1, 2, 3, 4, 6]:
            new_cols[f"{col}_lag{k}h"] = _safe_lag(s, col, k)
            new_cols[f"{col}_lead{k}h"] = _safe_shift(s, col, k)
        new_cols[f"{col}_delta_lag1h"] = s[col] - new_cols[f"{col}_lag1h"]
        new_cols[f"{col}_delta_lead1h"] = new_cols[f"{col}_lead1h"] - s[col]
        for w in [3, 5, 7]:
            new_cols[f"{col}_past_max_{w}h"] = s[col].rolling(w, min_periods=1).max()
            new_cols[f"{col}_past_min_{w}h"] = s[col].rolling(w, min_periods=1).min()
            new_cols[f"{col}_past_mean_{w}h"] = s[col].rolling(w, min_periods=1).mean()
            new_cols[f"{col}_centered_max_{w}h"] = s[col].rolling(w, min_periods=1, center=True).max()
            new_cols[f"{col}_centered_min_{w}h"] = s[col].rolling(w, min_periods=1, center=True).min()
            new_cols[f"{col}_centered_mean_{w}h"] = s[col].rolling(w, min_periods=1, center=True).mean()
        new_cols[f"{col}_ratio_to_centered_max_5h"] = s[col] / np.maximum(new_cols[f"{col}_centered_max_5h"], 1e-6)
        new_cols[f"{col}_minus_centered_max_5h"] = s[col] - new_cols[f"{col}_centered_max_5h"]
    phase_df = pd.DataFrame(new_cols)
    s = pd.concat([s, phase_df], axis=1)
    s = s.sort_values("__row_order").drop(columns=["__row_order"]).reset_index(drop=True)
    return s


def numeric_feature_cols(df: pd.DataFrame, pred_cols: list[str], spec: ExperimentSpec) -> list[str]:
    excluded = {TIME_COL, TARGET_COL}
    if spec.mae_weights:
        return pred_cols
    if not spec.use_disagreement_features and not spec.use_source_phase_features:
        return pred_cols
    cols = []
    for c in df.columns:
        if c in excluded:
            continue
        if c.startswith("peak_add_") or c.startswith("final_pred_"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def prepare_xy(train_df: pd.DataFrame, valid_df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = train_df[features].replace([np.inf, -np.inf], np.nan)
    Xv = valid_df[features].replace([np.inf, -np.inf], np.nan)
    med = X.median(numeric_only=True).fillna(0.0)
    X = X.fillna(med)
    Xv = Xv.fillna(med)
    y = train_df[TARGET_COL].astype(float)
    return X, Xv, y, med


def fit_predict_standard(train_df: pd.DataFrame, valid_df: pd.DataFrame, features: list[str], spec: ExperimentSpec) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    X, Xv, y, _ = prepare_xy(train_df, valid_df, features)
    model_info: dict[str, Any]
    if spec.model_type == "ridge":
        if spec.alpha <= 0:
            model = LinearRegression(positive=spec.positive)
        else:
            model = Ridge(alpha=spec.alpha, positive=spec.positive, solver="lbfgs" if spec.positive else "auto", max_iter=30000)
        model.fit(X.values, y.values)
        train_pred = model.predict(X.values)
        valid_pred = model.predict(Xv.values)
        model_info = {
            "model_type": "ridge" if spec.alpha > 0 else "linear_regression",
            "alpha": spec.alpha,
            "positive": spec.positive,
            "intercept": float(getattr(model, "intercept_", 0.0)),
            "coef": {f: float(w) for f, w in zip(features, getattr(model, "coef_", np.zeros(len(features))))},
        }
    elif spec.model_type == "huber":
        # Scaling helps robust linear model with heterogeneous extra features.
        model = make_pipeline(
            StandardScaler(),
            HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=1000),
        )
        model.fit(X.values, y.values)
        train_pred = model.predict(X.values)
        valid_pred = model.predict(Xv.values)
        model_info = {"model_type": "huber", "epsilon": 1.35, "alpha": 0.0001}
    elif spec.model_type == "elasticnet":
        model = make_pipeline(
            StandardScaler(),
            ElasticNet(alpha=0.001, l1_ratio=0.15, positive=spec.positive, max_iter=20000),
        )
        model.fit(X.values, y.values)
        train_pred = model.predict(X.values)
        valid_pred = model.predict(Xv.values)
        model_info = {"model_type": "elasticnet", "alpha": 0.001, "l1_ratio": 0.15, "positive": spec.positive}
    else:
        raise ValueError(f"Unknown model_type={spec.model_type}")
    return np.clip(train_pred, 0.0, FARM_CAPACITY_MW), np.clip(valid_pred, 0.0, FARM_CAPACITY_MW), model_info


def fit_predict_mae_weights(train_df: pd.DataFrame, valid_df: pd.DataFrame, pred_cols: list[str], spec: ExperimentSpec) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    X = train_df[pred_cols].astype(float).values
    Xv = valid_df[pred_cols].astype(float).values
    y = train_df[TARGET_COL].astype(float).values
    n = len(pred_cols)
    if spec.use_intercept:
        x0 = np.r_[np.full(n, 1.0 / n), 0.0]
        bounds = [(0.0, 1.5)] * n + [(-10.0, 10.0)]
        cons = [{"type": "eq", "fun": lambda z: np.sum(z[:n]) - 1.0}]

        def obj(z):
            return np.mean(np.abs(y - (X @ z[:n] + z[n])))
    else:
        x0 = np.full(n, 1.0 / n)
        bounds = [(0.0, 1.5)] * n
        cons = [{"type": "eq", "fun": lambda z: np.sum(z[:n]) - 1.0}]

        def obj(z):
            return np.mean(np.abs(y - X @ z[:n]))
    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 2000, "ftol": 1e-10})
    z = res.x
    weights = z[:n]
    intercept = float(z[n]) if spec.use_intercept else 0.0
    train_pred = X @ weights + intercept
    valid_pred = Xv @ weights + intercept
    model_info = {
        "model_type": "mae_optimized_weights",
        "success": bool(res.success),
        "message": str(res.message),
        "intercept": intercept,
        "coef": {c: float(w) for c, w in zip(pred_cols, weights)},
        "sum_weights": float(np.sum(weights)),
    }
    return np.clip(train_pred, 0.0, FARM_CAPACITY_MW), np.clip(valid_pred, 0.0, FARM_CAPACITY_MW), model_info


def fit_predict_regime(train_df: pd.DataFrame, valid_df: pd.DataFrame, features: list[str], spec: ExperimentSpec) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    global_train, global_valid, global_info = fit_predict_standard(train_df, valid_df, features, spec)
    bins = [-np.inf, 10.0, 35.0, 65.0, np.inf]
    labels = ["low", "ramp_low", "ramp_high", "rated"]
    train_regime = pd.cut(train_df["pred_mean"], bins=bins, labels=labels)
    valid_regime = pd.cut(valid_df["pred_mean"], bins=bins, labels=labels)
    regime_train_pred = global_train.copy()
    regime_valid_pred = global_valid.copy()
    regime_info: dict[str, Any] = {}
    for label in labels:
        mask = (train_regime == label).values
        if int(mask.sum()) < 200:
            regime_info[label] = {"used": False, "n_train": int(mask.sum())}
            continue
        sub_train = train_df.loc[mask].copy()
        # use same valid frame; select rows of this regime only for assignment after prediction.
        sub_spec = ExperimentSpec(
            name=spec.name + f"_{label}", block=spec.block, description=spec.description, sources=spec.sources,
            model_type="ridge", positive=spec.positive, alpha=spec.alpha,
            use_disagreement_features=spec.use_disagreement_features,
        )
        train_p_sub, valid_p_all, info = fit_predict_standard(sub_train, valid_df, features, sub_spec)
        regime_train_pred[mask] = train_p_sub
        vmask = (valid_regime == label).values
        regime_valid_pred[vmask] = valid_p_all[vmask]
        regime_info[label] = {"used": True, "n_train": int(mask.sum()), "info": info}
    shrink = float(spec.regime_shrink)
    train_pred = (1.0 - shrink) * global_train + shrink * regime_train_pred
    valid_pred = (1.0 - shrink) * global_valid + shrink * regime_valid_pred
    model_info = {
        "model_type": "regime_specific_stacker",
        "regime_shrink": shrink,
        "bins": bins,
        "labels": labels,
        "global_info": global_info,
        "regime_info": regime_info,
    }
    return np.clip(train_pred, 0.0, FARM_CAPACITY_MW), np.clip(valid_pred, 0.0, FARM_CAPACITY_MW), model_info


def add_peak_correction(valid_df: pd.DataFrame, pred: np.ndarray, spec: ExperimentSpec) -> tuple[np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {}
    if not spec.peak_source:
        return pred, info
    peak_col = f"peak_add_{spec.peak_source}"
    if peak_col not in valid_df.columns:
        return pred, {"peak_warning": f"{peak_col} not found"}
    peak_add = valid_df[peak_col].astype(float).fillna(0.0).values
    out = np.clip(pred + float(spec.peak_lambda) * peak_add, 0.0, FARM_CAPACITY_MW)
    info = {
        "added_peak_col": peak_col,
        "added_peak_lambda": float(spec.peak_lambda),
        "peak_add_mean_mw": float(np.mean(peak_add)),
        "peak_add_nonzero_count": int(np.count_nonzero(np.abs(peak_add) > 1e-9)),
    }
    return out, info


def run_one_experiment(spec: ExperimentSpec, source_pred_meta: list[dict[str, Any]], prepared_manifest: dict[str, Any], out_root: Path) -> dict[str, Any]:
    exp_dir = out_root / spec.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_json(asdict(spec), exp_dir / "experiment_spec.json")

    train_path, valid_path, pred_cols = build_tables_for_spec(spec, source_pred_meta, prepared_manifest, exp_dir)
    train_df = pd.read_csv(train_path, parse_dates=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)
    valid_df = pd.read_csv(valid_path, parse_dates=[TIME_COL]).reset_index(drop=True)
    if spec.use_disagreement_features or spec.use_source_phase_features:
        train_df = add_disagreement_features(train_df, pred_cols)
        valid_df = add_disagreement_features(valid_df, pred_cols)
    if spec.use_source_phase_features:
        train_df = add_source_prediction_phase_features(train_df, pred_cols)
        valid_df = add_source_prediction_phase_features(valid_df, pred_cols)
    # Persist final meta tables for audit.
    train_df.to_csv(exp_dir / "stacker_train_features.csv", index=False)
    valid_df.to_csv(exp_dir / "stacker_valid_features.csv", index=False)

    if spec.mae_weights:
        train_pred, valid_pred, model_info = fit_predict_mae_weights(train_df, valid_df, pred_cols, spec)
        features = pred_cols
    else:
        features = numeric_feature_cols(train_df, pred_cols, spec)
        if spec.regime:
            train_pred, valid_pred, model_info = fit_predict_regime(train_df, valid_df, features, spec)
        else:
            train_pred, valid_pred, model_info = fit_predict_standard(train_df, valid_df, features, spec)
    valid_pred_with_peak, peak_info = add_peak_correction(valid_df, valid_pred, spec)

    y = train_df[TARGET_COL].astype(float).values
    train_mae = float(mean_absolute_error(y, train_pred))
    train_score = train_mae / FARM_CAPACITY_MW * 100.0
    # Write outputs.
    pd.DataFrame({SUBMISSION_COL: valid_pred_with_peak}).to_csv(exp_dir / "submission.csv", index=False, lineterminator="\n", float_format="%.6f")
    train_out = train_df[[TIME_COL, TARGET_COL]].copy()
    train_out["stacker_pred_in_sample_mw"] = train_pred
    train_out.to_csv(exp_dir / "stacker_train_predictions_in_sample.csv", index=False)
    valid_out = valid_df[[TIME_COL]].copy()
    valid_out["prediction_mw_no_peak"] = valid_pred
    valid_out["prediction_mw"] = valid_pred_with_peak
    valid_out.to_csv(exp_dir / "stacker_valid_predictions_full.csv", index=False)
    diag = {
        "experiment": asdict(spec),
        "pred_cols": pred_cols,
        "features": features,
        "n_features": int(len(features)),
        "n_train_rows": int(len(train_df)),
        "n_valid_rows": int(len(valid_df)),
        "train_in_sample_mae_mw": train_mae,
        "train_in_sample_nmae_pct": train_score,
        "prediction_min_mw": float(np.min(valid_pred_with_peak)),
        "prediction_max_mw": float(np.max(valid_pred_with_peak)),
        "prediction_mean_mw": float(np.mean(valid_pred_with_peak)),
        "model_info": model_info,
        "peak_info": peak_info,
        "submission_path": str(exp_dir / "submission.csv"),
    }
    save_json(diag, exp_dir / "stacker_diagnostics.json")
    return diag


def resolve_manifests(cfg: dict[str, Any], force_train_base: bool, skip_base: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    setup_vendor_path(cfg)
    out_dir = Path(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared_manifest_path = out_dir / "prepared_manifest.json"
    source_pred_manifest_path = out_dir / "source_prediction_manifest.json"
    if force_train_base or not (prepared_manifest_path.exists() and source_pred_manifest_path.exists()):
        if skip_base:
            raise FileNotFoundError(f"Need {prepared_manifest_path} and {source_pred_manifest_path}; rerun without --skip-base or with existing outputs.")
        print("Base manifests not found or --force-train-base set. Building sister inputs and source predictions...")
        prepared_manifest = build_sister_inputs(cfg)
        source_pred_meta = train_all_sources(cfg, prepared_manifest)
    else:
        print(f"Using existing manifests from {out_dir}")
        prepared_manifest = load_json(prepared_manifest_path)
        source_pred_meta = load_json(source_pred_manifest_path)
    return prepared_manifest, source_pred_meta


def parse_blocks(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {x.strip() for x in value.split(",") if x.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sister-NWP stacker experiment blocks sequentially.")
    parser.add_argument("--config", default="config_full.yaml", help="Base sister stack config.")
    parser.add_argument("--out_dir", default=None, help="Directory for experiment outputs. Default: <cfg out_dir>/stacker_experiments_v4")
    parser.add_argument("--blocks", default=None, help="Comma-separated block names or experiment names. Examples: A_source_ablation,C_peak_lambda_grid")
    parser.add_argument("--experiments", default=None, help="Comma-separated exact experiment names. Overrides --blocks filtering if provided.")
    parser.add_argument("--yes", action="store_true", help="Run without per-experiment confirmation.")
    parser.add_argument("--force-train-base", action="store_true", help="Rebuild prepared inputs and base source models first.")
    parser.add_argument("--skip-base", action="store_true", help="Do not build base source models; fail if manifests are missing.")
    parser.add_argument("--ask-lb", action="store_true", help="After each experiment ask for public leaderboard score and store it.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    prepared_manifest, source_pred_meta = resolve_manifests(cfg, args.force_train_base, args.skip_base)
    default_out = Path(cfg["paths"]["out_dir"]) / "stacker_experiments_v4"
    out_root = Path(args.out_dir) if args.out_dir else default_out
    out_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(args.config).resolve(), out_root / "config_used.yaml")

    selected = parse_blocks(args.experiments) or parse_blocks(args.blocks)
    exps = make_experiments(selected)
    if args.experiments:
        wanted = parse_blocks(args.experiments) or set()
        exps = [e for e in exps if e.name in wanted]
    if not exps:
        raise RuntimeError("No experiments selected")

    summary_rows = []
    summary_path = out_root / "stacker_experiment_summary.csv"
    if summary_path.exists():
        try:
            summary_rows = pd.read_csv(summary_path).to_dict("records")
        except Exception:
            summary_rows = []

    for idx, spec in enumerate(exps, start=1):
        print("\n" + "=" * 100)
        print(f"[{idx}/{len(exps)}] {spec.name}")
        print(f"Block: {spec.block}")
        print(f"Sources: {normalize_sources(spec.sources)}")
        print(spec.description)
        if not args.yes:
            ans = input("Run this experiment? [y/N/q] ").strip().lower()
            if ans == "q":
                break
            if ans not in {"y", "yes", "д", "да"}:
                print("Skipped")
                continue
        started = time.time()
        status = "ok"
        err = None
        diag: dict[str, Any] = {}
        try:
            diag = run_one_experiment(spec, source_pred_meta, prepared_manifest, out_root)
        except Exception as e:
            status = "failed"
            err = repr(e)
            print(f"FAILED: {err}")
        elapsed = time.time() - started
        lb_score = None
        if status == "ok":
            print(f"Train stacker nMAE: {diag['train_in_sample_nmae_pct']:.6f}%")
            print(f"Prediction mean/min/max: {diag['prediction_mean_mw']:.3f} / {diag['prediction_min_mw']:.3f} / {diag['prediction_max_mw']:.3f} MW")
            print(f"Submission: {diag['submission_path']}")
            if args.ask_lb:
                val = input("Enter public leaderboard score, or empty to skip: ").strip().replace(",", ".")
                if val:
                    try:
                        lb_score = float(val)
                    except Exception:
                        lb_score = None
        row = {
            "experiment": spec.name,
            "block": spec.block,
            "status": status,
            "error": err,
            "sources": ",".join(normalize_sources(spec.sources)),
            "model_type": spec.model_type,
            "mae_weights": spec.mae_weights,
            "use_disagreement_features": spec.use_disagreement_features,
            "use_source_phase_features": spec.use_source_phase_features,
            "regime": spec.regime,
            "regime_shrink": spec.regime_shrink,
            "peak_source": spec.peak_source,
            "peak_lambda": spec.peak_lambda,
            "elapsed_sec": elapsed,
            "train_nmae_pct": diag.get("train_in_sample_nmae_pct"),
            "train_mae_mw": diag.get("train_in_sample_mae_mw"),
            "prediction_mean_mw": diag.get("prediction_mean_mw"),
            "prediction_min_mw": diag.get("prediction_min_mw"),
            "prediction_max_mw": diag.get("prediction_max_mw"),
            "n_features": diag.get("n_features"),
            "submission_path": diag.get("submission_path"),
            "leaderboard_score_pct": lb_score,
        }
        summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
        save_json(summary_rows, out_root / "stacker_experiment_summary.json")
        print(f"Summary updated: {summary_path}")

    print("\nDone.")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
