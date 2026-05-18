from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from precurve_245_experiment_specs import ELASTICNET_ALPHAS, ELASTICNET_L1, RIDGE_ALPHAS, experiment_specs
from precurve_245_feature_builder import (
    attach_champion_predictions,
    attach_precurve_columns,
    attach_precurve_stack_candidate,
    build_legacy_features,
    build_precurve_phase_features,
    build_precurve_scalar_features,
    add_windspace_candidates,
    clip_power,
    save_json,
    source_prediction_context,
)
from precurve_245_metrics import correction_diagnostics, evaluate_slices, feature_drift, timestamp_gap_diagnostics
from run_advanced_stacker_experiments import (
    FARM_CAPACITY_MW,
    SUBMISSION_COL,
    TARGET_COL,
    TIME_COL,
    add_raw_weather_context,
    auto_eval_split,
    create_submission,
    get_peak_add,
    postprocess_feature_frame,
    read_source_predictions,
    resolve_sources,
)

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

DEFAULT_SISTER_STACK_DIR = "sister_stacking_best_7517_solution_20260516_02/data/sister_stack"
DEFAULT_WIND_DELTA_DIR = "data/sister_stack/runs/wind_delta"
DEFAULT_CHAMPION_DIR = "data/sister_stack/runs/breakthrough_fixed/BT10_G0_a020"
REFERENCE_CHAMPION_SCORE = 7.510706470283139
CANDIDATE_BEST_ID = "BT10_G0_a020"
CANDIDATE_BEST_SCORE = 7.4696381354612775


def fill_feature_frames(x_train: pd.DataFrame, x_valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    x_train = x_train.replace([np.inf, -np.inf], np.nan)
    x_valid = x_valid.reindex(columns=x_train.columns).replace([np.inf, -np.inf], np.nan)
    med = x_train.median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x_train.fillna(med), x_valid.fillna(med)


def select_ridge_alpha(x: pd.DataFrame, y: np.ndarray) -> tuple[float, dict]:
    tr_idx, va_idx = auto_eval_split(len(x), train_frac=0.80, min_train=1000, min_eval=500)
    if tr_idx is None:
        return 10.0, {"status": "fallback", "alpha": 10.0}
    best = None
    rows = []
    for alpha in RIDGE_ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=42))
        model.fit(x.iloc[tr_idx], y[tr_idx])
        pred = model.predict(x.iloc[va_idx])
        mae = float(mean_absolute_error(y[va_idx], pred))
        rows.append({"alpha": alpha, "holdout_mae": mae})
        if best is None or mae < best[0]:
            best = (mae, alpha)
    return float(best[1]), {"status": "selected", "metric": "holdout_mae", "rows": rows, "alpha": float(best[1])}


def fit_ridge(x_train, x_valid, y) -> tuple[np.ndarray, np.ndarray, Any, dict]:
    x_train, x_valid = fill_feature_frames(x_train, x_valid)
    alpha, selection = select_ridge_alpha(x_train, np.asarray(y, dtype=float))
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=42))
    model.fit(x_train, y)
    return model.predict(x_train), model.predict(x_valid), model, {"model_type": "Ridge", "alpha": alpha, "selection": selection}


def select_elasticnet(x: pd.DataFrame, y: np.ndarray) -> tuple[float, float, dict]:
    tr_idx, va_idx = auto_eval_split(len(x), train_frac=0.80, min_train=1000, min_eval=500)
    if tr_idx is None:
        return 0.003, 0.05, {"status": "fallback", "alpha": 0.003, "l1_ratio": 0.05}
    best = None
    rows = []
    for alpha in ELASTICNET_ALPHAS:
        for l1 in ELASTICNET_L1:
            model = make_pipeline(
                StandardScaler(),
                ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=30000, random_state=42),
            )
            model.fit(x.iloc[tr_idx], y[tr_idx])
            pred = model.predict(x.iloc[va_idx])
            mae = float(mean_absolute_error(y[va_idx], pred))
            rows.append({"alpha": alpha, "l1_ratio": l1, "holdout_mae": mae})
            if best is None or mae < best[0]:
                best = (mae, alpha, l1)
    return float(best[1]), float(best[2]), {"status": "selected", "metric": "holdout_mae", "rows": rows, "alpha": best[1], "l1_ratio": best[2]}


def fit_elasticnet(x_train, x_valid, y) -> tuple[np.ndarray, np.ndarray, Any, dict]:
    x_train, x_valid = fill_feature_frames(x_train, x_valid)
    alpha, l1, selection = select_elasticnet(x_train, np.asarray(y, dtype=float))
    model = make_pipeline(
        StandardScaler(),
        ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=30000, random_state=42),
    )
    model.fit(x_train, y)
    pred_train = model.predict(x_train)
    pred_valid = model.predict(x_valid)
    coefs = model.named_steps["elasticnet"].coef_
    return pred_train, pred_valid, model, {
        "model_type": "ElasticNet",
        "alpha": alpha,
        "l1_ratio": l1,
        "selection": selection,
        "nonzero_feature_count": int(np.sum(np.abs(coefs) > 1e-10)),
    }


def top_coefficients(model, columns: list[str], out_path: Path, feature_groups: dict[str, list[str]]) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "named_steps"):
        last = list(model.named_steps.values())[-1]
    else:
        last = model
    coef = getattr(last, "coef_", None)
    if coef is None:
        return {}
    group_by_feature = {}
    for group, cols in feature_groups.items():
        for col in cols:
            group_by_feature[col] = group
    df = pd.DataFrame(
        {
            "feature": columns,
            "coefficient": np.asarray(coef, dtype=float),
        }
    )
    df["abs_coefficient"] = df["coefficient"].abs()
    df["feature_group"] = df["feature"].map(group_by_feature).fillna("unknown")
    df.sort_values("abs_coefficient", ascending=False).to_csv(out_path, index=False)
    group_sum = df.groupby("feature_group")["abs_coefficient"].sum().to_dict()
    group_nonzero = df[df["abs_coefficient"] > 1e-10].groupby("feature_group")["feature"].count().to_dict()
    return {"sum_abs_coef_by_group": group_sum, "nonzero_count_by_group": group_nonzero}


def precurve_safety_diagnostics(scalar_frame: pd.DataFrame) -> dict:
    disabled_cols = [c for c in scalar_frame.columns if c.startswith("pc__precurve_disabled_flag_")]
    confidence_cols = [c for c in scalar_frame.columns if c.startswith("pc__confidence_")]
    delta_cols = [c for c in scalar_frame.columns if c.startswith("pc__delta_pred_") and not any(x in c for x in ["mean", "std", "min", "max", "range", "abs"])]
    diag: dict[str, Any] = {}
    if disabled_cols:
        disabled = scalar_frame[disabled_cols].apply(pd.to_numeric, errors="coerce").fillna(1.0)
        diag["share_precurve_disabled"] = float(disabled.mean(axis=1).mean())
        diag["share_all_sources_disabled"] = float((disabled.mean(axis=1) >= 1.0 - 1e-9).mean())
    if confidence_cols:
        conf = scalar_frame[confidence_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        diag["mean_precurve_confidence"] = float(conf.mean(axis=1).mean())
        diag["p95_precurve_confidence"] = float(np.percentile(conf.to_numpy(dtype=float), 95))
    if delta_cols:
        delta = scalar_frame[delta_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).abs().to_numpy(dtype=float)
        diag["precurve_delta_mw_p50"] = float(np.percentile(delta, 50))
        diag["precurve_delta_mw_p90"] = float(np.percentile(delta, 90))
        diag["precurve_delta_mw_p95"] = float(np.percentile(delta, 95))
        diag["precurve_delta_mw_max"] = float(np.max(delta))
    return diag


def assert_no_target_derived_features(columns: list[str]) -> None:
    forbidden = ["v_eff_label", "inverse_label", "delta_v_label", "valid_inverse_mask"]
    bad = [c for c in columns if any(token in c for token in forbidden)]
    if bad:
        raise ValueError(f"Target-derived inverse-curve features leaked into stacker features: {bad[:20]}")


def build_feature_store(args) -> dict:
    sources = resolve_sources(args.sources)
    base_train, base_valid, pred_cols = read_source_predictions(args.sister_stack_dir, sources)
    base_train[TIME_COL] = pd.to_datetime(base_train[TIME_COL])
    base_valid[TIME_COL] = pd.to_datetime(base_valid[TIME_COL])

    legacy_train, legacy_valid, legacy_groups = build_legacy_features(
        base_train, base_valid, pred_cols, Path(args.sister_stack_dir), gap_aware_phase=False
    )

    train = source_prediction_context(base_train, pred_cols)
    valid = source_prediction_context(base_valid, pred_cols)

    train, valid, pc_diag = attach_precurve_columns(train, valid, Path(args.precurve_dir), sources)
    train, valid, stack_diag = attach_precurve_stack_candidate(train, valid, Path(args.wind_delta_dir))
    train, valid, champion_diag = attach_champion_predictions(train, valid, Path(args.champion_dir))

    scalar_train, scalar_valid, scalar_groups = build_precurve_scalar_features(train, valid, sources)
    train["rews_mean"] = scalar_train["rews_mean"].to_numpy(dtype=float)
    valid["rews_mean"] = scalar_valid["rews_mean"].to_numpy(dtype=float)
    scalar_train, scalar_valid, wind_diag = add_windspace_candidates(train, valid, scalar_train, scalar_valid, sources)
    phase_train, phase_valid, phase_groups = build_precurve_phase_features(train, valid, scalar_train, scalar_valid, sources)

    groups_train = {
        "legacy_e2": legacy_train,
        "pc_scalar": scalar_train,
        "pc_windspace": scalar_train[[c for c in wind_diag.get("pc_windspace", []) if c in scalar_train.columns]],
        **phase_train,
    }
    groups_valid = {
        "legacy_e2": legacy_valid,
        "pc_scalar": scalar_valid,
        "pc_windspace": scalar_valid[[c for c in wind_diag.get("pc_windspace", []) if c in scalar_valid.columns]],
        **phase_valid,
    }
    feature_groups = {
        **legacy_groups,
        **scalar_groups,
        "pc_windspace": list(groups_train["pc_windspace"].columns),
        **phase_groups,
    }
    assert_no_target_derived_features([c for cols in feature_groups.values() for c in cols])
    return {
        "sources": sources,
        "pred_cols": pred_cols,
        "train": train,
        "valid": valid,
        "groups_train": groups_train,
        "groups_valid": groups_valid,
        "feature_groups": feature_groups,
        "diagnostics": {**pc_diag, **stack_diag, **champion_diag, **wind_diag},
    }


def assemble_features(store: dict, group_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    train_parts = []
    valid_parts = []
    groups = {}
    seen = set()
    for group in group_names:
        xtr = store["groups_train"].get(group)
        xva = store["groups_valid"].get(group)
        if xtr is None or xva is None:
            continue
        cols = [c for c in xtr.columns if c not in seen]
        seen.update(cols)
        train_parts.append(xtr[cols].reset_index(drop=True))
        valid_parts.append(xva[cols].reset_index(drop=True))
        groups[group] = cols
    x_train = pd.concat(train_parts, axis=1) if train_parts else pd.DataFrame(index=store["train"].index)
    x_valid = pd.concat(valid_parts, axis=1) if valid_parts else pd.DataFrame(index=store["valid"].index)
    return x_train, x_valid, groups


def peak_add(store: dict, other_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    train_peak = get_peak_add(store["train"], store["sources"], other_lambda=other_lambda)
    valid_peak = get_peak_add(store["valid"], store["sources"], other_lambda=other_lambda)
    return train_peak, valid_peak


def fit_raw_residual(store: dict, base_train, base_valid, extra_train=None, extra_valid=None, linear=False):
    train = store["train"]
    valid = store["valid"]
    y = pd.to_numeric(train[TARGET_COL], errors="coerce").to_numpy(dtype=float)
    raw_train = add_raw_weather_context(train[[TIME_COL] + store["pred_cols"]].copy(), args_sister_stack_dir, store["sources"], True)
    raw_valid = add_raw_weather_context(valid[[TIME_COL] + store["pred_cols"]].copy(), args_sister_stack_dir, store["sources"], False)
    raw_train["base_prediction_mw"] = base_train
    raw_valid["base_prediction_mw"] = base_valid
    if extra_train is not None:
        pc_cols = [col for col in extra_train.columns if col.startswith("pc__")]
        if pc_cols:
            raw_train = pd.concat([raw_train.reset_index(drop=True), extra_train[pc_cols].reset_index(drop=True)], axis=1)
            raw_valid = pd.concat([raw_valid.reset_index(drop=True), extra_valid[pc_cols].reset_index(drop=True)], axis=1)
    x_train = postprocess_feature_frame(raw_train)
    x_valid = postprocess_feature_frame(raw_valid).reindex(columns=x_train.columns)
    x_train, x_valid = fill_feature_frames(x_train, x_valid)
    residual = y - np.asarray(base_train, dtype=float)
    if linear:
        pred_tr, pred_va, model, meta = fit_ridge(x_train, x_valid, residual)
    else:
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.025,
            max_iter=120,
            max_leaf_nodes=7,
            min_samples_leaf=220,
            l2_regularization=0.5,
            early_stopping=False,
            random_state=42,
        )
        model.fit(x_train, residual)
        pred_tr = model.predict(x_train)
        pred_va = model.predict(x_valid)
        meta = {"model_type": "HistGradientBoostingRegressor", "max_iter": 120, "max_leaf_nodes": 7}
    return np.clip(pred_tr, -8.0, 8.0), np.clip(pred_va, -8.0, 8.0), meta


args_sister_stack_dir = DEFAULT_SISTER_STACK_DIR


def gate_values(store: dict, split: str, gate: str) -> np.ndarray:
    frame = store["groups_train"]["pc_scalar"] if split == "train" else store["groups_valid"]["pc_scalar"]
    if gate in frame.columns:
        return pd.to_numeric(frame[gate], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return np.ones(len(frame), dtype=float)


def apply_dip_veto(store: dict, train_corr: np.ndarray, valid_corr: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    train = store["train"]
    valid = store["valid"]
    y = pd.to_numeric(train[TARGET_COL], errors="coerce")
    label = ((y <= 10.0) & (train["champion_pred_mw"] >= 55.0)).astype(int)
    feature_cols = [
        "source_pred_mean",
        "source_pred_std",
        "source_pred_range",
        "rews_mean",
        "pc__delta_pred_mean",
        "pc__delta_v_abs_mean",
        "pc__gate_ramp_5_12",
    ]
    tr = pd.concat([train.reset_index(drop=True), store["groups_train"]["pc_scalar"].reset_index(drop=True)], axis=1)
    va = pd.concat([valid.reset_index(drop=True), store["groups_valid"]["pc_scalar"].reset_index(drop=True)], axis=1)
    cols = [c for c in feature_cols if c in tr.columns and c in va.columns]
    if label.sum() < 20 or not cols:
        return train_corr, valid_corr, {"status": "skipped", "dip_labels": int(label.sum())}
    xtr, xva = fill_feature_frames(tr[cols], va[cols])
    clf = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, min_samples_leaf=120, random_state=42)
    clf.fit(xtr, label)
    p_tr = clf.predict_proba(xtr)[:, 1]
    p_va = clf.predict_proba(xva)[:, 1]
    veto_tr = p_tr > 0.90
    veto_va = p_va > 0.90
    out_tr = np.where(veto_tr & (train_corr > 0), 0.0, train_corr)
    out_va = np.where(veto_va & (valid_corr > 0), 0.0, valid_corr)
    return out_tr, out_va, {"status": "ok", "train_veto_rows": int(veto_tr.sum()), "valid_veto_rows": int(veto_va.sum())}


def run_stacker(spec: dict, store: dict, out_dir: Path) -> tuple[np.ndarray, np.ndarray, dict, dict[str, list[str]], Any]:
    x_train, x_valid, groups = assemble_features(store, spec.get("feature_groups", ["legacy_e2"]))
    y = pd.to_numeric(store["train"][TARGET_COL], errors="coerce").to_numpy(dtype=float)
    if spec.get("model") == "elasticnet":
        base_tr, base_va, model, meta = fit_elasticnet(x_train, x_valid, y)
    else:
        base_tr, base_va, model, meta = fit_ridge(x_train, x_valid, y)
    pk_tr, pk_va = peak_add(store, float(spec.get("peak_other_lambda", 0.0)))
    pred_tr = clip_power(base_tr + pk_tr)
    pred_va = clip_power(base_va + pk_va)
    if spec.get("raw_residual"):
        res_tr, res_va, res_meta = fit_raw_residual(store, pred_tr, pred_va, store["groups_train"]["pc_scalar"], store["groups_valid"]["pc_scalar"])
        pred_tr = clip_power(pred_tr + res_tr)
        pred_va = clip_power(pred_va + res_va)
        meta["raw_residual"] = res_meta
    coef_meta = top_coefficients(model, list(x_train.columns), out_dir / "top_coefficients.csv", groups)
    meta.update(coef_meta)
    return pred_tr, pred_va, meta, groups, model


def run_constrained_delta(spec: dict, store: dict) -> tuple[np.ndarray, np.ndarray, dict, dict[str, list[str]]]:
    x_train, x_valid, groups = assemble_features(store, spec.get("feature_groups", ["pc_scalar"]))
    y = pd.to_numeric(store["train"][TARGET_COL], errors="coerce").to_numpy(dtype=float)
    champion_tr = store["train"]["champion_pred_mw"].to_numpy(dtype=float)
    champion_va = store["valid"]["champion_pred_mw"].to_numpy(dtype=float)
    residual = y - champion_tr
    delta_tr, delta_va, model, meta = fit_ridge(x_train, x_valid, residual)
    cap = float(spec.get("cap", 6.0))
    alpha = float(spec.get("alpha", 0.10))
    gate_tr = gate_values(store, "train", spec.get("gate", "pc__gate_ramp_5_12"))
    gate_va = gate_values(store, "valid", spec.get("gate", "pc__gate_ramp_5_12"))
    corr_tr = alpha * gate_tr * np.clip(delta_tr, -cap, cap)
    corr_va = alpha * gate_va * np.clip(delta_va, -cap, cap)
    pred_tr = clip_power(champion_tr + corr_tr)
    pred_va = clip_power(champion_va + corr_va)
    meta.update({"alpha": alpha, "cap": cap, "gate": spec.get("gate"), "correction_model": "Ridge"})
    return pred_tr, pred_va, meta, groups


def run_candidate_blend(spec: dict, store: dict) -> tuple[np.ndarray, np.ndarray, dict, dict[str, list[str]]]:
    cand_col = spec.get("candidate", "pred_wd40_mw")
    cand_tr = store["train"][cand_col].to_numpy(dtype=float) if cand_col in store["train"].columns else store["groups_train"]["pc_scalar"][cand_col].to_numpy(dtype=float)
    cand_va = store["valid"][cand_col].to_numpy(dtype=float) if cand_col in store["valid"].columns else store["groups_valid"]["pc_scalar"][cand_col].to_numpy(dtype=float)
    champion_tr = store["train"]["champion_pred_mw"].to_numpy(dtype=float)
    champion_va = store["valid"]["champion_pred_mw"].to_numpy(dtype=float)
    alpha = float(spec.get("alpha", 0.10))
    cap = float(spec.get("cap", 10.0))
    gate = spec.get("gate", "pc__gate_ramp_5_12")
    corr_tr = alpha * gate_values(store, "train", gate) * np.clip(cand_tr - champion_tr, -cap, cap)
    corr_va = alpha * gate_values(store, "valid", gate) * np.clip(cand_va - champion_va, -cap, cap)
    meta = {"candidate": cand_col, "alpha": alpha, "cap": cap, "gate": gate}
    if spec.get("dip_veto"):
        corr_tr, corr_va, veto_meta = apply_dip_veto(store, corr_tr, corr_va)
        meta["dip_veto"] = veto_meta
    return clip_power(champion_tr + corr_tr), clip_power(champion_va + corr_va), meta, {"pc_scalar": list(store["groups_train"]["pc_scalar"].columns)}


def run_alpha_gate(spec: dict, store: dict) -> tuple[np.ndarray, np.ndarray, dict, dict[str, list[str]]]:
    candidate = spec.get("candidate", "pred_wd40_mw")
    cand_tr = store["train"][candidate].to_numpy(dtype=float)
    cand_va = store["valid"][candidate].to_numpy(dtype=float)
    champion_tr = store["train"]["champion_pred_mw"].to_numpy(dtype=float)
    champion_va = store["valid"]["champion_pred_mw"].to_numpy(dtype=float)
    cap = float(spec.get("cap", 10.0))
    alpha_max = float(spec.get("alpha_max", 0.25))
    delta_tr = np.clip(cand_tr - champion_tr, -cap, cap)
    delta_va = np.clip(cand_va - champion_va, -cap, cap)
    y = pd.to_numeric(store["train"][TARGET_COL], errors="coerce").to_numpy(dtype=float)
    gate_tr = gate_values(store, "train", spec.get("gate", "pc__gate_ramp_5_12"))
    gate_va = gate_values(store, "valid", spec.get("gate", "pc__gate_ramp_5_12"))
    label = np.clip((y - champion_tr) / np.where(np.abs(delta_tr) < 1e-6, np.nan, delta_tr), 0.0, alpha_max)
    fit_mask = np.isfinite(label) & (np.abs(delta_tr) >= 2.0) & (gate_tr > 0.05)
    x_train, x_valid, groups = assemble_features(store, ["legacy_e2", "pc_scalar"])
    if int(fit_mask.sum()) < 200:
        alpha_tr = np.full(len(x_train), 0.10)
        alpha_va = np.full(len(x_valid), 0.10)
        meta = {"status": "fallback_constant_alpha", "fit_rows": int(fit_mask.sum())}
    else:
        xtr, xva = fill_feature_frames(x_train, x_valid)
        model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=5, min_samples_leaf=120, l2_regularization=0.5, random_state=42)
        model.fit(xtr.loc[fit_mask], label[fit_mask])
        alpha_tr = np.clip(model.predict(xtr), 0.0, alpha_max)
        alpha_va = np.clip(model.predict(xva), 0.0, alpha_max)
        meta = {"status": "ok", "fit_rows": int(fit_mask.sum()), "alpha_max": alpha_max, "alpha_valid_mean": float(np.mean(alpha_va))}
    pred_tr = clip_power(champion_tr + alpha_tr * gate_tr * delta_tr)
    pred_va = clip_power(champion_va + alpha_va * gate_va * delta_va)
    return pred_tr, pred_va, meta, groups


def run_regime_alpha_table(spec: dict, store: dict) -> tuple[np.ndarray, np.ndarray, dict, dict[str, list[str]]]:
    candidate = spec.get("candidate", "pred_wd40_mw")
    cap = float(spec.get("cap", 10.0))
    train = store["train"]
    valid = store["valid"]
    scalar_tr = store["groups_train"]["pc_scalar"]
    scalar_va = store["groups_valid"]["pc_scalar"]
    y = pd.to_numeric(train[TARGET_COL], errors="coerce").to_numpy(dtype=float)
    champ_tr = train["champion_pred_mw"].to_numpy(dtype=float)
    champ_va = valid["champion_pred_mw"].to_numpy(dtype=float)
    delta_tr = np.clip(train[candidate].to_numpy(dtype=float) - champ_tr, -cap, cap)
    delta_va = np.clip(valid[candidate].to_numpy(dtype=float) - champ_va, -cap, cap)
    dt_tr = pd.to_datetime(train[TIME_COL])
    dt_va = pd.to_datetime(valid[TIME_COL])

    def keys(frame, scalar, dt):
        v = pd.to_numeric(scalar["pc__v_source_mean"], errors="coerce")
        rng = pd.to_numeric(frame["source_pred_range"], errors="coerce")
        return pd.DataFrame(
            {
                "v_bin": pd.cut(v, [0, 5, 7, 8, 9, 10, 12, 18, 40], labels=False, include_lowest=True).astype(float).fillna(-1).astype(int),
                "d_bin": pd.cut(rng, [0, 10, 18, 25, 35, 60, 1000], labels=False, include_lowest=True).astype(float).fillna(-1).astype(int),
                "month_group": np.select([dt.dt.month.isin([1, 2, 3]), dt.dt.month.isin([4, 5])], [0, 1], default=2),
                "hour_group": np.select([dt.dt.hour.between(0, 5), dt.dt.hour.between(6, 17)], [0, 1], default=2),
            }
        )

    ktr = keys(train, scalar_tr, dt_tr)
    kva = keys(valid, scalar_va, dt_va)
    alpha_grid = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    global_scores = [mean_absolute_error(y, clip_power(champ_tr + a * delta_tr)) for a in alpha_grid]
    global_alpha = float(alpha_grid[int(np.argmin(global_scores))])
    table = []
    work = ktr.copy()
    work["row"] = np.arange(len(work))
    for key, idx in work.groupby(list(ktr.columns), sort=False)["row"]:
        idx = idx.to_numpy(dtype=int)
        if len(idx) < 80:
            continue
        scores = [mean_absolute_error(y[idx], clip_power(champ_tr[idx] + a * delta_tr[idx])) for a in alpha_grid]
        best_alpha = float(alpha_grid[int(np.argmin(scores))])
        shrink = len(idx) / (len(idx) + 150.0)
        row = dict(zip(ktr.columns, key if isinstance(key, tuple) else (key,)))
        row["alpha"] = shrink * best_alpha + (1.0 - shrink) * global_alpha
        row["rows"] = int(len(idx))
        table.append(row)
    table_df = pd.DataFrame(table)

    def apply(keys_df):
        if table_df.empty:
            return np.full(len(keys_df), global_alpha)
        tmp = keys_df.copy()
        tmp["_row"] = np.arange(len(tmp))
        merged = tmp.merge(table_df, on=list(keys_df.columns), how="left", sort=False).sort_values("_row")
        return merged["alpha"].fillna(global_alpha).to_numpy(dtype=float)

    alpha_tr = apply(ktr)
    alpha_va = apply(kva)
    pred_tr = clip_power(champ_tr + alpha_tr * delta_tr)
    pred_va = clip_power(champ_va + alpha_va * delta_va)
    meta = {"global_alpha": global_alpha, "n_cells": int(len(table_df)), "alpha_valid_mean": float(np.mean(alpha_va))}
    return pred_tr, pred_va, meta, {"pc_scalar": list(scalar_tr.columns)}


def run_peak_rescue(spec: dict, store: dict) -> tuple[np.ndarray, np.ndarray, dict, dict[str, list[str]]]:
    scalar_tr = store["groups_train"]["pc_scalar"]
    scalar_va = store["groups_valid"]["pc_scalar"]
    train = store["train"]
    valid = store["valid"]
    champ_tr = train["champion_pred_mw"].to_numpy(dtype=float)
    champ_va = valid["champion_pred_mw"].to_numpy(dtype=float)
    max_tr = np.maximum(train["source_pred_max"].to_numpy(dtype=float), scalar_tr["pc__pred_precurve_max"].to_numpy(dtype=float))
    max_va = np.maximum(valid["source_pred_max"].to_numpy(dtype=float), scalar_va["pc__pred_precurve_max"].to_numpy(dtype=float))
    alpha = float(spec.get("alpha", 0.10))
    cap = float(spec.get("cap", 12.0))
    def calc(frame, scalar, champ, max_cand):
        delta = max_cand - champ
        mask = (
            (delta > 10.0)
            & (frame["source_pred_range"].between(12.0, 40.0))
            & ((scalar["pc__gate_ramp_5_12"] > 0.2) | (scalar["pc__gate_disagreement_18_35"] > 0.2))
            & (champ < 70.0)
        )
        return np.where(mask, alpha * np.clip(delta, 0.0, cap), 0.0), int(mask.sum())
    corr_tr, rows_tr = calc(train, scalar_tr, champ_tr, max_tr)
    corr_va, rows_va = calc(valid, scalar_va, champ_va, max_va)
    meta = {"alpha": alpha, "cap": cap, "train_rescue_rows": rows_tr, "valid_rescue_rows": rows_va}
    return clip_power(champ_tr + corr_tr), clip_power(champ_va + corr_va), meta, {"pc_scalar": list(scalar_tr.columns)}


def run_raw_or_linear_residual(spec: dict, store: dict, linear: bool) -> tuple[np.ndarray, np.ndarray, dict, dict[str, list[str]]]:
    champ_tr = store["train"]["champion_pred_mw"].to_numpy(dtype=float)
    champ_va = store["valid"]["champion_pred_mw"].to_numpy(dtype=float)
    res_tr, res_va, meta = fit_raw_residual(
        store,
        champ_tr,
        champ_va,
        store["groups_train"]["pc_scalar"],
        store["groups_valid"]["pc_scalar"],
        linear=linear,
    )
    return clip_power(champ_tr + res_tr), clip_power(champ_va + res_va), meta, {"pc_scalar": list(store["groups_train"]["pc_scalar"].columns)}


def save_experiment_outputs(spec: dict, store: dict, pred_train, pred_valid, meta: dict, groups: dict[str, list[str]], out_dir: Path, ask_lb: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_id = spec["name"]
    train = store["train"]
    valid = store["valid"]
    champion_tr = train["champion_pred_mw"].to_numpy(dtype=float)
    champion_va = valid["champion_pred_mw"].to_numpy(dtype=float)
    y = pd.to_numeric(train[TARGET_COL], errors="coerce").to_numpy(dtype=float)
    pred_train = clip_power(pred_train)
    pred_valid = clip_power(pred_valid)

    train_out = train[[TIME_COL, TARGET_COL]].copy()
    train_out["champion_pred_mw"] = champion_tr
    train_out["prediction_mw"] = pred_train
    train_out["correction_vs_champion_mw"] = pred_train - champion_tr
    train_out.to_csv(out_dir / "train_predictions.csv", index=False)
    valid_out = valid[[TIME_COL]].copy()
    valid_out["champion_pred_mw"] = champion_va
    valid_out["prediction_mw"] = pred_valid
    valid_out["correction_vs_champion_mw"] = pred_valid - champion_va
    valid_out.to_csv(out_dir / "valid_predictions_full.csv", index=False)
    submission_path = create_submission(pred_valid, out_dir)

    slice_metrics = evaluate_slices(train, pred_train, champion_tr, exp_id)
    slice_metrics.to_csv(out_dir / "slice_metrics.csv", index=False)
    feature_groups = {**{k: v for k, v in store["feature_groups"].items() if k in groups}, **groups}
    save_json(out_dir / "feature_groups.json", feature_groups)
    feature_cols = [c for cols in groups.values() for c in cols]
    assert_no_target_derived_features(feature_cols)
    save_json(out_dir / "feature_columns.json", feature_cols)
    save_json(out_dir / "experiment_spec.json", spec)
    pc_cols = [c for c in store["groups_train"]["pc_scalar"].columns if c.startswith("pc__")]
    feature_drift(store["groups_train"]["pc_scalar"], store["groups_valid"]["pc_scalar"], pc_cols).to_csv(out_dir / "feature_drift_pc_scalar.csv", index=False)

    full = slice_metrics[slice_metrics["slice_name"] == "full_oof"].iloc[0].to_dict() if not slice_metrics.empty else {}
    corr_diag = correction_diagnostics(pred_train, champion_tr)
    diagnostics = {
        "experiment_id": exp_id,
        "description": spec.get("description"),
        "reference_champion_id": "WD00_fixed_best_reference",
        "reference_champion_public_score": REFERENCE_CHAMPION_SCORE,
        "candidate_best_id": CANDIDATE_BEST_ID,
        "candidate_best_public_score": CANDIDATE_BEST_SCORE,
        "feature_count_total": int(len(feature_cols)),
        "feature_count_legacy_e2": int(len(groups.get("legacy_e2", []))),
        "feature_count_precurve_scalar": int(len(groups.get("pc_scalar", []))),
        "feature_count_precurve_phase": int(sum(len(groups.get(g, [])) for g in ["pc_phase_minimal", "pc_phase_mirror", "pc_phase_delta", "pc_phase_windspace"])),
        "model_type": meta.get("model_type", spec.get("type")),
        "alpha": meta.get("alpha", spec.get("alpha")),
        "full_oof_mae": full.get("mae_mw"),
        "full_oof_nmae": full.get("nmae_pct"),
        "reference_full_oof_mae": full.get("reference_mae_mw"),
        "prediction_mean_mw": float(np.mean(pred_valid)),
        "prediction_min_mw": float(np.min(pred_valid)),
        "prediction_max_mw": float(np.max(pred_valid)),
        "public_score_pct": None,
        "submission_path": str(submission_path),
        "meta": meta,
        "precurve_safety_train": precurve_safety_diagnostics(store["groups_train"]["pc_scalar"]),
        "precurve_safety_valid": precurve_safety_diagnostics(store["groups_valid"]["pc_scalar"]),
        **corr_diag,
    }
    if ask_lb:
        diagnostics["public_score_pct"] = input(f"Public score for {exp_id} (empty to skip): ").strip() or None
    save_json(out_dir / "diagnostics.json", diagnostics)
    return diagnostics


def run_one(spec: dict, store: dict, args) -> dict:
    out_dir = Path(args.out_dir) / spec["name"]
    if spec["type"] == "audit":
        x_train, x_valid, groups = assemble_features(store, spec.get("feature_groups", ["legacy_e2"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(out_dir / "feature_columns.json", list(x_train.columns))
        save_json(out_dir / "feature_groups.json", groups)
        diag = {
            "experiment_id": spec["name"],
            "feature_count_total": int(x_train.shape[1]),
            "feature_count_legacy_e2": int(x_train.shape[1]),
            "train_shape": list(x_train.shape),
            "valid_shape": list(x_valid.shape),
            "train_nan_total": int(x_train.isna().sum().sum()),
            "valid_nan_total": int(x_valid.isna().sum().sum()),
            "train_timestamp_gaps": timestamp_gap_diagnostics(store["train"]),
            "valid_timestamp_gaps": timestamp_gap_diagnostics(store["valid"]),
            "precurve_safety_train": precurve_safety_diagnostics(store["groups_train"]["pc_scalar"]),
            "precurve_safety_valid": precurve_safety_diagnostics(store["groups_valid"]["pc_scalar"]),
            "forbidden_inverse_feature_check": "passed",
        }
        save_json(out_dir / "diagnostics.json", diag)
        return diag

    if spec["type"] == "stacker":
        pred_tr, pred_va, meta, groups, _ = run_stacker(spec, store, out_dir)
    elif spec["type"] == "constrained_delta":
        pred_tr, pred_va, meta, groups = run_constrained_delta(spec, store)
    elif spec["type"] == "candidate_blend":
        pred_tr, pred_va, meta, groups = run_candidate_blend(spec, store)
    elif spec["type"] == "alpha_gate":
        pred_tr, pred_va, meta, groups = run_alpha_gate(spec, store)
    elif spec["type"] == "regime_alpha_table":
        pred_tr, pred_va, meta, groups = run_regime_alpha_table(spec, store)
    elif spec["type"] == "peak_rescue":
        pred_tr, pred_va, meta, groups = run_peak_rescue(spec, store)
    elif spec["type"] == "raw_residual_only":
        pred_tr, pred_va, meta, groups = run_raw_or_linear_residual(spec, store, linear=False)
    elif spec["type"] == "linear_residual_only":
        pred_tr, pred_va, meta, groups = run_raw_or_linear_residual(spec, store, linear=True)
    else:
        raise ValueError(f"Unknown type: {spec['type']}")
    return save_experiment_outputs(spec, store, pred_tr, pred_va, meta, groups, out_dir, ask_lb=args.ask_lb)


def append_summary(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path = out_dir / "summary_precurve_245.csv"
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sister_stack_dir", default=DEFAULT_SISTER_STACK_DIR)
    parser.add_argument("--precurve_dir", default=DEFAULT_WIND_DELTA_DIR)
    parser.add_argument("--wind_delta_dir", default=DEFAULT_WIND_DELTA_DIR)
    parser.add_argument("--champion_dir", default=DEFAULT_CHAMPION_DIR)
    parser.add_argument("--out_dir", default="data/sister_stack/runs/precurve_245")
    parser.add_argument("--sources", default="competition,gfs,icon,gem")
    parser.add_argument("--experiments", nargs="*", default=["batch_a"])
    parser.add_argument("--ask_lb", action="store_true")
    parser.add_argument("--max_public_submissions", type=int, default=None)
    parser.add_argument("--dry_run_features", action="store_true")
    parser.add_argument("--strict_feature_count", action="store_true")
    parser.add_argument("--no_auto_iterations", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    np.random.seed(args.seed)
    global args_sister_stack_dir
    args_sister_stack_dir = args.sister_stack_dir

    store = build_feature_store(args)
    legacy_count = len(store["feature_groups"].get("legacy_e2", []))
    if args.strict_feature_count and legacy_count != 245:
        raise SystemExit(f"Legacy E2 feature count is {legacy_count}, expected 245.")
    if args.dry_run_features:
        out = Path(args.out_dir) / "PC00_legacy_feature_audit"
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / "feature_groups.json", store["feature_groups"])
        save_json(out / "diagnostics.json", {"legacy_e2_feature_count": legacy_count, **store["diagnostics"]})
        print(f"Dry-run feature diagnostics saved to {out}")
        return

    specs = experiment_specs(args.experiments)
    if args.max_public_submissions is not None and args.ask_lb:
        keep_ask = int(args.max_public_submissions)
    else:
        keep_ask = None

    rows = []
    for i, spec in enumerate(specs):
        original_ask = args.ask_lb
        if keep_ask is not None and i >= keep_ask:
            args.ask_lb = False
        print(f"Running {spec['name']}")
        rows.append(run_one(spec, store, args))
        args.ask_lb = original_ask
        append_summary(Path(args.out_dir), [rows[-1]])
        print(f"Finished {spec['name']}: nmae={rows[-1].get('full_oof_nmae')} public={rows[-1].get('public_score_pct')}")
    print(f"Done. Summary: {Path(args.out_dir) / 'summary_precurve_245.csv'}")


if __name__ == "__main__":
    main()
