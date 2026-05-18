from __future__ import annotations

import pickle
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


FARM_CAPACITY_MW = 90.09
ALPHA = 0.15
CAP_MW = 10.0
VETO_THRESHOLD = 0.90
SUBMISSION_COL = "Выработка. Результирующий рассчет"

FEATURE_COLS = [
    "source_pred_mean",
    "source_pred_std",
    "source_pred_range",
    "rews_mean",
    "pc__delta_pred_mean",
    "pc__delta_v_abs_mean",
    "pc__gate_ramp_5_12",
]


def clip_power(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 0.0, FARM_CAPACITY_MW)


def _numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required feature columns: {missing}")
    return df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def fit_pc70_model(train: pd.DataFrame) -> dict[str, Any]:
    required = ["target_mw", "champion_pred_mw", *FEATURE_COLS]
    missing = [c for c in required if c not in train.columns]
    if missing:
        raise KeyError(f"Missing required training columns: {missing}")

    y = pd.to_numeric(train["target_mw"], errors="coerce").to_numpy(dtype=float)
    champion = pd.to_numeric(train["champion_pred_mw"], errors="coerce").to_numpy(dtype=float)
    label = ((y <= 10.0) & (champion >= 55.0)).astype(int)

    x = _numeric_frame(train, FEATURE_COLS)
    medians = x.median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_filled = x.fillna(medians)

    model = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=7,
        min_samples_leaf=120,
        random_state=42,
    )
    model.fit(x_filled, label)
    return {
        "model_type": "pc70_dip_veto_histgbm_classifier",
        "feature_cols": FEATURE_COLS,
        "medians": medians.to_dict(),
        "classifier": model,
        "alpha": ALPHA,
        "cap_mw": CAP_MW,
        "veto_threshold": VETO_THRESHOLD,
        "label_positive_count": int(label.sum()),
        "train_rows": int(len(train)),
    }


def save_model(artifact: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(artifact, f)


def load_model(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return pickle.load(f)


def predict_pc70(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    required = ["champion_pred_mw", "pred_wd40_mw", "pc__gate_ramp_5_12", *artifact["feature_cols"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required prediction columns: {missing}")

    champion = pd.to_numeric(df["champion_pred_mw"], errors="coerce").to_numpy(dtype=float)
    candidate = pd.to_numeric(df["pred_wd40_mw"], errors="coerce").to_numpy(dtype=float)
    gate = pd.to_numeric(df["pc__gate_ramp_5_12"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    alpha = float(artifact["alpha"])
    cap = float(artifact["cap_mw"])
    correction = alpha * gate * np.clip(candidate - champion, -cap, cap)

    x = _numeric_frame(df, list(artifact["feature_cols"]))
    medians = pd.Series(artifact["medians"], dtype=float)
    x_filled = x.fillna(medians)
    veto_probability = artifact["classifier"].predict_proba(x_filled)[:, 1]
    veto = veto_probability > float(artifact["veto_threshold"])
    correction = np.where(veto & (correction > 0), 0.0, correction)

    out = df[["timestamp"]].copy() if "timestamp" in df.columns else pd.DataFrame(index=df.index)
    out["champion_pred_mw"] = champion
    out["pred_wd40_mw"] = candidate
    out["pc70_correction_mw"] = correction
    out["dip_veto_probability"] = veto_probability
    out["dip_veto_flag"] = veto.astype(int)
    out["prediction_mw"] = clip_power(champion + correction)
    return out


def write_submission(prediction: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({SUBMISSION_COL: clip_power(prediction["prediction_mw"].to_numpy(dtype=float))})
    sub.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
