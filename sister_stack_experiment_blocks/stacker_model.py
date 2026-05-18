from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

TIME_COL = "METEOFORECASTHOUR_OPENM_Datetime"
TARGET_COL = "Выработка. Результирующий расчет"
SUBMISSION_COL = "Выработка. Результирующий рассчет"
REPAIR_COL = "Кол-во_ВЭУ_в_ремонте"
FARM_CAPACITY_MW = 90.09


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _read_pred(path: str | Path, source: str, sort_by_time: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    pred_col = f"pred_{source}"
    if pred_col not in df.columns:
        candidates = [c for c in df.columns if c.startswith("pred_") or c in {"prediction_mw", "base_prediction_mw"}]
        if len(candidates) != 1:
            raise ValueError(f"Cannot find prediction column for {source} in {path}. Columns={list(df.columns)}")
        df = df.rename(columns={candidates[0]: pred_col})
    keep = [TIME_COL, pred_col]
    if TARGET_COL in df.columns:
        keep.append(TARGET_COL)
    # valid files may include peak columns. Keep them for optional final peak correction.
    for c in [f"peak_add_{source}", f"final_pred_{source}"]:
        if c in df.columns:
            keep.append(c)
    out = df[keep].copy()
    if sort_by_time:
        out = out.sort_values(TIME_COL).reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)
    return out


def _calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = out[TIME_COL]
    hour = dt.dt.hour.astype(float)
    month = dt.dt.month.astype(float)
    doy = dt.dt.dayofyear.astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 366.0)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 366.0)
    return out


def _attach_repair(df: pd.DataFrame, prepared_csv: str | Path | None) -> pd.DataFrame:
    if prepared_csv is None:
        df[REPAIR_COL] = 0.0
        return df
    src = pd.read_csv(prepared_csv)
    if TIME_COL not in src.columns or REPAIR_COL not in src.columns:
        df[REPAIR_COL] = 0.0
        return df
    src[TIME_COL] = pd.to_datetime(src[TIME_COL])
    return df.merge(src[[TIME_COL, REPAIR_COL]], on=TIME_COL, how="left", sort=False)


def build_stacker_tables(
    source_pred_meta: list[dict[str, Any]],
    out_dir: str | Path,
    prepared_competition_train: str | Path | None = None,
    prepared_competition_valid: str | Path | None = None,
) -> tuple[Path, Path, list[str]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not source_pred_meta:
        raise ValueError("No source predictions passed to stacker")

    train_table: pd.DataFrame | None = None
    valid_table: pd.DataFrame | None = None
    pred_cols: list[str] = []

    for meta in source_pred_meta:
        source = meta["source"]
        oof = _read_pred(meta["oof_path"], source, sort_by_time=True)
        # Do not sort valid: submission must preserve valid_features.csv row order.
        val = _read_pred(meta["valid_path"], source, sort_by_time=False)
        pred_col = f"pred_{source}"
        pred_cols.append(pred_col)

        if train_table is None:
            if TARGET_COL not in oof.columns:
                raise ValueError(f"OOF file for {source} does not contain target")
            train_table = oof[[TIME_COL, TARGET_COL, pred_col]].copy()
        else:
            train_table = train_table.merge(oof[[TIME_COL, pred_col]], on=TIME_COL, how="inner", sort=False)

        val_keep = [TIME_COL, pred_col]
        for c in [f"peak_add_{source}", f"final_pred_{source}"]:
            if c in val.columns:
                val_keep.append(c)
        if valid_table is None:
            valid_table = val[val_keep].copy()
        else:
            valid_table = valid_table.merge(val[val_keep], on=TIME_COL, how="inner", sort=False)

    assert train_table is not None and valid_table is not None
    for df in [train_table, valid_table]:
        df[pred_cols] = df[pred_cols].astype(float)
        df["pred_mean"] = df[pred_cols].mean(axis=1)
        df["pred_std"] = df[pred_cols].std(axis=1).fillna(0.0)
        df["pred_min"] = df[pred_cols].min(axis=1)
        df["pred_max"] = df[pred_cols].max(axis=1)
        df["pred_range"] = df["pred_max"] - df["pred_min"]

    train_table = _attach_repair(train_table, prepared_competition_train)
    valid_table = _attach_repair(valid_table, prepared_competition_valid)
    train_table[REPAIR_COL] = pd.to_numeric(train_table.get(REPAIR_COL, 0.0), errors="coerce").fillna(0.0)
    valid_table[REPAIR_COL] = pd.to_numeric(valid_table.get(REPAIR_COL, 0.0), errors="coerce").fillna(0.0)

    train_table = _calendar_features(train_table)
    valid_table = _calendar_features(valid_table)

    train_path = out_dir / "stacker_train.csv"
    valid_path = out_dir / "stacker_valid.csv"
    train_table.to_csv(train_path, index=False)
    valid_table.to_csv(valid_path, index=False)
    return train_path, valid_path, pred_cols


def _feature_columns(df: pd.DataFrame, pred_cols: list[str], stacker_cfg: dict[str, Any]) -> list[str]:
    use_extra = bool(stacker_cfg.get("use_extra_features", False))
    if not use_extra:
        return pred_cols
    excluded = {TIME_COL, TARGET_COL}
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c]) and not c.startswith("peak_add_") and not c.startswith("final_pred_")]


def _fit_ridge(train_df: pd.DataFrame, valid_df: pd.DataFrame, features: list[str], cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    X = train_df[features].replace([np.inf, -np.inf], np.nan)
    X_valid = valid_df[features].replace([np.inf, -np.inf], np.nan)
    med = X.median(numeric_only=True).fillna(0.0)
    X = X.fillna(med)
    X_valid = X_valid.fillna(med)
    y = train_df[TARGET_COL].astype(float).values

    alpha = float(cfg.get("alpha", 1.0))
    positive = bool(cfg.get("positive", True))
    if alpha <= 0:
        model = LinearRegression(positive=positive)
    else:
        # positive=True requires lbfgs in sklearn Ridge.
        model = Ridge(alpha=alpha, positive=positive, solver="lbfgs" if positive else "auto", max_iter=20000)
    model.fit(X.values, y)
    train_pred = np.clip(model.predict(X.values), 0.0, FARM_CAPACITY_MW)
    submit_pred = np.clip(model.predict(X_valid.values), 0.0, FARM_CAPACITY_MW)
    info = {
        "model_type": "ridge" if alpha > 0 else "linear_regression",
        "alpha": alpha,
        "positive": positive,
        "intercept": float(getattr(model, "intercept_", 0.0)),
        "coef": {f: float(w) for f, w in zip(features, getattr(model, "coef_", np.zeros(len(features))))},
    }
    return train_pred, submit_pred, info


def _fit_mlp(train_df: pd.DataFrame, valid_df: pd.DataFrame, features: list[str], cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    # Lazy import: avoids torch / NumPy binary warnings when using Ridge stacker.
    import torch
    import torch.nn as nn

    class MLPStacker(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (32, 16), dropout: float = 0.1):
            super().__init__()
            layers: list[nn.Module] = []
            prev = input_dim
            for h in hidden_dims:
                layers.append(nn.Linear(prev, int(h)))
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(float(dropout)))
                prev = int(h)
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    seed = int(cfg.get("random_seed", 42))
    torch.manual_seed(seed)
    X = train_df[features].replace([np.inf, -np.inf], np.nan)
    X_valid = valid_df[features].replace([np.inf, -np.inf], np.nan)
    med = X.median(numeric_only=True).fillna(0.0)
    X = X.fillna(med)
    X_valid = X_valid.fillna(med)
    y = train_df[TARGET_COL].astype(float).values

    n = len(train_df)
    valid_fraction = float(cfg.get("valid_fraction", 0.18))
    n_val = max(1, int(round(n * valid_fraction)))
    train_idx = np.arange(0, n - n_val)
    val_idx = np.arange(n - n_val, n)

    scaler = StandardScaler()
    X_train_np = scaler.fit_transform(X.iloc[train_idx].values)
    X_val_np = scaler.transform(X.iloc[val_idx].values)
    model = MLPStacker(len(features), cfg.get("hidden_dims", [32, 16]), float(cfg.get("dropout", 0.1)))
    optim = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 1e-3)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    xtr = torch.tensor(X_train_np, dtype=torch.float32)
    ytr = torch.tensor(y[train_idx], dtype=torch.float32)
    xva = torch.tensor(X_val_np, dtype=torch.float32)

    best_state = None
    best_val = float("inf")
    best_epoch = -1
    no_improve = 0
    history = []
    for epoch in range(int(cfg.get("epochs", 2000))):
        model.train(); optim.zero_grad()
        loss = loss_fn(model(xtr), ytr)
        loss.backward(); optim.step()
        model.eval()
        with torch.no_grad():
            val_pred = np.clip(model(xva).detach().cpu().numpy(), 0.0, FARM_CAPACITY_MW)
        val_mae = float(mean_absolute_error(y[val_idx], val_pred))
        history.append({"epoch": epoch, "val_mae_mw": val_mae, "train_loss": float(loss.item())})
        if val_mae < best_val - 1e-6:
            best_val = val_mae; best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= int(cfg.get("patience", 120)):
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    # Refit final model for best_epoch + 1 epochs on all train.
    final_scaler = StandardScaler()
    X_all_np = final_scaler.fit_transform(X.values)
    X_submit_np = final_scaler.transform(X_valid.values)
    final_model = MLPStacker(len(features), cfg.get("hidden_dims", [32, 16]), float(cfg.get("dropout", 0.1)))
    final_optim = torch.optim.AdamW(final_model.parameters(), lr=float(cfg.get("learning_rate", 1e-3)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    xall = torch.tensor(X_all_np, dtype=torch.float32)
    yall = torch.tensor(y, dtype=torch.float32)
    for _ in range(max(1, best_epoch + 1)):
        final_model.train(); final_optim.zero_grad()
        loss = loss_fn(final_model(xall), yall)
        loss.backward(); final_optim.step()
    final_model.eval()
    with torch.no_grad():
        train_pred = np.clip(final_model(xall).detach().cpu().numpy(), 0.0, FARM_CAPACITY_MW)
        submit_pred = np.clip(final_model(torch.tensor(X_submit_np, dtype=torch.float32)).detach().cpu().numpy(), 0.0, FARM_CAPACITY_MW)
    return train_pred, submit_pred, {"model_type": "mlp", "best_epoch": int(best_epoch), "best_time_valid_mae_mw": float(best_val), "history": history[-20:]}


def train_stacker(
    train_csv: str | Path,
    valid_csv: str | Path,
    out_dir: str | Path,
    stacker_cfg: dict[str, Any],
    pred_cols: list[str],
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(stacker_cfg.get("random_seed", 42))
    _set_seed(seed)

    train_df = pd.read_csv(train_csv, parse_dates=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)
    # Do not sort valid: row order is submission order.
    valid_df = pd.read_csv(valid_csv, parse_dates=[TIME_COL]).reset_index(drop=True)
    features = _feature_columns(train_df, pred_cols, stacker_cfg)
    if not features:
        raise ValueError("No numeric features for stacker")

    model_type = str(stacker_cfg.get("model_type", "ridge")).lower()
    if model_type in {"ridge", "linear", "linear_regression"}:
        train_pred, submit_pred, model_info = _fit_ridge(train_df, valid_df, features, stacker_cfg)
    elif model_type == "mlp":
        train_pred, submit_pred, model_info = _fit_mlp(train_df, valid_df, features, stacker_cfg)
    else:
        raise ValueError(f"Unsupported stacker model_type={model_type!r}")

    peak_source = stacker_cfg.get("add_peak_from_source")
    peak_col = f"peak_add_{peak_source}" if peak_source else None
    if peak_col and peak_col in valid_df.columns:
        peak_lambda = float(stacker_cfg.get("peak_lambda", 1.0))
        submit_pred = np.clip(submit_pred + peak_lambda * valid_df[peak_col].astype(float).values, 0.0, FARM_CAPACITY_MW)
        model_info["added_peak_col"] = peak_col
        model_info["added_peak_lambda"] = peak_lambda

    train_mae = float(mean_absolute_error(train_df[TARGET_COL].astype(float).values, train_pred))
    pd.DataFrame({SUBMISSION_COL: submit_pred}).to_csv(out_dir / "submission.csv", index=False, lineterminator="\n", float_format="%.6f")

    pred_full = valid_df[[TIME_COL]].copy()
    pred_full["prediction_mw"] = submit_pred
    pred_full.to_csv(out_dir / "stacker_valid_predictions_full.csv", index=False)

    train_pred_df = train_df[[TIME_COL, TARGET_COL]].copy()
    train_pred_df["stacker_pred_in_sample_mw"] = train_pred
    train_pred_df.to_csv(out_dir / "stacker_train_predictions_in_sample.csv", index=False)

    diag = {
        "model_info": model_info,
        "features": features,
        "n_features": len(features),
        "n_train_rows": int(len(train_df)),
        "n_valid_rows": int(len(valid_df)),
        "train_in_sample_mae_mw": train_mae,
        "train_in_sample_nmae_pct": train_mae / FARM_CAPACITY_MW * 100.0,
        "submission_path": str(out_dir / "submission.csv"),
        "prediction_min_mw": float(np.min(submit_pred)),
        "prediction_max_mw": float(np.max(submit_pred)),
        "prediction_mean_mw": float(np.mean(submit_pred)),
    }
    with open(out_dir / "stacker_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
    return diag


def run_stacker(
    source_pred_meta: list[dict[str, Any]],
    prepared_manifest: dict[str, Any],
    out_dir: str | Path,
    stacker_cfg: dict[str, Any],
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    comp = next((s for s in prepared_manifest.get("sources", []) if s.get("source") == "competition_openmeteo"), None)
    comp_train = comp.get("train_path") if comp else None
    comp_valid = comp.get("valid_path") if comp else None
    train_path, valid_path, pred_cols = build_stacker_tables(source_pred_meta, out_dir, comp_train, comp_valid)
    diag = train_stacker(train_path, valid_path, out_dir, stacker_cfg, pred_cols)
    diag["pred_cols"] = pred_cols
    return diag
