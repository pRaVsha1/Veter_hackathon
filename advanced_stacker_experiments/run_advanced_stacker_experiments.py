import argparse
import json
import math
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

from sklearn.linear_model import Ridge, HuberRegressor, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False


TIME_COL = "METEOFORECASTHOUR_OPENM_Datetime"
TARGET_COL = "Выработка. Результирующий расчет"
SUBMISSION_COL = "Выработка. Результирующий рассчет"
REPAIR_COL = "Кол-во_ВЭУ_в_ремонте"
FARM_CAPACITY_MW = 90.09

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

REWS_BINS = [-0.01, 3, 5, 6, 7, 8, 9, 10, 11, 13, 18, 25, 40, 100]
PRED_BINS = [-0.01, 10, 25, 45, 65, 80, FARM_CAPACITY_MW + 1]
DISAGREEMENT_BINS = [-0.01, 5, 10, 18, 25, 35, 50, 1000]


def resolve_sister_stack_dir(path_text):
    requested = Path(path_text)
    if requested.exists():
        return requested

    parts = requested.parts
    if len(parts) >= 2 and parts[-2:] == ("data", "sister_stack"):
        nested = Path("sister_stack_stacker_experiment_blocks") / "data" / "sister_stack"
        if nested.exists():
            print(f"Resolved sister_stack_dir from {requested} to {nested}")
            return nested

    raise FileNotFoundError(
        "Cannot find sister_stack_dir. Tried "
        f"{requested} and sister_stack_stacker_experiment_blocks/data/sister_stack."
    )


def nmae_pct(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred) / FARM_CAPACITY_MW * 100.0


def clip_pred(pred):
    return np.clip(np.asarray(pred, dtype=float), 0.0, FARM_CAPACITY_MW)


def resolve_sources(source_text):
    if not source_text:
        return ["competition_openmeteo", "gfs_global", "icon_global", "gem_global"]

    result = []
    for item in source_text.split(","):
        item = item.strip()
        if not item:
            continue
        if item not in SOURCE_ALIASES:
            raise ValueError(f"Unknown source alias: {item}")
        result.append(SOURCE_ALIASES[item])

    result = list(dict.fromkeys(result))
    return result


def find_prediction_col(df, source):
    exact = f"pred_{source}"
    if exact in df.columns:
        return exact

    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    if len(pred_cols) == 1:
        return pred_cols[0]

    candidates = [c for c in pred_cols if source in c]
    if candidates:
        return candidates[0]

    raise ValueError(f"Cannot find prediction column for source={source}. Columns={df.columns.tolist()}")


def find_peak_col(df, source):
    exact = f"peak_add_{source}"
    if exact in df.columns:
        return exact

    peak_cols = [c for c in df.columns if c.startswith("peak_add")]
    candidates = [c for c in peak_cols if source in c]
    if candidates:
        return candidates[0]

    return None


def read_source_predictions(sister_stack_dir, sources):
    base_dir = Path(sister_stack_dir) / "base_predictions"

    train_parts = []
    valid_parts = []

    target = None
    train_time = None
    valid_order = None

    peak_valid = {}
    peak_train = {}

    for source in sources:
        source_dir = base_dir / source
        oof_path = source_dir / "oof.csv"
        valid_path = source_dir / "valid.csv"

        if not oof_path.exists():
            raise FileNotFoundError(f"Missing OOF file: {oof_path}")
        if not valid_path.exists():
            raise FileNotFoundError(f"Missing valid file: {valid_path}")

        oof = pd.read_csv(oof_path)
        valid = pd.read_csv(valid_path)

        if TIME_COL not in oof.columns:
            raise ValueError(f"{oof_path} has no {TIME_COL}")
        if TIME_COL not in valid.columns:
            raise ValueError(f"{valid_path} has no {TIME_COL}")

        oof[TIME_COL] = pd.to_datetime(oof[TIME_COL])
        valid[TIME_COL] = pd.to_datetime(valid[TIME_COL])

        pred_col_oof = find_prediction_col(oof, source)
        pred_col_valid = find_prediction_col(valid, source)

        out_col = f"pred_{source}"

        train_piece = oof[[TIME_COL, pred_col_oof]].rename(columns={pred_col_oof: out_col})
        valid_piece = valid[[TIME_COL, pred_col_valid]].rename(columns={pred_col_valid: out_col})

        if TARGET_COL in oof.columns:
            if target is None:
                target = oof[[TIME_COL, TARGET_COL]].copy()

        train_parts.append(train_piece)
        valid_parts.append(valid_piece)

        peak_col_valid = find_peak_col(valid, source)
        if peak_col_valid:
            peak_valid[source] = valid[[TIME_COL, peak_col_valid]].rename(
                columns={peak_col_valid: f"peak_add_{source}"}
            )

        peak_col_train = find_peak_col(oof, source)
        if peak_col_train:
            peak_train[source] = oof[[TIME_COL, peak_col_train]].rename(
                columns={peak_col_train: f"peak_add_{source}"}
            )

        if train_time is None:
            train_time = oof[[TIME_COL]].copy()
        if valid_order is None:
            valid_order = valid[[TIME_COL]].copy()

    train_df = train_time.copy()
    for part in train_parts:
        train_df = train_df.merge(part, on=TIME_COL, how="left")

    if target is not None:
        train_df = train_df.merge(target, on=TIME_COL, how="left")
    else:
        raise ValueError("Target column not found in OOF files.")

    valid_df = valid_order.copy()
    for part in valid_parts:
        valid_df = valid_df.merge(part, on=TIME_COL, how="left")

    for source, p in peak_valid.items():
        valid_df = valid_df.merge(p, on=TIME_COL, how="left")

    for source, p in peak_train.items():
        train_df = train_df.merge(p, on=TIME_COL, how="left")

    for source in sources:
        c = f"peak_add_{source}"
        if c not in valid_df.columns:
            valid_df[c] = 0.0
        if c not in train_df.columns:
            train_df[c] = 0.0

    pred_cols = [f"pred_{s}" for s in sources]
    train_df = train_df.dropna(subset=pred_cols + [TARGET_COL]).reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)

    return train_df, valid_df, pred_cols


def add_disagreement_features(df, pred_cols):
    out = {}
    values = df[pred_cols].astype(float)

    out["pred_mean"] = values.mean(axis=1)
    out["pred_std"] = values.std(axis=1)
    out["pred_min"] = values.min(axis=1)
    out["pred_max"] = values.max(axis=1)
    out["pred_range"] = out["pred_max"] - out["pred_min"]

    if "pred_competition_openmeteo" in pred_cols:
        comp = values["pred_competition_openmeteo"]
        for col in pred_cols:
            if col == "pred_competition_openmeteo":
                continue
            out[f"{col}_minus_comp"] = values[col] - comp
        out["pred_max_minus_comp"] = out["pred_max"] - comp
        out["comp_minus_pred_min"] = comp - out["pred_min"]

    rank_df = values.rank(axis=1, method="average")
    for col in pred_cols:
        out[f"{col}_rank"] = rank_df[col]

    return pd.DataFrame(out, index=df.index)


def add_legacy_e2_disagreement_features(df, pred_cols):
    out = df.copy()
    values = out[pred_cols].astype(float)
    out["pred_mean"] = values.mean(axis=1)
    out["pred_std"] = values.std(axis=1).fillna(0.0)
    out["pred_min"] = values.min(axis=1)
    out["pred_max"] = values.max(axis=1)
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


def add_calendar_features(df):
    out = df.copy()
    dt = pd.to_datetime(out[TIME_COL])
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


def attach_repair_feature(df, sister_stack_dir, is_train):
    out = df.copy()
    raw = load_prepared_source_raw(sister_stack_dir, "competition_openmeteo", is_train=is_train)
    if raw is None:
        out[REPAIR_COL] = 0.0
        return out

    repair_col = REPAIR_COL if REPAIR_COL in raw.columns else None
    if repair_col is None:
        repair_candidates = [c for c in raw.columns if "ремонте" in c or "СЂРµРјРѕРЅС‚Рµ" in c]
        repair_col = repair_candidates[0] if repair_candidates else None

    if repair_col is None:
        out[REPAIR_COL] = 0.0
        return out

    repair = raw[[TIME_COL, repair_col]].copy()
    if repair_col != REPAIR_COL:
        repair = repair.rename(columns={repair_col: REPAIR_COL})
    out = out.merge(repair, on=TIME_COL, how="left", sort=False)
    out[REPAIR_COL] = pd.to_numeric(out[REPAIR_COL], errors="coerce").fillna(0.0)
    return out


def safe_shift(sorted_df, col, periods):
    shifted = sorted_df[col].shift(-periods if periods < 0 else periods)
    dt = sorted_df[TIME_COL]

    if periods > 0:
        ok = (dt - dt.shift(periods)) == pd.Timedelta(hours=periods)
    else:
        p = abs(periods)
        ok = (dt.shift(-p) - dt) == pd.Timedelta(hours=p)

    return shifted.where(ok)


def safe_legacy_shift(sorted_df, col, steps):
    shifted = sorted_df[col].shift(-steps)
    shifted_time = sorted_df[TIME_COL].shift(-steps)
    dt_hours = (shifted_time - sorted_df[TIME_COL]).dt.total_seconds() / 3600.0
    ok = np.isclose(dt_hours, float(steps), equal_nan=False)
    return shifted.where(ok, np.nan)


def safe_legacy_lag(sorted_df, col, steps):
    shifted = sorted_df[col].shift(steps)
    shifted_time = sorted_df[TIME_COL].shift(steps)
    dt_hours = (sorted_df[TIME_COL] - shifted_time).dt.total_seconds() / 3600.0
    ok = np.isclose(dt_hours, float(steps), equal_nan=False)
    return shifted.where(ok, np.nan)


def shifted_values_by_hours(df, values, hours):
    if hours == 0:
        return np.asarray(values, dtype=float)

    work = df[[TIME_COL]].copy()
    work["_orig_index"] = np.arange(len(work))
    work["_value"] = np.asarray(values, dtype=float)
    work = work.sort_values(TIME_COL).reset_index(drop=True)

    h = int(hours)
    if h > 0:
        shifted = work["_value"].shift(-h)
        shifted_time = work[TIME_COL].shift(-h)
        dt_hours = (shifted_time - work[TIME_COL]).dt.total_seconds() / 3600.0
        ok = np.isclose(dt_hours, float(h), equal_nan=False)
    else:
        p = abs(h)
        shifted = work["_value"].shift(p)
        shifted_time = work[TIME_COL].shift(p)
        dt_hours = (work[TIME_COL] - shifted_time).dt.total_seconds() / 3600.0
        ok = np.isclose(dt_hours, float(p), equal_nan=False)

    work["_shifted"] = shifted.where(ok, np.nan).fillna(work["_value"])
    work = work.sort_values("_orig_index")
    return work["_shifted"].to_numpy(dtype=float)


def shifted_col_by_hours(sorted_df, col, hours):
    if hours == 0:
        return sorted_df[col].astype(float)
    if hours > 0:
        return safe_legacy_shift(sorted_df, col, hours)
    return safe_legacy_lag(sorted_df, col, abs(hours))


def add_legacy_gap_quality_features(work, windows=(3, 5, 7)):
    dt = pd.to_datetime(work[TIME_COL])
    gap_before = (dt - dt.shift(1)).dt.total_seconds() / 3600.0
    gap_after = (dt.shift(-1) - dt).dt.total_seconds() / 3600.0
    segment_break = (gap_before != 1.0).fillna(True)
    segment_id = segment_break.cumsum()
    pos = work.groupby(segment_id, sort=False).cumcount()
    seg_len = work.groupby(segment_id, sort=False)[TIME_COL].transform("size")
    remaining = seg_len - pos - 1

    out = pd.DataFrame(index=work.index)
    out["gap_before_hours_clip24"] = gap_before.fillna(24.0).clip(0.0, 24.0)
    out["gap_after_hours_clip24"] = gap_after.fillna(24.0).clip(0.0, 24.0)
    out["has_prev_hour"] = (gap_before == 1.0).astype(float)
    out["has_next_hour"] = (gap_after == 1.0).astype(float)
    out["is_time_gap_before"] = ((gap_before > 1.0) | gap_before.isna()).astype(float)
    out["is_time_gap_after"] = ((gap_after > 1.0) | gap_after.isna()).astype(float)
    out["segment_age_hours_clip24"] = pos.astype(float).clip(0.0, 24.0)
    out["segment_remaining_hours_clip24"] = remaining.astype(float).clip(0.0, 24.0)
    out["is_segment_edge_6h"] = ((pos < 6) | (remaining < 6)).astype(float)

    for w in windows:
        half = max(1, w // 2)
        out[f"available_past_count_{w}h"] = np.minimum(pos + 1, w).astype(float)
        out[f"available_center_count_{w}h"] = (
            np.minimum(pos, half) + 1 + np.minimum(remaining, half)
        ).astype(float)
    return out


def add_legacy_e2_source_phase_features(df, pred_cols, gap_aware=False, gap_quality=False):
    src = df.copy()
    src["_orig_index"] = np.arange(len(src))
    work = src.sort_values(TIME_COL).reset_index(drop=True)
    if gap_aware:
        dt = pd.to_datetime(work[TIME_COL])
        segment_break = (dt - dt.shift(1)) != pd.Timedelta(hours=1)
        work["_segment_id"] = segment_break.fillna(True).cumsum()
    new_cols = {}
    if gap_quality:
        for col, values in add_legacy_gap_quality_features(work).items():
            new_cols[col] = values

    for col in pred_cols + ["pred_mean", "pred_max", "pred_min"]:
        if col not in work.columns:
            continue

        for k in [1, 2, 3, 4, 6]:
            new_cols[f"{col}_lag{k}h"] = safe_legacy_lag(work, col, k)
            new_cols[f"{col}_lead{k}h"] = safe_legacy_shift(work, col, k)

        new_cols[f"{col}_delta_lag1h"] = work[col] - new_cols[f"{col}_lag1h"]
        new_cols[f"{col}_delta_lead1h"] = new_cols[f"{col}_lead1h"] - work[col]

        for w in [3, 5, 7]:
            if gap_aware:
                grouped = work.groupby("_segment_id", sort=False)[col]
                new_cols[f"{col}_past_max_{w}h"] = grouped.transform(lambda s, ww=w: s.rolling(ww, min_periods=1).max())
                new_cols[f"{col}_past_min_{w}h"] = grouped.transform(lambda s, ww=w: s.rolling(ww, min_periods=1).min())
                new_cols[f"{col}_past_mean_{w}h"] = grouped.transform(lambda s, ww=w: s.rolling(ww, min_periods=1).mean())
                new_cols[f"{col}_centered_max_{w}h"] = grouped.transform(lambda s, ww=w: s.rolling(ww, min_periods=1, center=True).max())
                new_cols[f"{col}_centered_min_{w}h"] = grouped.transform(lambda s, ww=w: s.rolling(ww, min_periods=1, center=True).min())
                new_cols[f"{col}_centered_mean_{w}h"] = grouped.transform(lambda s, ww=w: s.rolling(ww, min_periods=1, center=True).mean())
            else:
                new_cols[f"{col}_past_max_{w}h"] = work[col].rolling(w, min_periods=1).max()
                new_cols[f"{col}_past_min_{w}h"] = work[col].rolling(w, min_periods=1).min()
                new_cols[f"{col}_past_mean_{w}h"] = work[col].rolling(w, min_periods=1).mean()
                new_cols[f"{col}_centered_max_{w}h"] = work[col].rolling(w, min_periods=1, center=True).max()
                new_cols[f"{col}_centered_min_{w}h"] = work[col].rolling(w, min_periods=1, center=True).min()
                new_cols[f"{col}_centered_mean_{w}h"] = work[col].rolling(w, min_periods=1, center=True).mean()

        centered_max_5h = np.maximum(new_cols[f"{col}_centered_max_5h"], 1e-6)
        new_cols[f"{col}_ratio_to_centered_max_5h"] = work[col] / centered_max_5h
        new_cols[f"{col}_minus_centered_max_5h"] = work[col] - new_cols[f"{col}_centered_max_5h"]

    phase_df = pd.DataFrame(new_cols)
    work = pd.concat([work, phase_df], axis=1)
    work = work.sort_values("_orig_index").drop(columns=["_orig_index"]).reset_index(drop=True)
    return work


def add_source_phase_features(df, pred_cols, windows=(3, 5, 9), shifts=(1, 2, 3, 6)):
    work = df[[TIME_COL] + pred_cols].copy()
    work["_orig_index"] = np.arange(len(work))
    work = work.sort_values(TIME_COL).reset_index(drop=True)

    features = {}

    for col in pred_cols:
        s = work[col].astype(float)

        for k in shifts:
            features[f"{col}_lag{k}h"] = safe_shift(work, col, k)
            features[f"{col}_lead{k}h"] = safe_shift(work, col, -k)

        features[f"{col}_delta_lag1h"] = s - features[f"{col}_lag1h"]
        features[f"{col}_delta_lead1h"] = features[f"{col}_lead1h"] - s

        for w in windows:
            pieces = []
            for k in range(-(w // 2), w // 2 + 1):
                if k == 0:
                    pieces.append(s)
                elif k < 0:
                    pieces.append(safe_shift(work, col, k))
                else:
                    pieces.append(safe_shift(work, col, k))
            arr = pd.concat(pieces, axis=1)

            max_v = arr.max(axis=1)
            min_v = arr.min(axis=1)
            mean_v = arr.mean(axis=1)

            features[f"{col}_centered_max_{w}h"] = max_v
            features[f"{col}_centered_min_{w}h"] = min_v
            features[f"{col}_centered_mean_{w}h"] = mean_v
            features[f"{col}_to_centered_max_{w}h"] = s / max_v.replace(0, np.nan)
            features[f"{col}_centered_range_{w}h"] = max_v - min_v

            # position of nearest max inside the centered window
            offsets = list(range(-(w // 2), w // 2 + 1))
            arr_np = arr.to_numpy(dtype=float)
            all_nan = np.all(np.isnan(arr_np), axis=1)
            safe_arr = np.where(np.isnan(arr_np), -np.inf, arr_np)
            argmax_pos = np.argmax(safe_arr, axis=1)
            hour_to_max = np.array([offsets[i] for i in argmax_pos], dtype=float)
            hour_to_max[all_nan] = np.nan

            features[f"{col}_hours_to_centered_max_{w}h"] = hour_to_max
            features[f"{col}_is_near_centered_max_{w}h"] = (np.abs(hour_to_max) <= 1).astype(float)

    feat_df = pd.DataFrame(features)
    feat_df["_orig_index"] = work["_orig_index"].values
    feat_df = feat_df.sort_values("_orig_index").drop(columns=["_orig_index"]).reset_index(drop=True)
    return feat_df


def load_prepared_source_raw(sister_stack_dir, source, is_train):
    split = "train.csv" if is_train else "valid.csv"
    path = Path(sister_stack_dir) / "prepared" / source / split
    if not path.exists():
        return None

    df = pd.read_csv(path)
    if TIME_COL not in df.columns:
        return None
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    return df


def calc_alpha(v_low, h_low, v_high, h_high):
    v_low = pd.to_numeric(v_low, errors="coerce")
    v_high = pd.to_numeric(v_high, errors="coerce")
    alpha = pd.Series(np.nan, index=v_low.index, dtype=float)
    mask = (v_low > 0) & (v_high > 0)
    alpha.loc[mask] = np.log(v_high.loc[mask] / v_low.loc[mask]) / np.log(h_high / h_low)
    return alpha


def estimate_rews_from_raw(df):
    required = ["wind_speed_80m", "wind_speed_120m"]
    for c in required:
        if c not in df.columns:
            return None

    v80 = pd.to_numeric(df["wind_speed_80m"], errors="coerce")
    v120 = pd.to_numeric(df["wind_speed_120m"], errors="coerce")
    alpha = calc_alpha(v80, 80.0, v120, 120.0).clip(-0.5, 1.0).fillna(0.14)

    # Simple rotor equivalent proxy over 18..150m. Not full exp25 implementation,
    # but good enough for defining stacker regimes.
    heights = np.linspace(18.0, 150.0, 17)
    vals = []
    for h in heights:
        vh = v80 * (h / 80.0) ** alpha
        vals.append(vh.clip(lower=0) ** 3)
    rews = (pd.concat(vals, axis=1).mean(axis=1)) ** (1 / 3)
    return rews


def load_average_rews(sister_stack_dir, sources, is_train):
    parts = []
    for source in sources:
        raw = load_prepared_source_raw(sister_stack_dir, source, is_train=is_train)
        if raw is None:
            continue

        rews = estimate_rews_from_raw(raw)
        if rews is None:
            continue

        parts.append(pd.DataFrame({TIME_COL: raw[TIME_COL], f"rews_{source}": rews}))

    if not parts:
        return None

    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p, on=TIME_COL, how="outer")

    rews_cols = [c for c in merged.columns if c.startswith("rews_")]
    merged["rews_mean"] = merged[rews_cols].mean(axis=1)
    return merged[[TIME_COL, "rews_mean"]]


def numeric_feature_columns(df):
    excluded = {TIME_COL, TARGET_COL}
    return [
        c for c in df.columns
        if c not in excluded
        and not c.startswith("_")
        and not c.startswith("peak_add_")
        and not c.startswith("final_pred_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def legacy_e2_feature_order(pred_cols):
    cols = list(pred_cols)
    cols += ["pred_mean", "pred_std", "pred_min", "pred_max", "pred_range"]
    cols += [REPAIR_COL, "hour_sin", "hour_cos", "month_sin", "month_cos", "doy_sin", "doy_cos"]

    comp = "pred_competition_openmeteo"
    for col in pred_cols:
        if col != comp:
            cols.append(f"{col}_minus_competition")
    cols += ["pred_max_minus_competition", "competition_minus_pred_min"]

    for col in pred_cols + ["pred_mean", "pred_max", "pred_min"]:
        for k in [1, 2, 3, 4, 6]:
            cols.append(f"{col}_lag{k}h")
            cols.append(f"{col}_lead{k}h")
        cols.append(f"{col}_delta_lag1h")
        cols.append(f"{col}_delta_lead1h")
        for w in [3, 5, 7]:
            cols.append(f"{col}_past_max_{w}h")
            cols.append(f"{col}_past_min_{w}h")
            cols.append(f"{col}_past_mean_{w}h")
            cols.append(f"{col}_centered_max_{w}h")
            cols.append(f"{col}_centered_min_{w}h")
            cols.append(f"{col}_centered_mean_{w}h")
        cols.append(f"{col}_ratio_to_centered_max_5h")
        cols.append(f"{col}_minus_centered_max_5h")

    return cols


def make_legacy_e2_feature_frame(df, pred_cols, sister_stack_dir, is_train, gap_aware_phase=False, gap_quality=False):
    work = add_legacy_e2_disagreement_features(df, pred_cols)
    work = attach_repair_feature(work, sister_stack_dir, is_train=is_train)
    work = add_calendar_features(work)
    work = add_legacy_e2_source_phase_features(
        work,
        pred_cols,
        gap_aware=gap_aware_phase,
        gap_quality=gap_quality,
    )
    numeric_cols = numeric_feature_columns(work)
    preferred_cols = [c for c in legacy_e2_feature_order(pred_cols) if c in numeric_cols]
    extra_cols = [c for c in numeric_cols if c not in preferred_cols]
    X = work[preferred_cols + extra_cols].reset_index(drop=True)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


def make_phase_candidate_feature_frame(
    df,
    pred_cols,
    sister_stack_dir,
    is_train,
    shifts=(-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6),
):
    src = add_legacy_e2_disagreement_features(df, pred_cols)
    src = attach_repair_feature(src, sister_stack_dir, is_train=is_train)
    src = add_calendar_features(src)
    src["_orig_index"] = np.arange(len(src))
    work = src.sort_values(TIME_COL).reset_index(drop=True)

    features = {}
    for h in shifts:
        suffix = f"m{abs(h):02d}" if h < 0 else f"p{h:02d}"
        shifted_cols = []
        for col in pred_cols:
            out_col = f"{col}_shift_{suffix}h"
            features[out_col] = shifted_col_by_hours(work, col, h)
            shifted_cols.append(out_col)

        shifted_df = pd.DataFrame({c: features[c] for c in shifted_cols})
        features[f"shift_{suffix}h_mean"] = shifted_df.mean(axis=1)
        features[f"shift_{suffix}h_std"] = shifted_df.std(axis=1).fillna(0.0)
        features[f"shift_{suffix}h_min"] = shifted_df.min(axis=1)
        features[f"shift_{suffix}h_max"] = shifted_df.max(axis=1)
        features[f"shift_{suffix}h_range"] = features[f"shift_{suffix}h_max"] - features[f"shift_{suffix}h_min"]
        if "pred_competition_openmeteo_shift_" + suffix + "h" in shifted_df.columns:
            comp = shifted_df["pred_competition_openmeteo_shift_" + suffix + "h"]
            features[f"shift_{suffix}h_max_minus_comp"] = features[f"shift_{suffix}h_max"] - comp
            features[f"shift_{suffix}h_comp_minus_min"] = comp - features[f"shift_{suffix}h_min"]

    candidate_df = pd.DataFrame(features)
    work = pd.concat([work, candidate_df], axis=1)
    work = work.sort_values("_orig_index").drop(columns=["_orig_index"]).reset_index(drop=True)
    X = work[numeric_feature_columns(work)].reset_index(drop=True)
    return X.replace([np.inf, -np.inf], np.nan)


def normalize_direction_degrees(values):
    direction = pd.to_numeric(values, errors="coerce")
    q99 = direction.quantile(0.99)
    if pd.isna(q99):
        return direction
    if q99 <= 1.0:
        direction = direction * 1000.0
    elif q99 > 360.0:
        direction = direction / 1000.0
    return direction % 360.0


def add_wind_direction_sincos(raw, normalize=False, sectors=False):
    out = raw.copy()
    for col in list(out.columns):
        if "wind_direction" not in col:
            continue
        if col.endswith("_was_nan_raw"):
            continue
        direction = normalize_direction_degrees(out[col]) if normalize else pd.to_numeric(out[col], errors="coerce")
        angle = np.deg2rad(direction)
        suffix = "_fixed" if normalize else ""
        if normalize:
            out[f"{col}_deg"] = direction
        out[f"{col}{suffix}_sin"] = np.sin(angle)
        out[f"{col}{suffix}_cos"] = np.cos(angle)
        if sectors and normalize:
            out[f"{col}_sector_16"] = np.floor(direction / 22.5).clip(0, 15)
    return out


def add_extended_source_disagreement_features(base, pred_cols, base_pred=None):
    out = base.copy()
    values = out[pred_cols].astype(float)
    out["source_pred_median"] = values.median(axis=1)
    out["source_pred_q25"] = values.quantile(0.25, axis=1)
    out["source_pred_q75"] = values.quantile(0.75, axis=1)
    out["source_pred_iqr"] = out["source_pred_q75"] - out["source_pred_q25"]
    sorted_vals = np.sort(values.to_numpy(dtype=float), axis=1)
    out["source_pred_top1"] = sorted_vals[:, -1]
    out["source_pred_top2"] = sorted_vals[:, -2] if sorted_vals.shape[1] >= 2 else sorted_vals[:, -1]
    out["source_pred_top1_minus_top2"] = out["source_pred_top1"] - out["source_pred_top2"]
    out["source_argmax_idx"] = np.argmax(values.to_numpy(dtype=float), axis=1)
    out["source_argmin_idx"] = np.argmin(values.to_numpy(dtype=float), axis=1)
    if base_pred is not None:
        bp = np.asarray(base_pred, dtype=float)
        out["max_source_minus_base_pred"] = out["pred_max"] - bp
        out["base_pred_minus_min_source"] = bp - out["pred_min"]
        out["source_mean_minus_base_pred"] = out["pred_mean"] - bp
    return out


def add_calendar_regime_features(base):
    out = base.copy()
    dt = pd.to_datetime(out[TIME_COL])
    hour = dt.dt.hour.astype(int)
    month = dt.dt.month.astype(int)
    out["is_apr_may"] = month.isin([4, 5]).astype(float)
    out["is_night_0_5"] = hour.isin([0, 1, 2, 3, 4, 5]).astype(float)
    out["is_evening_21_23"] = hour.isin([21, 22, 23]).astype(float)
    out["is_apr_may_night_evening"] = (
        (out["is_apr_may"] > 0) & ((out["is_night_0_5"] > 0) | (out["is_evening_21_23"] > 0))
    ).astype(float)
    out["hour_group"] = np.select(
        [hour.isin([0, 1, 2, 3, 4, 5]), hour.isin([6, 7, 8, 9, 10, 11]), hour.isin([12, 13, 14, 15, 16, 17]), hour.isin([18, 19, 20, 21, 22, 23])],
        [0, 1, 2, 3],
        default=0,
    )
    out["season_group"] = np.select(
        [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8]), month.isin([9, 10, 11])],
        [0, 1, 2, 3],
        default=0,
    )
    return out


def add_gap_features(base):
    out = base.copy()
    work = out[[TIME_COL]].copy()
    work["_orig_index"] = np.arange(len(work))
    work = work.sort_values(TIME_COL).reset_index(drop=True)
    dt = pd.to_datetime(work[TIME_COL])
    gap_before = (dt - dt.shift(1)).dt.total_seconds() / 3600.0
    gap_after = (dt.shift(-1) - dt).dt.total_seconds() / 3600.0
    work["gap_before_hours"] = gap_before.fillna(1.0)
    work["gap_after_hours"] = gap_after.fillna(1.0)
    work["is_time_gap_before"] = (work["gap_before_hours"] > 1.01).astype(float)
    work["is_time_gap_after"] = (work["gap_after_hours"] > 1.01).astype(float)
    work["is_near_gap_6h"] = ((work["gap_before_hours"] > 6.01) | (work["gap_after_hours"] > 6.01)).astype(float)
    work["is_near_gap_24h"] = ((work["gap_before_hours"] > 24.01) | (work["gap_after_hours"] > 24.01)).astype(float)
    work = work.sort_values("_orig_index").drop(columns=["_orig_index", TIME_COL]).reset_index(drop=True)
    return pd.concat([out.reset_index(drop=True), work], axis=1)


def add_repair_availability_features(base, sister_stack_dir, is_train):
    out = attach_repair_feature(base, sister_stack_dir, is_train=is_train)
    repair = pd.to_numeric(out[REPAIR_COL], errors="coerce")
    out["repair_count_raw"] = repair
    out["is_repair_count_missing"] = repair.isna().astype(float)
    repair = repair.fillna(repair.median() if repair.notna().any() else 0.0)
    repair_clipped = repair.clip(0, 26)
    out["repair_count_clipped_0_26"] = repair_clipped
    out["active_turbines"] = 26.0 - repair_clipped
    out["repair_fraction"] = repair_clipped / 26.0
    out["available_capacity_mw"] = out["active_turbines"] * (FARM_CAPACITY_MW / 26.0)
    out["is_repair_count_high"] = (repair_clipped >= 5).astype(float)
    return out


def make_raw_weather_feature_frame(df, pred_cols, sources, sister_stack_dir, is_train, base_pred=None, feature_options=None):
    feature_options = feature_options or {}
    base = add_legacy_e2_disagreement_features(df, pred_cols)
    base = add_calendar_features(base)
    if feature_options.get("disagreement_pack"):
        base = add_extended_source_disagreement_features(base, pred_cols, base_pred=base_pred)
    if feature_options.get("calendar_pack"):
        base = add_calendar_regime_features(base)
    if feature_options.get("gap_flags"):
        base = add_gap_features(base)
    if feature_options.get("repair_availability"):
        base = add_repair_availability_features(base, sister_stack_dir, is_train=is_train)
    if base_pred is not None:
        base["base_prediction_mw"] = np.asarray(base_pred, dtype=float)

    parts = [base[[TIME_COL] + numeric_feature_columns(base)].copy()]
    common_by_name = {}

    for source in sources:
        raw = load_prepared_source_raw(sister_stack_dir, source, is_train=is_train)
        if raw is None:
            continue
        if feature_options.get("rews_pack"):
            rews = estimate_rews_from_raw(raw)
            if rews is not None:
                raw["rews_estimate"] = rews
        raw = add_wind_direction_sincos(
            raw,
            normalize=bool(feature_options.get("direction_schema_fix")),
            sectors=bool(feature_options.get("direction_sector")),
        )
        excluded = {TIME_COL, TARGET_COL}
        num_cols = [
            c for c in raw.columns
            if c not in excluded and pd.api.types.is_numeric_dtype(raw[c])
        ]
        keep = raw[[TIME_COL] + num_cols].copy()
        for col in num_cols:
            common_by_name.setdefault(col, []).append((source, keep[[TIME_COL, col]].copy()))
        keep = keep.rename(columns={c: f"raw_{source}__{c}" for c in num_cols})
        parts.append(keep)

    merged = parts[0]
    for part in parts[1:]:
        merged = merged.merge(part, on=TIME_COL, how="left", sort=False)

    aggregate_cols = {}
    for col, source_frames in common_by_name.items():
        if len(source_frames) < 2:
            continue
        tmp = df[[TIME_COL]].copy()
        value_cols = []
        for source, frame in source_frames:
            cname = f"{source}__{col}"
            value_cols.append(cname)
            tmp = tmp.merge(frame.rename(columns={col: cname}), on=TIME_COL, how="left", sort=False)
        vals = tmp[value_cols].apply(pd.to_numeric, errors="coerce")
        aggregate_cols[f"raw_all__{col}_mean"] = vals.mean(axis=1)
        aggregate_cols[f"raw_all__{col}_std"] = vals.std(axis=1).fillna(0.0)
        aggregate_cols[f"raw_all__{col}_min"] = vals.min(axis=1)
        aggregate_cols[f"raw_all__{col}_max"] = vals.max(axis=1)
        aggregate_cols[f"raw_all__{col}_range"] = aggregate_cols[f"raw_all__{col}_max"] - aggregate_cols[f"raw_all__{col}_min"]

    if aggregate_cols:
        merged = pd.concat([merged, pd.DataFrame(aggregate_cols)], axis=1)

    X = merged[numeric_feature_columns(merged)].reset_index(drop=True)
    return X.replace([np.inf, -np.inf], np.nan)


def make_base_feature_frame(
    df,
    pred_cols,
    use_disagreement=False,
    use_phase=False,
    feature_set="current",
    sister_stack_dir=None,
    is_train=True,
):
    if feature_set == "legacy_e2":
        return make_legacy_e2_feature_frame(df, pred_cols, sister_stack_dir, is_train=is_train)
    if feature_set == "legacy_e2_gap_aware":
        return make_legacy_e2_feature_frame(
            df,
            pred_cols,
            sister_stack_dir,
            is_train=is_train,
            gap_aware_phase=True,
        )
    if feature_set == "legacy_e2_gap_quality":
        return make_legacy_e2_feature_frame(
            df,
            pred_cols,
            sister_stack_dir,
            is_train=is_train,
            gap_aware_phase=True,
            gap_quality=True,
        )
    if feature_set == "phase_candidates":
        return make_phase_candidate_feature_frame(df, pred_cols, sister_stack_dir, is_train=is_train)

    parts = [df[pred_cols].reset_index(drop=True)]

    if use_disagreement:
        parts.append(add_disagreement_features(df, pred_cols).reset_index(drop=True))

    if use_phase:
        parts.append(add_source_phase_features(df, pred_cols).reset_index(drop=True))

    X = pd.concat(parts, axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X


def safe_bin_codes(values, bins):
    codes = pd.cut(pd.to_numeric(values, errors="coerce"), bins=bins, labels=False, include_lowest=True)
    return pd.Series(codes, index=getattr(values, "index", None)).astype("float").fillna(-1).astype(int)


def first_existing_col(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def add_raw_weather_context(ctx, sister_stack_dir, sources, is_train):
    out = ctx.copy()
    raw_parts = []
    core_weather_cols = [
        "wind_speed_10m",
        "wind_speed_80m",
        "wind_speed_120m",
        "wind_speed_180m",
        "wind_gusts_10m",
        "temperature_2m",
        "surface_pressure",
        "pressure_msl",
        "relative_humidity_2m",
    ]
    direction_cols = ["wind_direction_10m", "wind_direction_80m", "wind_direction_120m", "wind_direction_180m"]

    for source in sources:
        raw = load_prepared_source_raw(sister_stack_dir, source, is_train=is_train)
        if raw is None:
            continue

        keep = pd.DataFrame({TIME_COL: raw[TIME_COL]})
        rews = estimate_rews_from_raw(raw)
        if rews is not None:
            keep[f"rews__{source}"] = rews

        for col in core_weather_cols:
            if col in raw.columns:
                keep[f"{col}__{source}"] = pd.to_numeric(raw[col], errors="coerce")

        dir_col = first_existing_col(raw, direction_cols)
        if dir_col is not None:
            direction = normalize_direction_degrees(raw[dir_col])
            keep[f"wind_direction_deg__{source}"] = direction
            keep[f"wind_direction_sin__{source}"] = np.sin(np.deg2rad(direction))
            keep[f"wind_direction_cos__{source}"] = np.cos(np.deg2rad(direction))

        raw_parts.append(keep)

    for part in raw_parts:
        out = out.merge(part, on=TIME_COL, how="left", sort=False)

    aggregate_bases = [
        "rews",
        *core_weather_cols,
        "wind_direction_sin",
        "wind_direction_cos",
        "wind_direction_deg",
    ]
    for base in aggregate_bases:
        cols = [c for c in out.columns if c.startswith(f"{base}__")]
        if not cols:
            continue
        vals = out[cols].apply(pd.to_numeric, errors="coerce")
        out[f"{base}_mean"] = vals.mean(axis=1)
        out[f"{base}_std"] = vals.std(axis=1).fillna(0.0)
        out[f"{base}_min"] = vals.min(axis=1)
        out[f"{base}_max"] = vals.max(axis=1)
        out[f"{base}_range"] = out[f"{base}_max"] - out[f"{base}_min"]

    if "wind_direction_deg_mean" in out.columns:
        out["direction_sector_16"] = safe_bin_codes(out["wind_direction_deg_mean"] % 360.0, list(np.linspace(0, 360, 17)))
        out["is_direction_112_135"] = (
            (out["wind_direction_deg_mean"] >= 112.0) & (out["wind_direction_deg_mean"] <= 135.0)
        ).astype(float)
    else:
        out["direction_sector_16"] = -1
        out["is_direction_112_135"] = 0.0

    return out


def make_experiment_context(df, pred_cols, sources, sister_stack_dir, is_train, pred=None):
    ctx = df[[TIME_COL] + pred_cols].copy()
    values = ctx[pred_cols].astype(float)
    ctx["source_pred_mean"] = values.mean(axis=1)
    ctx["source_pred_std"] = values.std(axis=1).fillna(0.0)
    ctx["source_pred_min"] = values.min(axis=1)
    ctx["source_pred_max"] = values.max(axis=1)
    ctx["source_pred_range"] = ctx["source_pred_max"] - ctx["source_pred_min"]
    ctx["source_pred_median"] = values.median(axis=1)
    ctx["source_pred_q25"] = values.quantile(0.25, axis=1)
    ctx["source_pred_q75"] = values.quantile(0.75, axis=1)
    ctx["source_pred_iqr"] = ctx["source_pred_q75"] - ctx["source_pred_q25"]
    sorted_vals = np.sort(values.to_numpy(dtype=float), axis=1)
    ctx["source_pred_top1"] = sorted_vals[:, -1]
    ctx["source_pred_top2"] = sorted_vals[:, -2] if sorted_vals.shape[1] >= 2 else sorted_vals[:, -1]
    ctx["source_pred_top1_minus_top2"] = ctx["source_pred_top1"] - ctx["source_pred_top2"]
    ctx["source_argmax_idx"] = np.argmax(values.to_numpy(dtype=float), axis=1)
    ctx["source_argmin_idx"] = np.argmin(values.to_numpy(dtype=float), axis=1)

    if pred is not None:
        current = np.asarray(pred, dtype=float)
        ctx["current_pred_mw"] = current
        ctx["max_source_minus_current_pred"] = ctx["source_pred_max"] - current
        ctx["current_pred_minus_min_source"] = current - ctx["source_pred_min"]
    else:
        ctx["current_pred_mw"] = ctx["source_pred_mean"]
        ctx["max_source_minus_current_pred"] = ctx["source_pred_max"] - ctx["current_pred_mw"]
        ctx["current_pred_minus_min_source"] = ctx["current_pred_mw"] - ctx["source_pred_min"]

    dt = pd.to_datetime(ctx[TIME_COL])
    ctx["hour"] = dt.dt.hour.astype(int)
    ctx["month"] = dt.dt.month.astype(int)
    ctx["dayofyear"] = dt.dt.dayofyear.astype(int)
    ctx["is_q1_like"] = ctx["month"].isin([1, 2, 3]).astype(float)
    ctx["is_may_like"] = (ctx["month"] == 5).astype(float)
    ctx = add_calendar_features(ctx)
    ctx = add_calendar_regime_features(ctx)
    ctx = add_gap_features(ctx)
    ctx = add_repair_availability_features(ctx, sister_stack_dir, is_train=is_train)
    ctx = add_raw_weather_context(ctx, sister_stack_dir, sources, is_train=is_train)

    if "rews_mean" not in ctx.columns:
        ctx["rews_mean"] = np.nan
        ctx["rews_std"] = np.nan
        ctx["rews_range"] = np.nan

    ctx["source_disagreement_bin"] = safe_bin_codes(ctx["source_pred_range"], DISAGREEMENT_BINS)
    ctx["pred_bin"] = safe_bin_codes(ctx["current_pred_mw"], PRED_BINS)
    ctx["rews_bin"] = safe_bin_codes(ctx["rews_mean"], REWS_BINS)
    ctx["source_rews_disagreement_bin"] = safe_bin_codes(ctx.get("rews_range", pd.Series(np.nan, index=ctx.index)), [0, 0.5, 1, 2, 4, 8, 100])
    ctx["is_ramp_zone_5_12"] = ((ctx["rews_mean"] >= 5.0) & (ctx["rews_mean"] <= 12.0)).astype(float)
    ctx["is_core_ramp_7_10"] = ((ctx["rews_mean"] >= 7.0) & (ctx["rews_mean"] <= 10.0)).astype(float)
    ctx["is_high_wind_13_plus"] = ((ctx["rews_mean"] >= 13.0) | (ctx.get("wind_speed_120m_mean", 0) >= 13.0)).astype(float)
    ctx["is_high_wind_18_plus"] = ((ctx["rews_mean"] >= 18.0) | (ctx.get("wind_speed_120m_mean", 0) >= 18.0)).astype(float)
    ctx["high_wind_agreement"] = (
        ((ctx["source_pred_mean"] >= 45.0) & (ctx["source_pred_std"] <= 10.0))
        | (ctx["is_high_wind_18_plus"] > 0)
    ).astype(float)
    ctx["is_high_wind_low_output_candidate"] = (
        (ctx["high_wind_agreement"] > 0) & (ctx["current_pred_mw"] <= 25.0)
    ).astype(float)
    return ctx.replace([np.inf, -np.inf], np.nan)


def make_residual_sample_weight(df, pred_cols, sources, sister_stack_dir, is_train, base_pred, weight_spec):
    if not weight_spec:
        return None, None
    ctx = make_experiment_context(df, pred_cols, sources, sister_stack_dir, is_train=is_train, pred=base_pred)
    w = np.ones(len(ctx), dtype=float)
    components = {}

    for gate_name, add_weight in [
        ("ramp_5_12", float(weight_spec.get("ramp_5_12", 0.0))),
        ("core_ramp_7_10", float(weight_spec.get("core_ramp_7_10", 0.0))),
        ("disagreement_18_35", float(weight_spec.get("disagreement_18_35", 0.0))),
        ("apr_may_night_evening", float(weight_spec.get("apr_may_night_evening", 0.0))),
        ("high_wind", float(weight_spec.get("high_wind", 0.0))),
    ]:
        if add_weight == 0.0:
            continue
        mask = gate_mask(ctx, gate_name).to_numpy(dtype=bool)
        w[mask] += add_weight
        components[gate_name] = {"add_weight": add_weight, "rows": int(mask.sum())}

    max_weight = float(weight_spec.get("max_weight", 3.0))
    w = np.clip(w, 0.05, max_weight)
    if weight_spec.get("normalize_mean", True):
        w = w / max(float(np.mean(w)), 1e-12)

    info = {
        "enabled": True,
        "components": components,
        "min": float(np.min(w)),
        "max": float(np.max(w)),
        "mean": float(np.mean(w)),
        "std": float(np.std(w)),
    }
    return w, info


def make_high_wind_residual_taper(df, pred_cols, sources, sister_stack_dir, is_train, base_pred, taper_spec):
    if not taper_spec:
        return None, None

    ctx = make_experiment_context(df, pred_cols, sources, sister_stack_dir, is_train=is_train, pred=base_pred)
    wind_col = taper_spec.get("wind_col", "rews_mean")
    if wind_col not in ctx.columns:
        raise ValueError(f"Cannot apply residual_taper: context has no {wind_col}")

    start = float(taper_spec.get("start", 12.0))
    end = float(taper_spec.get("end", 18.0))
    if end <= start:
        raise ValueError("residual_taper end must be greater than start")

    wind = pd.to_numeric(ctx[wind_col], errors="coerce")
    raw_gate = ((end - wind) / (end - start)).clip(0.0, 1.0)
    raw_gate = raw_gate.fillna(1.0)
    power = float(taper_spec.get("power", 1.0))
    floor = float(taper_spec.get("floor", 0.0))
    gate = floor + (1.0 - floor) * np.power(raw_gate.to_numpy(dtype=float), power)
    gate = np.clip(gate, 0.0, 1.0)

    info = {
        "enabled": True,
        "wind_col": wind_col,
        "start": start,
        "end": end,
        "power": power,
        "floor": floor,
        "mean_gate": float(np.mean(gate)),
        "min_gate": float(np.min(gate)),
        "share_partially_tapered": float(np.mean((gate > floor + 1e-9) & (gate < 1.0 - 1e-9))),
        "share_floor": float(np.mean(gate <= floor + 1e-9)),
        "rows_above_start": int((wind >= start).sum()),
        "rows_above_end": int((wind >= end).sum()),
    }
    return gate, info


def make_train_fit_mask(df, filter_spec):
    if not filter_spec:
        return np.ones(len(df), dtype=bool), None

    threshold = float(filter_spec.get("gap_threshold_hours", 6.0))
    window = float(filter_spec.get("exclude_window_hours", 24.0))
    drop_adjacent_only = bool(filter_spec.get("drop_adjacent_only", False))

    work = df[[TIME_COL]].copy()
    work["_orig_index"] = np.arange(len(work))
    work = work.sort_values(TIME_COL).reset_index(drop=True)
    dt = pd.to_datetime(work[TIME_COL])
    gap_before = (dt - dt.shift(1)).dt.total_seconds() / 3600.0
    large_gap_idx = np.where(gap_before.to_numpy(dtype=float) > threshold)[0]
    keep = np.ones(len(work), dtype=bool)
    boundaries = []

    for idx in large_gap_idx:
        after_time = dt.iloc[idx]
        before_time = dt.iloc[idx - 1]
        boundaries.append(
            {
                "before": str(before_time),
                "after": str(after_time),
                "gap_hours": float(gap_before.iloc[idx]),
            }
        )
        if drop_adjacent_only:
            keep[idx] = False
            keep[idx - 1] = False
        else:
            near_before = (dt - before_time).abs().dt.total_seconds() / 3600.0 <= window
            near_after = (dt - after_time).abs().dt.total_seconds() / 3600.0 <= window
            keep = keep & ~(near_before.to_numpy(dtype=bool) | near_after.to_numpy(dtype=bool))

    work["_keep"] = keep
    work = work.sort_values("_orig_index")
    mask = work["_keep"].to_numpy(dtype=bool)
    info = {
        "enabled": True,
        "gap_threshold_hours": threshold,
        "exclude_window_hours": window,
        "drop_adjacent_only": drop_adjacent_only,
        "n_large_gaps": int(len(large_gap_idx)),
        "dropped_rows": int((~mask).sum()),
        "kept_rows": int(mask.sum()),
        "boundaries": boundaries,
    }
    return mask, info


def postprocess_feature_frame(ctx):
    excluded = {TIME_COL, TARGET_COL}
    cols = [
        c for c in ctx.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(ctx[c])
    ]
    X = ctx[cols].copy().replace([np.inf, -np.inf], np.nan)
    med = X.median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.fillna(med)


def gate_mask(ctx, gate_name):
    gate_name = gate_name or "all"
    if gate_name == "all":
        return pd.Series(True, index=ctx.index)
    if gate_name == "ramp_5_12":
        return ctx["is_ramp_zone_5_12"] > 0
    if gate_name == "core_ramp_7_10":
        return ctx["is_core_ramp_7_10"] > 0
    if gate_name == "disagreement_18_35":
        return (ctx["source_pred_range"] >= 18.0) & (ctx["source_pred_range"] <= 35.0)
    if gate_name == "disagreement_15_42":
        return (ctx["source_pred_range"] >= 15.0) & (ctx["source_pred_range"] <= 42.0)
    if gate_name == "apr_may_night_evening":
        return ctx["is_apr_may_night_evening"] > 0
    if gate_name == "high_wind":
        return ctx["is_high_wind_18_plus"] > 0
    if gate_name == "near_gap":
        return (ctx["is_near_gap_6h"] > 0) | (ctx["is_near_gap_24h"] > 0)
    if gate_name == "direction_112_135":
        return ctx.get("is_direction_112_135", pd.Series(False, index=ctx.index)) > 0
    raise ValueError(f"Unknown gate: {gate_name}")


def fit_small_histgbm_regressor(X, y, params, auto_iterations=True):
    y_arr = np.asarray(y, dtype=float)
    max_iter = int(params.get("max_iter", 120))
    base_params = dict(
        loss="absolute_error",
        learning_rate=float(params.get("learning_rate", 0.03)),
        max_leaf_nodes=int(params.get("max_leaf_nodes", 9)),
        min_samples_leaf=int(params.get("min_samples_leaf", 160)),
        l2_regularization=float(params.get("l2_regularization", 0.25)),
        random_state=int(params.get("random_state", 42)),
    )
    selected_iter = max_iter
    selection = {
        "enabled": bool(auto_iterations),
        "model_family": "small_HistGradientBoostingRegressor",
        "max_iterations": max_iter,
        "selected_iterations": selected_iter,
    }
    if auto_iterations:
        tr_idx, va_idx = auto_eval_split(len(X), min_train=700, min_eval=250)
        if tr_idx is None:
            selection["status"] = "skipped_small_dataset"
        else:
            selector = HistGradientBoostingRegressor(
                **base_params,
                max_iter=max_iter,
                early_stopping=True,
                n_iter_no_change=15,
                tol=1e-7,
            )
            selector.fit(take_rows(X, tr_idx), y_arr[tr_idx], X_val=take_rows(X, va_idx), y_val=y_arr[va_idx])
            selected_iter = selected_iteration_count(selector, max_iter, min_iterations=30)
            selection.update(
                {
                    "status": "selected",
                    "train_rows": int(len(tr_idx)),
                    "eval_rows": int(len(va_idx)),
                    "selected_iterations": int(selected_iter),
                    "probe_n_iter": int(getattr(selector, "n_iter_", selected_iter)),
                }
            )

    model = HistGradientBoostingRegressor(
        **base_params,
        max_iter=selected_iter,
        early_stopping=False,
    )
    model.fit(X, y_arr)
    return attach_iteration_meta(model, selection)


def align_feature_frames(X_train, X_valid):
    X_valid = X_valid.reindex(columns=X_train.columns)
    med = X_train.median(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X_train.fillna(med), X_valid.fillna(med)


def lookup_table_correction(ctx, table, group_cols):
    tmp = ctx[group_cols].copy()
    tmp["_row_id"] = np.arange(len(tmp))
    out = tmp.merge(table, on=group_cols, how="left", sort=False)
    out = out.sort_values("_row_id")
    return out["cell_correction"].fillna(0.0).to_numpy(dtype=float)


def fit_apply_table_correction(train_ctx, valid_ctx, residual, module):
    group_cols = module.get("group_cols", ["rews_bin", "source_disagreement_bin", "pred_bin"])
    alpha = float(module.get("alpha", 0.5))
    cap = float(module.get("cap", 5.0))
    shrink_k = float(module.get("shrink_k", 100.0))
    min_rows = int(module.get("min_rows", 50))
    train_gate = gate_mask(train_ctx, module.get("train_gate", "all"))
    valid_gate = gate_mask(valid_ctx, module.get("valid_gate", module.get("train_gate", "all")))
    exclude_gate = module.get("exclude_gate")
    if exclude_gate:
        train_gate = train_gate & ~gate_mask(train_ctx, exclude_gate)

    work = train_ctx[group_cols].copy()
    for col in group_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(-1).astype(int)
    work["residual"] = np.asarray(residual, dtype=float)
    work = work.loc[train_gate.values & np.isfinite(work["residual"].values)].copy()

    if work.empty:
        zero_train = np.zeros(len(train_ctx))
        zero_valid = np.zeros(len(valid_ctx))
        return zero_train, zero_valid, {"status": "skipped_empty_gate", "group_cols": group_cols}

    stats = work.groupby(group_cols, dropna=False)["residual"].agg(["count", "median"]).reset_index()
    stats["cell_correction"] = stats["median"] * (stats["count"] / (stats["count"] + shrink_k))
    stats.loc[stats["count"] < min_rows, "cell_correction"] = 0.0
    stats["cell_correction"] = stats["cell_correction"].clip(-cap, cap) * alpha
    table = stats[group_cols + ["cell_correction"]].copy()

    train_tmp = train_ctx.copy()
    valid_tmp = valid_ctx.copy()
    for col in group_cols:
        train_tmp[col] = pd.to_numeric(train_tmp[col], errors="coerce").fillna(-1).astype(int)
        valid_tmp[col] = pd.to_numeric(valid_tmp[col], errors="coerce").fillna(-1).astype(int)

    train_corr = lookup_table_correction(train_tmp, table, group_cols)
    valid_corr = lookup_table_correction(valid_tmp, table, group_cols)
    train_corr = np.where(train_gate.values, train_corr, 0.0)
    valid_corr = np.where(valid_gate.values, valid_corr, 0.0)
    if module.get("negative_only"):
        train_corr = np.minimum(train_corr, 0.0)
        valid_corr = np.minimum(valid_corr, 0.0)
    if module.get("positive_only"):
        train_corr = np.maximum(train_corr, 0.0)
        valid_corr = np.maximum(valid_corr, 0.0)

    info = {
        "status": "ok",
        "group_cols": group_cols,
        "alpha": alpha,
        "cap": cap,
        "shrink_k": shrink_k,
        "min_rows": min_rows,
        "n_cells": int(len(stats)),
        "nonzero_cells": int((stats["cell_correction"].abs() > 1e-9).sum()),
        "train_gate_rows": int(train_gate.sum()),
        "valid_gate_rows": int(valid_gate.sum()),
    }
    return train_corr, valid_corr, info


def fit_apply_small_residual_correction(train_ctx, valid_ctx, residual, module, auto_iterations=True):
    train_gate = gate_mask(train_ctx, module.get("train_gate", "all"))
    valid_gate = gate_mask(valid_ctx, module.get("valid_gate", module.get("train_gate", "all")))
    min_rows = int(module.get("min_rows", 300))
    if int(train_gate.sum()) < min_rows:
        zero_train = np.zeros(len(train_ctx))
        zero_valid = np.zeros(len(valid_ctx))
        return zero_train, zero_valid, {
            "status": "skipped_too_few_rows",
            "train_gate_rows": int(train_gate.sum()),
            "min_rows": min_rows,
        }

    X_train_all = postprocess_feature_frame(train_ctx)
    X_valid_all = postprocess_feature_frame(valid_ctx)
    X_gate = X_train_all.loc[train_gate].reset_index(drop=True)
    y_gate = np.asarray(residual, dtype=float)[train_gate.values]
    X_train_all, X_valid_all = align_feature_frames(X_train_all, X_valid_all)
    X_gate = X_gate.reindex(columns=X_train_all.columns)
    X_gate = X_gate.fillna(X_train_all.median(numeric_only=True).fillna(0.0))

    params = module.get("params", {})
    model = fit_small_histgbm_regressor(X_gate, y_gate, params, auto_iterations=auto_iterations)
    raw_train = model.predict(X_train_all)
    raw_valid = model.predict(X_valid_all)
    cap = float(module.get("cap", 6.0))
    alpha = float(module.get("alpha", 0.5))
    train_corr = np.clip(raw_train, -cap, cap) * alpha
    valid_corr = np.clip(raw_valid, -cap, cap) * alpha
    train_corr = np.where(train_gate.values, train_corr, 0.0)
    valid_corr = np.where(valid_gate.values, valid_corr, 0.0)

    info = {
        "status": "ok",
        "model": "small_HistGradientBoostingRegressor",
        "train_gate": module.get("train_gate", "all"),
        "train_gate_rows": int(train_gate.sum()),
        "valid_gate_rows": int(valid_gate.sum()),
        "alpha": alpha,
        "cap": cap,
        "auto_iteration_selection": getattr(model, "auto_iteration_selection_", None),
    }
    return train_corr, valid_corr, info


def apply_max_source_rescue(train_ctx, valid_ctx, module):
    alpha = float(module.get("alpha", 0.25))
    cap = float(module.get("cap", 6.0))
    min_delta = float(module.get("min_delta", 10.0))
    low_range = float(module.get("range_low", 12.0))
    high_range = float(module.get("range_high", 40.0))

    def calc(ctx):
        delta = ctx["source_pred_max"] - ctx["current_pred_mw"]
        mask = (
            (delta >= min_delta)
            & (ctx["source_pred_range"] >= low_range)
            & (ctx["source_pred_range"] <= high_range)
            & (ctx["is_high_wind_low_output_candidate"] <= 0)
        )
        if module.get("require_ramp_or_wind", True):
            mask = mask & ((ctx["is_ramp_zone_5_12"] > 0) | (ctx["is_high_wind_13_plus"] > 0) | ctx["rews_mean"].isna())
        return np.where(mask.values, np.minimum(delta.to_numpy(dtype=float), cap) * alpha, 0.0), int(mask.sum())

    train_corr, train_rows = calc(train_ctx)
    valid_corr, valid_rows = calc(valid_ctx)
    info = {
        "status": "ok",
        "alpha": alpha,
        "cap": cap,
        "min_delta": min_delta,
        "train_gate_rows": train_rows,
        "valid_gate_rows": valid_rows,
    }
    return train_corr, valid_corr, info


def apply_availability_cap(train_ctx, valid_ctx, train_pred, valid_pred, module):
    margin = float(module.get("margin", 5.0))
    high_only = bool(module.get("apply_only_repair_high", True))

    def calc(ctx, pred):
        if "available_capacity_mw" not in ctx.columns:
            return np.zeros(len(ctx)), 0
        cap = pd.to_numeric(ctx["available_capacity_mw"], errors="coerce").fillna(FARM_CAPACITY_MW) + margin
        mask = cap < FARM_CAPACITY_MW
        if high_only:
            mask = mask & (ctx["is_repair_count_high"] > 0)
        new_pred = np.where(mask.values, np.minimum(pred, cap.to_numpy(dtype=float)), pred)
        return new_pred - pred, int(mask.sum())

    train_corr, train_rows = calc(train_ctx, np.asarray(train_pred, dtype=float))
    valid_corr, valid_rows = calc(valid_ctx, np.asarray(valid_pred, dtype=float))
    info = {
        "status": "ok",
        "margin": margin,
        "apply_only_repair_high": high_only,
        "train_gate_rows": train_rows,
        "valid_gate_rows": valid_rows,
    }
    return train_corr, valid_corr, info


def fit_apply_high_wind_dip_detector(train_ctx, valid_ctx, y, train_pred, valid_pred, module, auto_iterations=True):
    label = ((np.asarray(y, dtype=float) <= float(module.get("target_threshold", 10.0))) & (train_ctx["source_pred_mean"] >= 45.0)).astype(int)
    min_positive = int(module.get("min_positive", 10))
    if int(label.sum()) < min_positive or len(np.unique(label)) < 2:
        zero_train = np.zeros(len(train_ctx))
        zero_valid = np.zeros(len(valid_ctx))
        return zero_train, zero_valid, {
            "status": "skipped_too_few_positive_labels",
            "positive_labels": int(label.sum()),
            "min_positive": min_positive,
        }

    X_train = postprocess_feature_frame(train_ctx)
    X_valid = postprocess_feature_frame(valid_ctx)
    X_train, X_valid = align_feature_frames(X_train, X_valid)
    clf = fit_histgbm_classifier(X_train, label, auto_iterations=auto_iterations)

    def proba_pos(model, X):
        proba = model.predict_proba(X)
        if 1 not in model.classes_:
            return np.zeros(len(X))
        pos_idx = list(model.classes_).index(1)
        return proba[:, pos_idx]

    train_p = proba_pos(clf, X_train)
    valid_p = proba_pos(clf, X_valid)
    threshold = float(module.get("threshold", 0.85))
    cap = float(module.get("cap", 20.0))
    alpha = float(module.get("alpha", 0.5))
    target_level = float(module.get("target_level", 10.0))

    def calc(ctx, pred, p):
        mask = (p >= threshold) & (ctx["high_wind_agreement"].to_numpy(dtype=float) > 0)
        excess = np.maximum(np.asarray(pred, dtype=float) - target_level, 0.0)
        corr = -np.minimum(excess, cap) * alpha
        return np.where(mask, corr, 0.0), int(mask.sum())

    train_corr, train_rows = calc(train_ctx, train_pred, train_p)
    valid_corr, valid_rows = calc(valid_ctx, valid_pred, valid_p)
    info = {
        "status": "ok",
        "positive_labels": int(label.sum()),
        "threshold": threshold,
        "alpha": alpha,
        "cap": cap,
        "train_gate_rows": train_rows,
        "valid_gate_rows": valid_rows,
        "auto_iteration_selection": getattr(clf, "auto_iteration_selection_", None),
    }
    return train_corr, valid_corr, info


def correction_summary(name, corr_train, corr_valid):
    rows = []
    for split, corr in [("train", corr_train), ("valid", corr_valid)]:
        arr = np.asarray(corr, dtype=float)
        abs_arr = np.abs(arr)
        rows.append(
            {
                "module": name,
                "split": split,
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "p50": float(np.percentile(arr, 50)),
                "p90_abs": float(np.percentile(abs_arr, 90)),
                "p95_abs": float(np.percentile(abs_arr, 95)),
                "max_abs": float(np.max(abs_arr)),
                "share_nonzero": float(np.mean(abs_arr > 1e-9)),
            }
        )
    return rows


def apply_postprocess_modules(spec, train_df, valid_df, pred_cols, sources, sister_stack_dir, y, train_pred, valid_pred, auto_iterations=True):
    modules = spec.get("postprocess", [])
    cur_train = np.asarray(train_pred, dtype=float).copy()
    cur_valid = np.asarray(valid_pred, dtype=float).copy()
    train_corr_cols = {}
    valid_corr_cols = {}
    module_infos = []
    diag_rows = []

    for idx, module in enumerate(modules):
        module_type = module["type"]
        module_name = module.get("name", f"{idx + 1:02d}_{module_type}")
        train_ctx = make_experiment_context(train_df, pred_cols, sources, sister_stack_dir, is_train=True, pred=cur_train)
        valid_ctx = make_experiment_context(valid_df, pred_cols, sources, sister_stack_dir, is_train=False, pred=cur_valid)
        residual = np.asarray(y, dtype=float) - cur_train

        if module_type == "table_correction":
            corr_train, corr_valid, info = fit_apply_table_correction(train_ctx, valid_ctx, residual, module)
        elif module_type == "small_residual_model":
            corr_train, corr_valid, info = fit_apply_small_residual_correction(
                train_ctx, valid_ctx, residual, module, auto_iterations=auto_iterations
            )
        elif module_type == "max_source_rescue":
            corr_train, corr_valid, info = apply_max_source_rescue(train_ctx, valid_ctx, module)
        elif module_type == "availability_cap":
            corr_train, corr_valid, info = apply_availability_cap(train_ctx, valid_ctx, cur_train, cur_valid, module)
        elif module_type == "high_wind_dip_detector":
            corr_train, corr_valid, info = fit_apply_high_wind_dip_detector(
                train_ctx, valid_ctx, y, cur_train, cur_valid, module, auto_iterations=auto_iterations
            )
        else:
            raise ValueError(f"Unknown postprocess module type: {module_type}")

        cur_train = clip_pred(cur_train + corr_train)
        cur_valid = clip_pred(cur_valid + corr_valid)
        col = f"correction_{module_name}_mw"
        train_corr_cols[col] = corr_train
        valid_corr_cols[col] = corr_valid
        info = dict(info)
        info.update({"name": module_name, "type": module_type})
        module_infos.append(info)
        diag_rows.extend(correction_summary(module_name, corr_train, corr_valid))

    final_train_ctx = make_experiment_context(train_df, pred_cols, sources, sister_stack_dir, is_train=True, pred=cur_train)
    final_valid_ctx = make_experiment_context(valid_df, pred_cols, sources, sister_stack_dir, is_train=False, pred=cur_valid)
    return cur_train, cur_valid, train_corr_cols, valid_corr_cols, module_infos, diag_rows, final_train_ctx, final_valid_ctx


def slice_metric_rows(ctx, y, pred):
    y_arr = np.asarray(y, dtype=float)
    pred_arr = np.asarray(pred, dtype=float)
    err = y_arr - pred_arr
    abs_err = np.abs(err)
    candidates = [
        ("all", pd.Series(True, index=ctx.index)),
        ("rews_7_10", (ctx["rews_mean"] >= 7.0) & (ctx["rews_mean"] <= 10.0)),
        ("rews_5_12", ctx["is_ramp_zone_5_12"] > 0),
        ("source_disagreement_18_35", (ctx["source_pred_range"] >= 18.0) & (ctx["source_pred_range"] <= 35.0)),
        ("apr_may_night_evening", ctx["is_apr_may_night_evening"] > 0),
        ("high_wind_18_plus", ctx["is_high_wind_18_plus"] > 0),
        ("direction_112_135", ctx.get("is_direction_112_135", pd.Series(False, index=ctx.index)) > 0),
        ("near_large_gap", (ctx["is_near_gap_6h"] > 0) | (ctx["is_near_gap_24h"] > 0)),
        ("q1_like", ctx["is_q1_like"] > 0),
        ("may_like", ctx["is_may_like"] > 0),
        ("top_underpredicted_5pct", err >= np.percentile(err, 95)),
        ("top_overpredicted_5pct", err <= np.percentile(err, 5)),
    ]
    rows = []
    for name, mask in candidates:
        mask = np.asarray(mask, dtype=bool)
        n = int(mask.sum())
        if n == 0:
            continue
        slice_abs = abs_err[mask]
        slice_err = err[mask]
        rows.append(
            {
                "slice": name,
                "n_rows": n,
                "row_share": float(n / len(ctx)),
                "mae_mw": float(np.mean(slice_abs)),
                "nmae_pct": float(np.mean(slice_abs) / FARM_CAPACITY_MW * 100.0),
                "bias_target_minus_pred": float(np.mean(slice_err)),
                "underprediction_rate": float(np.mean(slice_err > 0)),
                "p50_abs_error": float(np.percentile(slice_abs, 50)),
                "p90_abs_error": float(np.percentile(slice_abs, 90)),
                "p95_abs_error": float(np.percentile(slice_abs, 95)),
                "max_abs_error": float(np.max(slice_abs)),
                "mae_contribution_share": float(slice_abs.sum() / max(abs_err.sum(), 1e-12)),
            }
        )
    return rows


def fit_ridge(X, y, positive=False, scale=True):
    X_filled = X.fillna(X.median(numeric_only=True))
    if scale:
        model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            Ridge(alpha=1.0, positive=positive, random_state=42),
        )
        model.fit(X_filled, y)
        return model

    model = Ridge(
        alpha=1.0,
        positive=positive,
        solver="lbfgs" if positive else "auto",
        max_iter=30000,
        random_state=42,
    )
    model.fit(X_filled, y)
    return model


def fit_huber(X, y):
    model = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        HuberRegressor(alpha=0.0001, epsilon=1.35, max_iter=300),
    )
    model.fit(X.fillna(X.median(numeric_only=True)), y)
    return model


def auto_eval_split(n, train_frac=0.80, min_train=1000, min_eval=500):
    if n < min_train + min_eval:
        return None, None
    n_train = int(n * train_frac)
    n_train = max(min_train, min(n_train, n - min_eval))
    idx = np.arange(n)
    return idx[:n_train], idx[n_train:]


def take_rows(X, idx):
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    return X[idx]


def selected_iteration_count(model, fallback, min_iterations=20):
    best = None
    if hasattr(model, "get_best_iteration"):
        best = model.get_best_iteration()
    if best is not None and int(best) >= 0:
        selected = int(best) + 1
    else:
        selected = getattr(model, "n_iter_", None)
        if selected is None:
            selected = getattr(model, "tree_count_", None)
        if selected is None:
            selected = fallback
        selected = int(selected)
    return int(max(min_iterations, min(int(fallback), selected)))


def attach_iteration_meta(model, meta):
    try:
        model.auto_iteration_selection_ = meta
        model.selected_iterations_ = meta.get("selected_iterations")
    except Exception:
        pass
    return model


def fit_histgbm_regressor(X, y, auto_iterations=True, sample_weight=None):
    y_arr = np.asarray(y)
    sample_weight_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    max_iter = 450
    params = dict(
        loss="absolute_error",
        learning_rate=0.035,
        max_leaf_nodes=15,
        l2_regularization=0.05,
        min_samples_leaf=60,
        random_state=42,
    )
    selection = {
        "enabled": bool(auto_iterations),
        "model_family": "HistGradientBoostingRegressor",
        "max_iterations": max_iter,
        "selected_iterations": max_iter,
    }
    selected_iter = max_iter
    if auto_iterations:
        tr_idx, va_idx = auto_eval_split(len(X))
        if tr_idx is None:
            selection["status"] = "skipped_small_dataset"
        else:
            selector = HistGradientBoostingRegressor(
                **params,
                max_iter=max_iter,
                early_stopping=True,
                n_iter_no_change=20,
                tol=1e-7,
            )
            selector.fit(
                take_rows(X, tr_idx),
                y_arr[tr_idx],
                sample_weight=None if sample_weight_arr is None else sample_weight_arr[tr_idx],
                X_val=take_rows(X, va_idx),
                y_val=y_arr[va_idx],
                sample_weight_val=None if sample_weight_arr is None else sample_weight_arr[va_idx],
            )
            selected_iter = selected_iteration_count(selector, max_iter, min_iterations=50)
            selection.update(
                {
                    "status": "selected",
                    "train_rows": int(len(tr_idx)),
                    "eval_rows": int(len(va_idx)),
                    "selected_iterations": selected_iter,
                    "probe_n_iter": int(getattr(selector, "n_iter_", selected_iter)),
                }
            )

    model = HistGradientBoostingRegressor(
        **params,
        max_iter=selected_iter,
        early_stopping=False,
    )
    model.fit(X, y_arr, sample_weight=sample_weight_arr)
    return attach_iteration_meta(model, selection)


def fit_histgbm_classifier(X, y, auto_iterations=True):
    y_arr = np.asarray(y)
    max_iter = 250
    params = dict(
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=80,
        l2_regularization=0.1,
        random_state=42,
    )
    selection = {
        "enabled": bool(auto_iterations),
        "model_family": "HistGradientBoostingClassifier",
        "max_iterations": max_iter,
        "selected_iterations": max_iter,
    }
    selected_iter = max_iter
    if auto_iterations:
        tr_idx, va_idx = auto_eval_split(len(X))
        if tr_idx is None:
            selection["status"] = "skipped_small_dataset"
        elif len(np.unique(y_arr[tr_idx])) < 2:
            selection["status"] = "skipped_one_class_train_split"
        else:
            selector = HistGradientBoostingClassifier(
                **params,
                max_iter=max_iter,
                early_stopping=True,
                n_iter_no_change=20,
                tol=1e-7,
            )
            selector.fit(take_rows(X, tr_idx), y_arr[tr_idx], X_val=take_rows(X, va_idx), y_val=y_arr[va_idx])
            selected_iter = selected_iteration_count(selector, max_iter, min_iterations=30)
            selection.update(
                {
                    "status": "selected",
                    "train_rows": int(len(tr_idx)),
                    "eval_rows": int(len(va_idx)),
                    "selected_iterations": selected_iter,
                    "probe_n_iter": int(getattr(selector, "n_iter_", selected_iter)),
                }
            )

    model = HistGradientBoostingClassifier(
        **params,
        max_iter=selected_iter,
        early_stopping=False,
    )
    model.fit(X, y_arr)
    return attach_iteration_meta(model, selection)


def fit_catboost_regressor(X, y, depth=2, auto_iterations=True):
    y_arr = np.asarray(y)
    if not CATBOOST_AVAILABLE:
        raise RuntimeError("CatBoost is not installed.")
    max_iter = 700
    params = dict(
        loss_function="MAE",
        eval_metric="MAE",
        learning_rate=0.035,
        depth=depth,
        l2_leaf_reg=20,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    selection = {
        "enabled": bool(auto_iterations),
        "model_family": "CatBoostRegressor",
        "max_iterations": max_iter,
        "selected_iterations": max_iter,
        "depth": int(depth),
    }
    selected_iter = max_iter
    if auto_iterations:
        tr_idx, va_idx = auto_eval_split(len(X))
        if tr_idx is None:
            selection["status"] = "skipped_small_dataset"
        else:
            selector = CatBoostRegressor(
                **params,
                iterations=max_iter,
                od_type="Iter",
                od_wait=80,
            )
            selector.fit(
                take_rows(X, tr_idx),
                y_arr[tr_idx],
                eval_set=(take_rows(X, va_idx), y_arr[va_idx]),
                use_best_model=True,
            )
            selected_iter = selected_iteration_count(selector, max_iter, min_iterations=50)
            selection.update(
                {
                    "status": "selected",
                    "train_rows": int(len(tr_idx)),
                    "eval_rows": int(len(va_idx)),
                    "selected_iterations": selected_iter,
                    "probe_tree_count": int(getattr(selector, "tree_count_", selected_iter)),
                }
            )

    model = CatBoostRegressor(
        **params,
        iterations=selected_iter,
    )
    model.fit(X, y_arr)
    return attach_iteration_meta(model, selection)


def create_submission(pred, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({SUBMISSION_COL: clip_pred(pred)})
    path = out_dir / "submission.csv"
    sub.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
    return path


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_peak_add(df, sources, base_source="competition_openmeteo", other_lambda=0.0):
    comp_col = f"peak_add_{base_source}"
    result = df[comp_col].fillna(0.0).values if comp_col in df.columns else np.zeros(len(df))

    if other_lambda > 0:
        other_cols = [f"peak_add_{s}" for s in sources if s != base_source and f"peak_add_{s}" in df.columns]
        if other_cols:
            other = df[other_cols].fillna(0.0).clip(lower=0).max(axis=1).values
            result = result + other_lambda * other

    return result


def regime_labels_by_pred_mean(df):
    pred_mean = df["pred_mean"].values
    labels = np.full(len(df), "rated", dtype=object)
    labels[pred_mean < 10] = "low"
    labels[(pred_mean >= 10) & (pred_mean < 35)] = "ramp_low"
    labels[(pred_mean >= 35) & (pred_mean < 65)] = "ramp_high"
    labels[pred_mean >= 65] = "rated"
    return labels


def fit_hard_regime_ridge(train_df, valid_df, X_train, X_valid, y, pred_cols):
    if "pred_mean" not in train_df.columns:
        train_df = pd.concat([train_df, add_disagreement_features(train_df, pred_cols)], axis=1)
    if "pred_mean" not in valid_df.columns:
        valid_df = pd.concat([valid_df, add_disagreement_features(valid_df, pred_cols)], axis=1)

    tr_labels = regime_labels_by_pred_mean(train_df)
    va_labels = regime_labels_by_pred_mean(valid_df)

    global_model = fit_ridge(X_train, y, positive=True)
    pred_train = np.zeros(len(train_df))
    pred_valid = np.zeros(len(valid_df))
    models = {}
    counts = {}

    for regime in ["low", "ramp_low", "ramp_high", "rated"]:
        mask = tr_labels == regime
        counts[regime] = int(mask.sum())
        if mask.sum() < 200:
            models[regime] = None
            continue
        m = fit_ridge(X_train.loc[mask], y[mask], positive=True)
        models[regime] = m
        pred_train[mask] = m.predict(X_train.loc[mask].fillna(X_train.median(numeric_only=True)))

    # fallback for regimes with no model
    global_train = global_model.predict(X_train.fillna(X_train.median(numeric_only=True)))
    for regime in ["low", "ramp_low", "ramp_high", "rated"]:
        mask = tr_labels == regime
        if models[regime] is None:
            pred_train[mask] = global_train[mask]

    global_valid = global_model.predict(X_valid.fillna(X_train.median(numeric_only=True)))
    for regime in ["low", "ramp_low", "ramp_high", "rated"]:
        mask = va_labels == regime
        if models[regime] is None:
            pred_valid[mask] = global_valid[mask]
        else:
            pred_valid[mask] = models[regime].predict(X_valid.loc[mask].fillna(X_train.median(numeric_only=True)))

    meta = {
        "regime_type": "hard_pred_mean",
        "train_regime_counts": counts,
    }
    return pred_train, pred_valid, meta


def smooth_rews_memberships(rews):
    r = np.asarray(rews, dtype=float)
    centers = {
        "low": 2.5,
        "ramp_low": 5.5,
        "ramp_high": 8.5,
        "rated": 13.0,
    }
    widths = {
        "low": 2.2,
        "ramp_low": 2.0,
        "ramp_high": 2.2,
        "rated": 4.0,
    }

    weights = {}
    for name in centers:
        weights[name] = np.exp(-0.5 * ((r - centers[name]) / widths[name]) ** 2)

    W = np.vstack([weights[k] for k in ["low", "ramp_low", "ramp_high", "rated"]]).T
    W = np.where(np.isfinite(W), W, 0.0)
    denom = W.sum(axis=1)
    denom[denom == 0] = 1.0
    W = W / denom[:, None]
    return pd.DataFrame(W, columns=["low", "ramp_low", "ramp_high", "rated"])


def fit_rews_soft_regime_ridge(train_df, valid_df, X_train, X_valid, y, rews_train, rews_valid):
    train_w = smooth_rews_memberships(rews_train)
    valid_w = smooth_rews_memberships(rews_valid)

    pred_train_parts = []
    pred_valid_parts = []
    counts = {}

    X_median = X_train.median(numeric_only=True)
    for regime in ["low", "ramp_low", "ramp_high", "rated"]:
        w = train_w[regime].values
        counts[regime] = float(w.sum())

        model = make_pipeline(
            StandardScaler(with_mean=True, with_std=True),
            Ridge(alpha=1.0, positive=True, random_state=42),
        )
        model.fit(X_train.fillna(X_median), y, ridge__sample_weight=w)

        pred_train_parts.append(model.predict(X_train.fillna(X_median)) * train_w[regime].values)
        pred_valid_parts.append(model.predict(X_valid.fillna(X_median)) * valid_w[regime].values)

    pred_train = np.sum(np.vstack(pred_train_parts), axis=0)
    pred_valid = np.sum(np.vstack(pred_valid_parts), axis=0)

    meta = {
        "regime_type": "soft_rews",
        "soft_weight_sums": counts,
        "rews_train_mean": float(np.nanmean(rews_train)),
        "rews_valid_mean": float(np.nanmean(rews_valid)),
    }
    return pred_train, pred_valid, meta


def fit_source_selector(train_df, valid_df, pred_cols, X_train, X_valid, y, auto_iterations=True):
    errors = np.vstack([np.abs(y - train_df[c].values) for c in pred_cols]).T
    best_idx = np.argmin(errors, axis=1)

    clf = fit_histgbm_classifier(X_train, best_idx, auto_iterations=auto_iterations)

    proba_train = clf.predict_proba(X_train)
    proba_valid = clf.predict_proba(X_valid)

    # If classifier saw fewer classes, align probabilities.
    aligned_train = np.zeros((len(train_df), len(pred_cols)))
    aligned_valid = np.zeros((len(valid_df), len(pred_cols)))
    for i, cls in enumerate(clf.classes_):
        aligned_train[:, int(cls)] = proba_train[:, i]
        aligned_valid[:, int(cls)] = proba_valid[:, i]

    pred_train = np.sum(aligned_train * train_df[pred_cols].values, axis=1)
    pred_valid = np.sum(aligned_valid * valid_df[pred_cols].values, axis=1)

    meta = {
        "selector_classes": [pred_cols[int(i)] for i in clf.classes_],
        "best_source_distribution": {
            pred_cols[i]: int((best_idx == i).sum()) for i in range(len(pred_cols))
        },
        "auto_iteration_selection": getattr(clf, "auto_iteration_selection_", None),
    }
    return pred_train, pred_valid, meta


def fit_nonlinear_model(model_name, X_train, X_valid, y, auto_iterations=True):
    if model_name == "histgbm":
        model = fit_histgbm_regressor(X_train, y, auto_iterations=auto_iterations)
        return model.predict(X_train), model.predict(X_valid), {
            "model": "HistGradientBoostingRegressor",
            "auto_iteration_selection": getattr(model, "auto_iteration_selection_", None),
        }

    if model_name == "catboost_depth2":
        model = fit_catboost_regressor(X_train, y, depth=2, auto_iterations=auto_iterations)
        return model.predict(X_train), model.predict(X_valid), {
            "model": "CatBoostRegressor",
            "depth": 2,
            "auto_iteration_selection": getattr(model, "auto_iteration_selection_", None),
        }

    if model_name == "catboost_depth3":
        model = fit_catboost_regressor(X_train, y, depth=3, auto_iterations=auto_iterations)
        return model.predict(X_train), model.predict(X_valid), {
            "model": "CatBoostRegressor",
            "depth": 3,
            "auto_iteration_selection": getattr(model, "auto_iteration_selection_", None),
        }

    raise ValueError(model_name)


def run_experiment(spec, train_df, valid_df, pred_cols, sources, sister_stack_dir, out_root, auto_iterations=True):
    name = spec["name"]
    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "experiment_spec.json", spec)

    y = train_df[TARGET_COL].values.astype(float)
    train_fit_mask, train_fit_filter_info = make_train_fit_mask(train_df, spec.get("train_fit_filter", {}))
    y_fit = y[train_fit_mask]

    use_dis = spec.get("disagreement", False)
    use_phase = spec.get("source_phase", False)
    feature_set = spec.get("feature_set", "current")

    X_train = make_base_feature_frame(
        train_df,
        pred_cols,
        use_disagreement=use_dis,
        use_phase=use_phase,
        feature_set=feature_set,
        sister_stack_dir=sister_stack_dir,
        is_train=True,
    )
    X_valid = make_base_feature_frame(
        valid_df,
        pred_cols,
        use_disagreement=use_dis,
        use_phase=use_phase,
        feature_set=feature_set,
        sister_stack_dir=sister_stack_dir,
        is_train=False,
    )

    peak_source = spec.get("peak_source", "competition_openmeteo")
    peak_lambda = spec.get("peak_lambda", 1.0)
    other_peak_lambda = spec.get("other_peak_lambda", 0.0)

    meta = {}
    model_artifacts = {}
    if spec["type"] == "ridge":
        model = fit_ridge(X_train, y, positive=spec.get("positive", True), scale=spec.get("scale", True))
        pred_train = model.predict(X_train.fillna(X_train.median(numeric_only=True)))
        pred_valid = model.predict(X_valid.fillna(X_train.median(numeric_only=True)))
        meta["model"] = "Ridge"
        meta["scale"] = bool(spec.get("scale", True))
        model_artifacts["main_model"] = model
        model_artifacts["feature_columns"] = list(X_train.columns)
        model_artifacts["feature_medians"] = X_train.median(numeric_only=True).to_dict()

    elif spec["type"] == "huber":
        model = fit_huber(X_train, y)
        pred_train = model.predict(X_train.fillna(X_train.median(numeric_only=True)))
        pred_valid = model.predict(X_valid.fillna(X_train.median(numeric_only=True)))
        meta["model"] = "HuberRegressor"
        model_artifacts["main_model"] = model
        model_artifacts["feature_columns"] = list(X_train.columns)
        model_artifacts["feature_medians"] = X_train.median(numeric_only=True).to_dict()

    elif spec["type"] == "predmean_hard_regime":
        base_with_dis_train = pd.concat([train_df, add_disagreement_features(train_df, pred_cols)], axis=1)
        base_with_dis_valid = pd.concat([valid_df, add_disagreement_features(valid_df, pred_cols)], axis=1)
        pred_train, pred_valid, meta = fit_hard_regime_ridge(
            base_with_dis_train, base_with_dis_valid, X_train, X_valid, y, pred_cols
        )

    elif spec["type"] == "rews_soft_regime":
        rews_train_df = load_average_rews(sister_stack_dir, sources, is_train=True)
        rews_valid_df = load_average_rews(sister_stack_dir, sources, is_train=False)
        if rews_train_df is None or rews_valid_df is None:
            raise RuntimeError("Cannot build REWS regime features. Check prepared/<source>/train.csv and valid.csv.")

        train_tmp = train_df[[TIME_COL]].merge(rews_train_df, on=TIME_COL, how="left")
        valid_tmp = valid_df[[TIME_COL]].merge(rews_valid_df, on=TIME_COL, how="left")
        rews_train = train_tmp["rews_mean"].fillna(train_tmp["rews_mean"].median()).values
        rews_valid = valid_tmp["rews_mean"].fillna(train_tmp["rews_mean"].median()).values

        pred_train, pred_valid, meta = fit_rews_soft_regime_ridge(
            train_df, valid_df, X_train, X_valid, y, rews_train, rews_valid
        )

    elif spec["type"] == "source_selector":
        pred_train, pred_valid, meta = fit_source_selector(
            train_df, valid_df, pred_cols, X_train, X_valid, y, auto_iterations=auto_iterations
        )

    elif spec["type"] == "raw_weather_residual":
        X_train_fit = X_train.loc[train_fit_mask].reset_index(drop=True)
        base_fill = X_train_fit.median(numeric_only=True)
        base_model = fit_ridge(
            X_train_fit,
            y_fit,
            positive=spec.get("positive", False),
            scale=spec.get("scale", False),
        )
        base_core_train = base_model.predict(X_train.fillna(base_fill))
        base_core_valid = base_model.predict(X_valid.fillna(base_fill))
        local_peak_train = get_peak_add(train_df, sources, base_source=peak_source, other_lambda=other_peak_lambda) * peak_lambda
        local_peak_valid = get_peak_add(valid_df, sources, base_source=peak_source, other_lambda=other_peak_lambda) * peak_lambda
        base_final_train = clip_pred(base_core_train + local_peak_train)
        base_final_valid = clip_pred(base_core_valid + local_peak_valid)

        X_raw_train = make_raw_weather_feature_frame(
            train_df,
            pred_cols,
            sources,
            sister_stack_dir,
            is_train=True,
            base_pred=base_final_train,
            feature_options=spec.get("raw_feature_options", {}),
        )
        X_raw_valid = make_raw_weather_feature_frame(
            valid_df,
            pred_cols,
            sources,
            sister_stack_dir,
            is_train=False,
            base_pred=base_final_valid,
            feature_options=spec.get("raw_feature_options", {}),
        )
        residual_y = y - base_final_train
        residual_y_fit = residual_y[train_fit_mask]
        residual_sample_weight, residual_weight_info = make_residual_sample_weight(
            train_df,
            pred_cols,
            sources,
            sister_stack_dir,
            is_train=True,
            base_pred=base_final_train,
            weight_spec=spec.get("residual_sample_weight", {}),
        )
        residual_taper_train, residual_taper_train_info = make_high_wind_residual_taper(
            train_df,
            pred_cols,
            sources,
            sister_stack_dir,
            is_train=True,
            base_pred=base_final_train,
            taper_spec=spec.get("residual_taper", {}),
        )
        residual_taper_valid, residual_taper_valid_info = make_high_wind_residual_taper(
            valid_df,
            pred_cols,
            sources,
            sister_stack_dir,
            is_train=False,
            base_pred=base_final_valid,
            taper_spec=spec.get("residual_taper", {}),
        )
        residual_model_name = spec.get("residual_model_name", "histgbm")
        if residual_model_name == "histgbm":
            X_raw_train_fit = X_raw_train.loc[train_fit_mask].reset_index(drop=True)
            residual_sample_weight_fit = (
                None if residual_sample_weight is None else np.asarray(residual_sample_weight, dtype=float)[train_fit_mask]
            )
            residual_model = fit_histgbm_regressor(
                X_raw_train_fit,
                residual_y_fit,
                auto_iterations=auto_iterations,
                sample_weight=residual_sample_weight_fit,
            )
            residual_train = residual_model.predict(X_raw_train)
            residual_valid = residual_model.predict(X_raw_valid)
            residual_model_info = {
                "model": "HistGradientBoostingRegressor",
                "auto_iteration_selection": getattr(residual_model, "auto_iteration_selection_", None),
            }
        elif residual_model_name == "catboost_depth2":
            residual_model = fit_catboost_regressor(
                X_raw_train.loc[train_fit_mask].reset_index(drop=True),
                residual_y_fit,
                depth=2,
                auto_iterations=auto_iterations,
            )
            residual_train = residual_model.predict(X_raw_train)
            residual_valid = residual_model.predict(X_raw_valid)
            residual_model_info = {
                "model": "CatBoostRegressor",
                "depth": 2,
                "auto_iteration_selection": getattr(residual_model, "auto_iteration_selection_", None),
            }
        elif residual_model_name == "catboost_depth3":
            residual_model = fit_catboost_regressor(
                X_raw_train.loc[train_fit_mask].reset_index(drop=True),
                residual_y_fit,
                depth=3,
                auto_iterations=auto_iterations,
            )
            residual_train = residual_model.predict(X_raw_train)
            residual_valid = residual_model.predict(X_raw_valid)
            residual_model_info = {
                "model": "CatBoostRegressor",
                "depth": 3,
                "auto_iteration_selection": getattr(residual_model, "auto_iteration_selection_", None),
            }
        else:
            raise ValueError(f"Unknown residual_model_name: {residual_model_name}")

        model_artifacts = {
            "model_kind": "raw_weather_residual",
            "base_model": base_model,
            "base_feature_columns": list(X_train_fit.columns),
            "base_feature_fill": base_fill.to_dict(),
            "residual_model": residual_model,
            "residual_feature_columns": list(X_raw_train.columns),
        }

        if residual_taper_train is not None:
            residual_train = residual_train * residual_taper_train
            residual_valid = residual_valid * residual_taper_valid

        pred_train = base_core_train + residual_train
        pred_valid = base_core_valid + residual_valid
        meta = {
            "model": "raw_weather_residual",
            "base_model": "Ridge",
            "base_feature_set": feature_set,
            "base_peak_lambda": peak_lambda,
            "base_other_peak_lambda": other_peak_lambda,
            "train_fit_filter": train_fit_filter_info,
            "raw_feature_options": spec.get("raw_feature_options", {}),
            "residual_sample_weight": residual_weight_info,
            "residual_taper_train": residual_taper_train_info,
            "residual_taper_valid": residual_taper_valid_info,
            "raw_weather_n_features": int(X_raw_train.shape[1]),
            "residual_train_mae_mw": float(mean_absolute_error(residual_y, residual_train)),
            "residual_model_info": residual_model_info,
        }

    elif spec["type"] == "nonlinear":
        pred_train, pred_valid, meta = fit_nonlinear_model(
            spec["model_name"], X_train, X_valid, y, auto_iterations=auto_iterations
        )

    else:
        raise ValueError(f"Unknown experiment type: {spec['type']}")

    peak_train = get_peak_add(train_df, sources, base_source=peak_source, other_lambda=other_peak_lambda) * peak_lambda
    peak_valid = get_peak_add(valid_df, sources, base_source=peak_source, other_lambda=other_peak_lambda) * peak_lambda

    final_train = clip_pred(pred_train + peak_train)
    final_valid = clip_pred(pred_valid + peak_valid)

    final_shift_hours = int(spec.get("final_shift_hours", 0) or 0)
    if final_shift_hours:
        final_train = clip_pred(shifted_values_by_hours(train_df, final_train, final_shift_hours))
        final_valid = clip_pred(shifted_values_by_hours(valid_df, final_valid, final_shift_hours))
        meta["final_shift_hours"] = final_shift_hours

    post_train_cols = {}
    post_valid_cols = {}
    post_diag_rows = []
    final_train_ctx = None
    final_valid_ctx = None
    if spec.get("postprocess"):
        (
            final_train,
            final_valid,
            post_train_cols,
            post_valid_cols,
            post_infos,
            post_diag_rows,
            final_train_ctx,
            final_valid_ctx,
        ) = apply_postprocess_modules(
            spec,
            train_df,
            valid_df,
            pred_cols,
            sources,
            sister_stack_dir,
            y,
            final_train,
            final_valid,
            auto_iterations=auto_iterations,
        )
        meta["postprocess"] = post_infos

    train_mae = mean_absolute_error(y, final_train)
    train_nmae = train_mae / FARM_CAPACITY_MW * 100.0

    sub_path = create_submission(final_valid, out_dir)

    train_out = train_df[[TIME_COL, TARGET_COL]].copy()
    train_out["stacker_base_pred_mw"] = clip_pred(pred_train)
    train_out["peak_add_mw"] = peak_train
    for c, vals in post_train_cols.items():
        train_out[c] = vals
    if post_train_cols:
        train_out["correction_total_mw"] = np.sum(np.vstack(list(post_train_cols.values())), axis=0)
    train_out["prediction_mw"] = final_train
    train_out.to_csv(out_dir / "train_predictions.csv", index=False)

    valid_out = valid_df[[TIME_COL]].copy()
    for c in pred_cols:
        valid_out[c] = valid_df[c]
    valid_out["stacker_base_pred_mw"] = clip_pred(pred_valid)
    valid_out["peak_add_mw"] = peak_valid
    for c, vals in post_valid_cols.items():
        valid_out[c] = vals
    if post_valid_cols:
        valid_out["correction_total_mw"] = np.sum(np.vstack(list(post_valid_cols.values())), axis=0)
    valid_out["prediction_mw"] = final_valid
    valid_out.to_csv(out_dir / "valid_predictions_full.csv", index=False)

    save_json(out_dir / "feature_columns.json", list(X_train.columns))

    if model_artifacts:
        models_dir = out_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "trained_model_artifacts.pkl"
        with model_path.open("wb") as f:
            pickle.dump(model_artifacts, f)
        meta["model_artifact_path"] = str(model_path)

    if final_train_ctx is None:
        final_train_ctx = make_experiment_context(
            train_df, pred_cols, sources, sister_stack_dir, is_train=True, pred=final_train
        )
        final_valid_ctx = make_experiment_context(
            valid_df, pred_cols, sources, sister_stack_dir, is_train=False, pred=final_valid
        )
    pd.DataFrame(slice_metric_rows(final_train_ctx, y, final_train)).to_csv(out_dir / "slice_metrics.csv", index=False)
    if post_diag_rows:
        pd.DataFrame(post_diag_rows).to_csv(out_dir / "correction_diagnostics.csv", index=False)

    diagnostics = {
        "experiment": name,
        "spec": spec,
        "feature_set": feature_set,
        "sources": sources,
        "pred_cols": pred_cols,
        "n_features": int(X_train.shape[1]),
        "train_mae_mw": float(train_mae),
        "train_nmae_pct": float(train_nmae),
        "prediction_mean_mw": float(np.mean(final_valid)),
        "prediction_min_mw": float(np.min(final_valid)),
        "prediction_max_mw": float(np.max(final_valid)),
        "submission_path": str(sub_path),
        "meta": meta,
    }
    save_json(out_dir / "diagnostics.json", diagnostics)
    return diagnostics


def experiment_specs(selected=None, group=""):
    specs = [
        {
            "name": "R1_predmean_hard_ridge",
            "type": "predmean_hard_regime",
            "description": "Separate Ridge stackers by pred_mean regime: low/ramp_low/ramp_high/rated.",
            "disagreement": True,
            "source_phase": False,
            "peak_lambda": 1.0,
        },
        {
            "name": "R2_rews_soft_ridge",
            "type": "rews_soft_regime",
            "description": "Smooth REWS-based regime stacker. Ridge models are blended by soft REWS memberships.",
            "disagreement": True,
            "source_phase": False,
            "peak_lambda": 1.0,
        },
        {
            "name": "S1_source_selector_hist",
            "type": "source_selector",
            "description": "Classifier predicts which NWP source is likely to be best for each hour.",
            "disagreement": True,
            "source_phase": True,
            "peak_lambda": 1.0,
        },
        {
            "name": "P1_source_phase_v2_ridge",
            "type": "ridge",
            "description": "Ridge on base predictions + disagreement + source-level phase-v2 features.",
            "positive": False,
            "disagreement": True,
            "source_phase": True,
            "peak_lambda": 1.0,
        },
        {
            "name": "K1_multi_nwp_peak_comp1_other02",
            "type": "ridge",
            "description": "Ridge stacker plus competition peak and weak max external NWP peak correction.",
            "positive": False,
            "disagreement": True,
            "source_phase": True,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.2,
        },
        {
            "name": "N1_histgbm_phase_v2",
            "type": "nonlinear",
            "model_name": "histgbm",
            "description": "Small nonlinear HistGradientBoostingRegressor stacker on source phase-v2 table.",
            "disagreement": True,
            "source_phase": True,
            "peak_lambda": 1.0,
        },
        {
            "name": "N2_catboost_depth2_phase_v2",
            "type": "nonlinear",
            "model_name": "catboost_depth2",
            "description": "Small CatBoost depth=2 nonlinear stacker.",
            "disagreement": True,
            "source_phase": True,
            "peak_lambda": 1.0,
        },
        {
            "name": "N3_catboost_depth3_phase_v2",
            "type": "nonlinear",
            "model_name": "catboost_depth3",
            "description": "Small CatBoost depth=3 nonlinear stacker.",
            "disagreement": True,
            "source_phase": True,
            "peak_lambda": 1.0,
        },
        {
            "name": "BASE_E2_all4_source_phase_ridge",
            "type": "ridge",
            "description": "Rebuild of the previous best E2 feature set: 4 sources + legacy disagreement/calendar/repair + source phase features.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
        },
        {
            "name": "E2K_multi_nwp_peak_comp1_other02",
            "type": "ridge",
            "description": "Legacy E2 feature set plus weak external NWP peak correction.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.2,
        },
        *[
            {
                "name": f"E2P_peak_lambda_{int(round(lam * 100)):03d}",
                "type": "ridge",
                "description": f"Legacy E2 feature set with competition peak_lambda={lam}.",
                "feature_set": "legacy_e2",
                "positive": False,
                "scale": False,
                "peak_lambda": lam,
            }
            for lam in [0.75, 1.10, 1.20, 1.30, 1.40, 1.50]
        ],
        *[
            {
                "name": f"E2K_other_lambda_{int(round(lam * 100)):03d}",
                "type": "ridge",
                "description": f"Legacy E2 feature set with competition peak=1.0 and external NWP other_peak_lambda={lam}.",
                "feature_set": "legacy_e2",
                "positive": False,
                "scale": False,
                "peak_lambda": 1.0,
                "other_peak_lambda": lam,
            }
            for lam in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
        ],
        *[
            {
                "name": f"E2K030_shift_{'m' + str(abs(h)).zfill(2) if h < 0 else 'p' + str(h).zfill(2)}h",
                "type": "ridge",
                "description": f"Post-submission phase shift of E2K other_lambda=0.30 by {h:+d} hours.",
                "feature_set": "legacy_e2",
                "positive": False,
                "scale": False,
                "peak_lambda": 1.0,
                "other_peak_lambda": 0.30,
                "final_shift_hours": h,
            }
            for h in [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]
        ],
        {
            "name": "E2C_phase_candidates_ridge",
            "type": "ridge",
            "description": "Phase-corrected Ridge stacker over direct shifted source candidates from -6h to +6h.",
            "feature_set": "phase_candidates",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
        },
        {
            "name": "E2C_phase_candidates_histgbm",
            "type": "nonlinear",
            "model_name": "histgbm",
            "description": "Phase-corrected HistGBM stacker over direct shifted source candidates from -6h to +6h.",
            "feature_set": "phase_candidates",
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
        },
        {
            "name": "E2C_phase_candidates_catboost_depth2",
            "type": "nonlinear",
            "model_name": "catboost_depth2",
            "description": "Phase-corrected CatBoost depth=2 over direct shifted source candidates from -6h to +6h.",
            "feature_set": "phase_candidates",
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
        },
        {
            "name": "E00_fixed_best_reproduce",
            "type": "raw_weather_residual",
            "description": "Reproduce the current fixed-iterations best baseline: E2W raw-weather HistGBM residual over E2K other_lambda=0.30.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
        },
        {
            "name": "E2W_raw_residual_histgbm_other030",
            "type": "raw_weather_residual",
            "description": "Raw-weather HistGBM residual model on top of legacy E2K other_lambda=0.30.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
        },
        {
            "name": "D02_E02_gap_flags_only",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus gap flags in the raw-weather residual layer.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"gap_flags": True},
        },
        {
            "name": "D03_E01_direction_schema_fix",
            "type": "raw_weather_residual",
            "description": "E2W baseline with direction normalized to degrees before sin/cos encoding.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
        },
        {
            "name": "D05_E01_disagreement_feature_pack",
            "type": "raw_weather_residual",
            "description": "E2W baseline with extended source disagreement and raw-weather REWS aggregate features.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"disagreement_pack": True, "rews_pack": True},
        },
        {
            "name": "D05_E02_disagreement_gated_residual",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus a small residual correction only for source_pred_range 18..35 MW.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"disagreement_pack": True, "rews_pack": True},
            "postprocess": [
                {
                    "name": "disagreement_18_35_small_residual",
                    "type": "small_residual_model",
                    "train_gate": "disagreement_18_35",
                    "alpha": 0.45,
                    "cap": 6.0,
                    "min_rows": 300,
                    "params": {"max_iter": 120, "max_leaf_nodes": 9, "min_samples_leaf": 160, "l2_regularization": 0.25},
                }
            ],
        },
        {
            "name": "D05_E03_max_source_rescue",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus limited positive rescue when one source sees a peak that the stacker suppresses.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"disagreement_pack": True, "rews_pack": True},
            "postprocess": [
                {
                    "name": "max_source_rescue",
                    "type": "max_source_rescue",
                    "alpha": 0.25,
                    "cap": 6.0,
                    "min_delta": 10.0,
                    "range_low": 12.0,
                    "range_high": 40.0,
                }
            ],
        },
        {
            "name": "D06_E01_piecewise_wind_bin_calibration",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus shrinked median residual table by REWS/disagreement/pred/month/hour bins.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"disagreement_pack": True, "rews_pack": True, "calendar_pack": True, "gap_flags": True},
            "postprocess": [
                {
                    "name": "wind_bin_table",
                    "type": "table_correction",
                    "group_cols": ["rews_bin", "source_disagreement_bin", "pred_bin", "season_group", "hour_group"],
                    "train_gate": "all",
                    "exclude_gate": "high_wind",
                    "alpha": 0.50,
                    "cap": 5.0,
                    "shrink_k": 100,
                    "min_rows": 50,
                }
            ],
        },
        {
            "name": "D06_E02_ramp_only_small_residual_model",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus a small HistGBM residual head only for REWS 5..12 m/s.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"disagreement_pack": True, "rews_pack": True, "calendar_pack": True},
            "postprocess": [
                {
                    "name": "ramp_5_12_small_residual",
                    "type": "small_residual_model",
                    "train_gate": "ramp_5_12",
                    "alpha": 0.50,
                    "cap": 8.0,
                    "min_rows": 500,
                    "params": {"max_iter": 140, "max_leaf_nodes": 9, "min_samples_leaf": 180, "l2_regularization": 0.30},
                }
            ],
        },
        {
            "name": "D06_E05_ramp_plus_disagreement_interaction",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus a ramp-only table using REWS x disagreement x source_argmax interactions.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"disagreement_pack": True, "rews_pack": True, "calendar_pack": True},
            "postprocess": [
                {
                    "name": "ramp_disagreement_table",
                    "type": "table_correction",
                    "group_cols": ["rews_bin", "source_disagreement_bin", "source_argmax_idx", "hour_group"],
                    "train_gate": "ramp_5_12",
                    "alpha": 0.50,
                    "cap": 5.0,
                    "shrink_k": 120,
                    "min_rows": 40,
                }
            ],
        },
        {
            "name": "D07_E01_calendar_feature_pack",
            "type": "raw_weather_residual",
            "description": "E2W baseline with April/May night/evening flags and calendar regime features in raw residual layer.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"calendar_pack": True, "disagreement_pack": True, "rews_pack": True},
        },
        {
            "name": "D07_E02_apr_may_night_evening_correction_model",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus a small correction model only for April/May hours 0..5 and 21..23.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"calendar_pack": True, "disagreement_pack": True, "rews_pack": True, "repair_availability": True},
            "postprocess": [
                {
                    "name": "apr_may_night_evening_small_residual",
                    "type": "small_residual_model",
                    "train_gate": "apr_may_night_evening",
                    "alpha": 0.45,
                    "cap": 4.0,
                    "min_rows": 200,
                    "params": {"max_iter": 100, "max_leaf_nodes": 7, "min_samples_leaf": 100, "l2_regularization": 0.35},
                }
            ],
        },
        {
            "name": "D07_E04_month_hour_table_correction",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus shrinked residual table by month x hour x REWS bin.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"calendar_pack": True, "rews_pack": True},
            "postprocess": [
                {
                    "name": "month_hour_rews_table",
                    "type": "table_correction",
                    "group_cols": ["month", "hour", "rews_bin"],
                    "train_gate": "all",
                    "alpha": 0.35,
                    "cap": 4.0,
                    "shrink_k": 160,
                    "min_rows": 35,
                }
            ],
        },
        {
            "name": "D08_E01_repair_schema_and_clipping",
            "type": "raw_weather_residual",
            "description": "E2W baseline with explicit repair/availability feature schema in the raw residual layer.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"repair_availability": True, "disagreement_pack": True, "rews_pack": True},
        },
        {
            "name": "D08_E02_availability_cap_postprocess",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus soft cap to available capacity when repair_count is high.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"repair_availability": True, "disagreement_pack": True, "rews_pack": True},
            "postprocess": [
                {
                    "name": "availability_soft_cap_margin5",
                    "type": "availability_cap",
                    "margin": 5.0,
                    "apply_only_repair_high": True,
                }
            ],
        },
        {
            "name": "D09_E02_high_wind_dip_detector",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus high-wind low-output classifier with negative-only correction.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"repair_availability": True, "disagreement_pack": True, "rews_pack": True, "calendar_pack": True},
            "postprocess": [
                {
                    "name": "high_wind_dip_detector",
                    "type": "high_wind_dip_detector",
                    "threshold": 0.85,
                    "alpha": 0.45,
                    "cap": 20.0,
                    "target_level": 10.0,
                    "min_positive": 10,
                }
            ],
        },
        {
            "name": "D09_E03_high_wind_table_correction",
            "type": "raw_weather_residual",
            "description": "E2W baseline plus negative-only high-wind residual table.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"repair_availability": True, "disagreement_pack": True, "rews_pack": True, "calendar_pack": True},
            "postprocess": [
                {
                    "name": "high_wind_negative_table",
                    "type": "table_correction",
                    "group_cols": ["rews_bin", "repair_count_clipped_0_26", "source_disagreement_bin", "hour_group"],
                    "train_gate": "high_wind",
                    "alpha": 0.50,
                    "cap": 20.0,
                    "shrink_k": 120,
                    "min_rows": 20,
                    "negative_only": True,
                }
            ],
        },
        {
            "name": "D03C_disagreement_feature_pack",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus extended source disagreement and REWS aggregate feature pack.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
            },
        },
        {
            "name": "D03C_residual_weight_disagreement050",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus mild sample weighting for source_pred_range 18..35 during raw residual training.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
            },
            "residual_sample_weight": {
                "disagreement_18_35": 0.50,
                "max_weight": 1.75,
                "normalize_mean": True,
            },
        },
        {
            "name": "D03C_residual_weight_core_ramp050",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus mild sample weighting for core ramp REWS 7..10 during raw residual training.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
                "calendar_pack": True,
            },
            "residual_sample_weight": {
                "core_ramp_7_10": 0.50,
                "ramp_5_12": 0.20,
                "max_weight": 1.80,
                "normalize_mean": True,
            },
        },
        {
            "name": "D03C_residual_weight_ramp_disagreement035",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus mild sample weighting for ramp and disagreement regimes together.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
                "calendar_pack": True,
            },
            "residual_sample_weight": {
                "core_ramp_7_10": 0.35,
                "ramp_5_12": 0.15,
                "disagreement_18_35": 0.35,
                "max_weight": 2.00,
                "normalize_mean": True,
            },
        },
        {
            "name": "D03C_disagreement_table_conservative",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus strongly shrinked table correction only inside source disagreement 18..35.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
                "calendar_pack": True,
            },
            "postprocess": [
                {
                    "name": "d03_disagreement_table_conservative",
                    "type": "table_correction",
                    "group_cols": ["source_disagreement_bin", "pred_bin", "source_argmax_idx", "rews_bin"],
                    "train_gate": "disagreement_18_35",
                    "alpha": 0.20,
                    "cap": 2.5,
                    "shrink_k": 250,
                    "min_rows": 80,
                }
            ],
        },
        {
            "name": "D03C_ramp_disagreement_table_conservative",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus conservative ramp table using REWS x disagreement x source_argmax.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
                "calendar_pack": True,
            },
            "postprocess": [
                {
                    "name": "d03_ramp_disagreement_table_conservative",
                    "type": "table_correction",
                    "group_cols": ["rews_bin", "source_disagreement_bin", "source_argmax_idx", "hour_group"],
                    "train_gate": "ramp_5_12",
                    "alpha": 0.20,
                    "cap": 2.5,
                    "shrink_k": 250,
                    "min_rows": 80,
                }
            ],
        },
        {
            "name": "D03C_ramp_small_residual_weak",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus weak, highly regularized ramp-only residual head.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
                "calendar_pack": True,
            },
            "postprocess": [
                {
                    "name": "d03_ramp_small_residual_weak",
                    "type": "small_residual_model",
                    "train_gate": "ramp_5_12",
                    "alpha": 0.15,
                    "cap": 3.0,
                    "min_rows": 700,
                    "params": {"max_iter": 100, "max_leaf_nodes": 7, "min_samples_leaf": 250, "l2_regularization": 0.50},
                }
            ],
        },
        {
            "name": "D03C_month_hour_rews_table",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus conservative month x hour x REWS residual table.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "calendar_pack": True,
                "rews_pack": True,
            },
            "postprocess": [
                {
                    "name": "d03_month_hour_rews_table",
                    "type": "table_correction",
                    "group_cols": ["month", "hour", "rews_bin"],
                    "train_gate": "all",
                    "alpha": 0.20,
                    "cap": 2.5,
                    "shrink_k": 250,
                    "min_rows": 50,
                }
            ],
        },
        {
            "name": "D03C_max_source_rescue_weak",
            "type": "raw_weather_residual",
            "description": "D03 direction fix plus very weak max-source positive rescue.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {
                "direction_schema_fix": True,
                "direction_sector": True,
                "disagreement_pack": True,
                "rews_pack": True,
            },
            "postprocess": [
                {
                    "name": "d03_max_source_rescue_weak",
                    "type": "max_source_rescue",
                    "alpha": 0.08,
                    "cap": 2.0,
                    "min_delta": 15.0,
                    "range_low": 18.0,
                    "range_high": 42.0,
                }
            ],
        },
        {
            "name": "D03HW_taper_residual_rews12_18_off",
            "type": "raw_weather_residual",
            "description": "D03 baseline with raw-weather residual gradually disabled from REWS 12 to 18 m/s.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 12.0, "end": 18.0, "floor": 0.0, "power": 1.0},
        },
        {
            "name": "D03HW_taper_residual_rews10_15_off",
            "type": "raw_weather_residual",
            "description": "D03 baseline with earlier residual taper from REWS 10 to 15 m/s.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 10.0, "end": 15.0, "floor": 0.0, "power": 1.0},
        },
        {
            "name": "GAPB01_best_gap_aware_windows",
            "type": "raw_weather_residual",
            "description": "Current 7.517-style stacker with legacy source phase windows recomputed inside continuous hourly segments.",
            "feature_set": "legacy_e2_gap_aware",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 10.0, "end": 15.0, "floor": 0.0, "power": 1.0},
        },
        {
            "name": "GAPB02_best_gap_quality_windows",
            "type": "raw_weather_residual",
            "description": "Current 7.517-style stacker with gap-aware source windows and compact segment availability/count features.",
            "feature_set": "legacy_e2_gap_quality",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 10.0, "end": 15.0, "floor": 0.0, "power": 1.0},
        },
        {
            "name": "GAPB03_best_gap_quality_raw_gap_flags",
            "type": "raw_weather_residual",
            "description": "Gap-aware stacker windows plus timestamp gap flags exposed to the raw-weather residual layer.",
            "feature_set": "legacy_e2_gap_quality",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True, "gap_flags": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 10.0, "end": 15.0, "floor": 0.0, "power": 1.0},
        },
        {
            "name": "GAPB04_best_gap_quality_drop_adjacent",
            "type": "raw_weather_residual",
            "description": "Gap-aware stacker with only the two rows directly adjacent to each >6h training gap removed from fitting.",
            "feature_set": "legacy_e2_gap_quality",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 10.0, "end": 15.0, "floor": 0.0, "power": 1.0},
            "train_fit_filter": {"gap_threshold_hours": 6.0, "drop_adjacent_only": True},
        },
        {
            "name": "GAPB05_best_gap_quality_drop_major_24h",
            "type": "raw_weather_residual",
            "description": "Gap-aware stacker with a 24h training exclusion only around major gaps longer than 24h.",
            "feature_set": "legacy_e2_gap_quality",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 10.0, "end": 15.0, "floor": 0.0, "power": 1.0},
            "train_fit_filter": {"gap_threshold_hours": 24.0, "exclude_window_hours": 24.0},
        },
        {
            "name": "D03HW_taper_residual_rews13_18_floor025",
            "type": "raw_weather_residual",
            "description": "D03 baseline with residual reduced but not fully disabled from REWS 13 to 18 m/s.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 13.0, "end": 18.0, "floor": 0.25, "power": 1.0},
        },
        {
            "name": "D03HW_taper_residual_rews12_18_soft_floor025",
            "type": "raw_weather_residual",
            "description": "D03 baseline with soft quadratic residual taper from REWS 12 to 18 m/s and 25% floor.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "rews_mean", "start": 12.0, "end": 18.0, "floor": 0.25, "power": 2.0},
        },
        {
            "name": "D03HW_taper_residual_wind120_13_18_off",
            "type": "raw_weather_residual",
            "description": "D03 baseline with residual gradually disabled from 120m wind 13 to 18 m/s.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "wind_speed_120m_mean", "start": 13.0, "end": 18.0, "floor": 0.0, "power": 1.0},
        },
        {
            "name": "D03HW_taper_residual_wind120_15_20_off",
            "type": "raw_weather_residual",
            "description": "D03 baseline with later residual taper from 120m wind 15 to 20 m/s.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "residual_taper": {"wind_col": "wind_speed_120m_mean", "start": 15.0, "end": 20.0, "floor": 0.0, "power": 1.0},
        },
        {
            "name": "D03G_gap_aware_phase",
            "type": "raw_weather_residual",
            "description": "D03 baseline with legacy E2 rolling/centered phase features recomputed inside continuous hourly segments.",
            "feature_set": "legacy_e2_gap_aware",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
        },
        {
            "name": "D03G_drop_gap_edges_adjacent",
            "type": "raw_weather_residual",
            "description": "D03 baseline trained without the two rows directly adjacent to every large timestamp gap.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 6.0, "drop_adjacent_only": True},
        },
        {
            "name": "D03G_drop_gap_edges_24h",
            "type": "raw_weather_residual",
            "description": "D03 baseline trained without rows within 24 hours around every large timestamp gap boundary.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 6.0, "exclude_window_hours": 24.0},
        },
        {
            "name": "D03G_drop_gap_edges_72h",
            "type": "raw_weather_residual",
            "description": "D03 baseline trained without rows within 72 hours around every large timestamp gap boundary.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 6.0, "exclude_window_hours": 72.0},
        },
        {
            "name": "D03G_drop_major_gap_edges_24h",
            "type": "raw_weather_residual",
            "description": "D03 baseline trained without rows within 24 hours around major gaps longer than 24 hours.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 24.0, "exclude_window_hours": 24.0},
        },
        {
            "name": "D03G_drop_major_gap_edges_72h",
            "type": "raw_weather_residual",
            "description": "D03 baseline trained without rows within 72 hours around major gaps longer than 24 hours.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 24.0, "exclude_window_hours": 72.0},
        },
        {
            "name": "D03G_drop_huge_gap_edges_72h",
            "type": "raw_weather_residual",
            "description": "D03 baseline trained without rows within 72 hours around huge gaps longer than 72 hours.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 72.0, "exclude_window_hours": 72.0},
        },
        {
            "name": "D03G_gap_aware_phase_drop_24h",
            "type": "raw_weather_residual",
            "description": "D03 baseline with gap-aware legacy phase features and 24h training exclusion around gaps.",
            "feature_set": "legacy_e2_gap_aware",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 6.0, "exclude_window_hours": 24.0},
        },
        {
            "name": "D03G_gap_aware_phase_drop_72h",
            "type": "raw_weather_residual",
            "description": "D03 baseline with gap-aware legacy phase features and 72h training exclusion around gaps.",
            "feature_set": "legacy_e2_gap_aware",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "histgbm",
            "raw_feature_options": {"direction_schema_fix": True, "direction_sector": True},
            "train_fit_filter": {"gap_threshold_hours": 6.0, "exclude_window_hours": 72.0},
        },
        {
            "name": "E2W_raw_residual_catboost_depth2_other030",
            "type": "raw_weather_residual",
            "description": "Raw-weather CatBoost depth=2 residual model on top of legacy E2K other_lambda=0.30.",
            "feature_set": "legacy_e2",
            "positive": False,
            "scale": False,
            "peak_lambda": 1.0,
            "other_peak_lambda": 0.30,
            "residual_model_name": "catboost_depth2",
        },
        {
            "name": "E2R_predmean_hard_ridge",
            "type": "predmean_hard_regime",
            "description": "Legacy E2 feature set with hard pred_mean regime-specific Ridge stackers.",
            "feature_set": "legacy_e2",
            "peak_lambda": 1.0,
        },
        {
            "name": "E2R_rews_soft_ridge",
            "type": "rews_soft_regime",
            "description": "Legacy E2 feature set with smooth REWS regime blending.",
            "feature_set": "legacy_e2",
            "peak_lambda": 1.0,
        },
        {
            "name": "E2S_source_selector_hist",
            "type": "source_selector",
            "description": "Source selector HistGradientBoostingClassifier on the legacy E2 feature set.",
            "feature_set": "legacy_e2",
            "peak_lambda": 1.0,
        },
        {
            "name": "E2N_histgbm_phase_legacy",
            "type": "nonlinear",
            "model_name": "histgbm",
            "description": "HistGradientBoostingRegressor on the legacy E2 feature set.",
            "feature_set": "legacy_e2",
            "peak_lambda": 1.0,
        },
        {
            "name": "E2N_catboost_depth2_phase_legacy",
            "type": "nonlinear",
            "model_name": "catboost_depth2",
            "description": "CatBoost depth=2 on the legacy E2 feature set.",
            "feature_set": "legacy_e2",
            "peak_lambda": 1.0,
        },
        {
            "name": "E2N_catboost_depth3_phase_legacy",
            "type": "nonlinear",
            "model_name": "catboost_depth3",
            "description": "CatBoost depth=3 on the legacy E2 feature set.",
            "feature_set": "legacy_e2",
            "peak_lambda": 1.0,
        },
    ]

    groups = {
        "eda_fixes_minimal": [
            "E00_fixed_best_reproduce",
            "D06_E01_piecewise_wind_bin_calibration",
            "D06_E02_ramp_only_small_residual_model",
            "D05_E01_disagreement_feature_pack",
            "D05_E02_disagreement_gated_residual",
            "D05_E03_max_source_rescue",
            "D07_E01_calendar_feature_pack",
            "D07_E02_apr_may_night_evening_correction_model",
            "D07_E04_month_hour_table_correction",
            "D08_E02_availability_cap_postprocess",
            "D09_E02_high_wind_dip_detector",
        ],
        "eda_fixes_all": [
            "E00_fixed_best_reproduce",
            "D02_E02_gap_flags_only",
            "D03_E01_direction_schema_fix",
            "D05_E01_disagreement_feature_pack",
            "D05_E02_disagreement_gated_residual",
            "D05_E03_max_source_rescue",
            "D06_E01_piecewise_wind_bin_calibration",
            "D06_E02_ramp_only_small_residual_model",
            "D06_E05_ramp_plus_disagreement_interaction",
            "D07_E01_calendar_feature_pack",
            "D07_E02_apr_may_night_evening_correction_model",
            "D07_E04_month_hour_table_correction",
            "D08_E01_repair_schema_and_clipping",
            "D08_E02_availability_cap_postprocess",
            "D09_E02_high_wind_dip_detector",
            "D09_E03_high_wind_table_correction",
        ],
        "d03_ramp_disagreement": [
            "D03_E01_direction_schema_fix",
            "D03C_disagreement_feature_pack",
            "D03C_residual_weight_disagreement050",
            "D03C_residual_weight_core_ramp050",
            "D03C_residual_weight_ramp_disagreement035",
            "D03C_disagreement_table_conservative",
            "D03C_ramp_disagreement_table_conservative",
            "D03C_ramp_small_residual_weak",
            "D03C_month_hour_rews_table",
            "D03C_max_source_rescue_weak",
        ],
        "d03_high_wind_taper": [
            "D03_E01_direction_schema_fix",
            "D03HW_taper_residual_rews12_18_off",
            "D03HW_taper_residual_rews10_15_off",
            "D03HW_taper_residual_rews13_18_floor025",
            "D03HW_taper_residual_rews12_18_soft_floor025",
            "D03HW_taper_residual_wind120_13_18_off",
            "D03HW_taper_residual_wind120_15_20_off",
        ],
        "gap_missing_best": [
            "D03HW_taper_residual_rews10_15_off",
            "GAPB01_best_gap_aware_windows",
            "GAPB02_best_gap_quality_windows",
            "GAPB03_best_gap_quality_raw_gap_flags",
            "GAPB04_best_gap_quality_drop_adjacent",
            "GAPB05_best_gap_quality_drop_major_24h",
        ],
        "d03_gap_hygiene": [
            "D03_E01_direction_schema_fix",
            "D03G_gap_aware_phase",
            "D03G_drop_gap_edges_adjacent",
            "D03G_drop_gap_edges_24h",
            "D03G_drop_gap_edges_72h",
            "D03G_drop_major_gap_edges_24h",
            "D03G_drop_major_gap_edges_72h",
            "D03G_drop_huge_gap_edges_72h",
            "D03G_gap_aware_phase_drop_24h",
            "D03G_gap_aware_phase_drop_72h",
        ],
    }
    if group:
        if group not in groups:
            raise ValueError(f"Unknown experiment group: {group}. Available: {sorted(groups)}")
        by_name = {s["name"]: s for s in specs}
        specs = [by_name[name] for name in groups[group] if name in by_name]

    if selected:
        selected_set = set(x.strip() for x in selected.split(",") if x.strip())
        specs = [s for s in specs if s["name"] in selected_set]
        missing = selected_set - {s["name"] for s in specs}
        if missing:
            raise ValueError(f"Unknown experiments: {sorted(missing)}")

    return specs


def append_summary(summary_path, row):
    summary_path = Path(summary_path)
    df = pd.DataFrame([row])
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        out = pd.concat([old, df], ignore_index=True)
    else:
        out = df
    out.to_csv(summary_path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sister_stack_dir", default="./data/sister_stack")
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--sources", default="competition,gfs,icon,gem")
    parser.add_argument("--experiments", default="")
    parser.add_argument(
        "--experiment_group",
        "--group",
        dest="experiment_group",
        default="",
        choices=[
            "",
            "eda_fixes_minimal",
            "eda_fixes_all",
            "d03_ramp_disagreement",
            "d03_high_wind_taper",
            "gap_missing_best",
            "d03_gap_hygiene",
        ],
        help="Convenience group for bundled experiment sets.",
    )
    parser.add_argument("--ask_lb", action="store_true")
    parser.add_argument("--skip_catboost_if_missing", action="store_true", default=True)
    parser.add_argument(
        "--no_auto_iterations",
        action="store_true",
        help="Disable probe-fit iteration selection and use the fixed historical iteration counts.",
    )
    args = parser.parse_args()

    sources = resolve_sources(args.sources)
    sister_stack_dir = resolve_sister_stack_dir(args.sister_stack_dir)
    out_dir = Path(args.out_dir) if args.out_dir else sister_stack_dir / "advanced_stacker_experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    auto_iterations = not args.no_auto_iterations

    train_df, valid_df, pred_cols = read_source_predictions(sister_stack_dir, sources)

    print(f"Loaded train rows: {len(train_df)}")
    print(f"Loaded valid rows: {len(valid_df)}")
    print(f"Sources: {sources}")
    print(f"Prediction columns: {pred_cols}")
    print(f"Auto iterations: {auto_iterations}")

    specs = experiment_specs(args.experiments, group=args.experiment_group)

    summary_path = out_dir / "advanced_stacker_summary.csv"

    for spec in specs:
        if spec["type"] == "nonlinear" and spec.get("model_name", "").startswith("catboost") and not CATBOOST_AVAILABLE:
            print(f"Skip {spec['name']}: CatBoost is not installed.")
            continue

        print("\n" + "=" * 90)
        print(f"Start experiment: {spec['name']}")
        print(spec.get("description", ""))

        try:
            diagnostics = run_experiment(
                spec=spec,
                train_df=train_df,
                valid_df=valid_df,
                pred_cols=pred_cols,
                sources=sources,
                sister_stack_dir=sister_stack_dir,
                out_root=out_dir,
                auto_iterations=auto_iterations,
            )
            print(f"Train nMAE: {diagnostics['train_nmae_pct']:.6f}")
            print(f"Submission: {diagnostics['submission_path']}")

            lb = None
            if args.ask_lb:
                raw = input("Public leaderboard score for this submission, or empty: ").strip()
                if raw:
                    lb = float(raw)

            row = {
                "experiment": spec["name"],
                "type": spec["type"],
                "feature_set": spec.get("feature_set", "current"),
                "description": spec.get("description", ""),
                "sources": ",".join(sources),
                "n_features": diagnostics["n_features"],
                "train_nmae_pct": diagnostics["train_nmae_pct"],
                "train_mae_mw": diagnostics["train_mae_mw"],
                "prediction_mean_mw": diagnostics["prediction_mean_mw"],
                "prediction_min_mw": diagnostics["prediction_min_mw"],
                "prediction_max_mw": diagnostics["prediction_max_mw"],
                "submission_path": diagnostics["submission_path"],
                "leaderboard_score_pct": lb,
                "status": "ok",
                "error": "",
            }
        except Exception as exc:
            print(f"FAILED {spec['name']}: {exc}")
            row = {
                "experiment": spec["name"],
                "type": spec.get("type", ""),
                "feature_set": spec.get("feature_set", "current"),
                "description": spec.get("description", ""),
                "sources": ",".join(sources),
                "status": "failed",
                "error": str(exc),
            }

        append_summary(summary_path, row)
        print(f"Summary updated: {summary_path}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    main()
