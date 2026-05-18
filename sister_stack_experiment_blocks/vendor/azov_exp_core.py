from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from catboost import CatBoostRegressor, Pool
except Exception as e:  # pragma: no cover
    CatBoostRegressor = None
    Pool = None

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------- Constants --------------------
N_TURBINES_TOTAL = 26
RATED_POWER_ONE_MW = 3.465
FARM_CAPACITY_MW = N_TURBINES_TOTAL * RATED_POWER_ONE_MW  # 90.09 MW
HUB_HEIGHT_M = 84.0
ROTOR_DIAMETER_M = 132.0
ROTOR_RADIUS_M = ROTOR_DIAMETER_M / 2.0
SWEPT_AREA_M2 = 13685.0
R_AIR = 287.05
G = 9.80665
RHO_STD = 1.225
EPS = 1e-6

TARGET_COL = "Выработка. Результирующий расчет"
SUBMISSION_COL = "Выработка. Результирующий рассчет"  # intentional double 'с' as required by competition submit
TIME_COL = "METEOFORECASTHOUR_OPENM_Datetime"
REPAIR_COL = "Кол-во_ВЭУ_в_ремонте"

# Digitized SG 3.4-132 power curve from the paper figure. One turbine, kW.
V_CURVE_MS = np.array([
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25,
], dtype=float)

P_CURVE_KW = np.array([
    0, 0, 0, 45, 175, 440, 810, 1325, 1995, 2695,
    3200, 3400, 3450, 3465, 3465, 3465, 3465, 3465,
    3440, 3410, 3320, 3170, 2970, 2760, 2570, 2410,
], dtype=float)

SPEED_BINS = np.array([0, 3, 5, 6, 7, 8, 9, 10, 11, 13, 18, 25, 40], dtype=float)
DEFAULT_PHASE_COLS = [
    "baseline_mw_raw",
    "baseline_mw",
    "rews_density_corrected_speed",
    "rews_speed_mps",
    "wind_speed_80m",
    "wind_speed_120m",
]


@dataclass
class ExperimentConfig:
    name: str
    description: str
    direction_deg1000: bool = False
    baseline_calibration: str = "none"  # none|residual_bins|speed_dir_bins
    phase_features: bool = False
    no_ridge: bool = True  # kept for compatibility; current advanced experiments use no Ridge
    drop_180_features: bool = True
    baseline_source: str = "rews_density"  # rews_density|hub_density|hub_raw
    baseline_capacity: str = "active"  # active|total
    clip_mode: str = "total"  # total|available
    direction_sector_width: float = 10.0
    shrink_k: float = 80.0
    gap_context_features: bool = False
    gap_guarded_rolls: bool = False
    notes: str = ""


EXPERIMENTS: Dict[str, ExperimentConfig] = {
    "exp15_direction_deg1000": ExperimentConfig(
        name="exp15_direction_deg1000",
        description="Champion-like model + correct wind direction encoding: degrees = raw_direction * 1000.",
        direction_deg1000=True,
        baseline_calibration="none",
        phase_features=False,
    ),
    "exp16_residual_bins": ExperimentConfig(
        name="exp16_residual_bins",
        description="Champion-like model + residual-bin calibration of power-curve baseline by REWS speed bins.",
        direction_deg1000=False,
        baseline_calibration="residual_bins",
        phase_features=False,
    ),
    "exp17_direction_plus_residual_bins": ExperimentConfig(
        name="exp17_direction_plus_residual_bins",
        description="Correct direction encoding + residual-bin calibrated baseline.",
        direction_deg1000=True,
        baseline_calibration="residual_bins",
        phase_features=False,
    ),
    "exp18_speed_direction_bins": ExperimentConfig(
        name="exp18_speed_direction_bins",
        description="Speed-bin x direction-sector residual calibration with shrinkage; includes correct direction encoding.",
        direction_deg1000=True,
        baseline_calibration="speed_dir_bins",
        phase_features=False,
        direction_sector_width=10.0,
        shrink_k=100.0,
    ),
    "exp19_phase_features": ExperimentConfig(
        name="exp19_phase_features",
        description="Correct direction + residual-bin baseline + NWP phase/lead-lag features for baseline/REWS.",
        direction_deg1000=True,
        baseline_calibration="residual_bins",
        phase_features=True,
    ),
}


# -------------------- IO --------------------
def read_dataset(path: str | Path, has_target: bool = True, max_rows: Optional[int] = None) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=max_rows)
    for col in ["Unnamed: 0", ""]:
        if col in df.columns:
            df = df.drop(columns=[col])
    if TIME_COL not in df.columns:
        raise ValueError(f"Missing datetime column: {TIME_COL}")
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    if df[TIME_COL].isna().any():
        n_bad = int(df[TIME_COL].isna().sum())
        raise ValueError(f"Datetime parsing failed for {n_bad} rows")
    if has_target and TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")
    return df


def sort_with_row_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "__row_id" not in df.columns:
        df["__row_id"] = np.arange(len(df))
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    return df


def add_gap_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compact timestamp-continuity features and an internal segment id."""
    df = df.copy()
    dt = pd.to_datetime(df[TIME_COL])
    gap_before = (dt - dt.shift(1)).dt.total_seconds() / 3600.0
    gap_after = (dt.shift(-1) - dt).dt.total_seconds() / 3600.0
    segment_break = (gap_before != 1.0).fillna(True)
    segment_id = segment_break.cumsum()
    pos = df.groupby(segment_id, sort=False).cumcount()
    seg_len = df.groupby(segment_id, sort=False)[TIME_COL].transform("size")
    remaining = seg_len - pos - 1

    df["__gap_segment_id"] = segment_id.astype(int)
    df["gap_before_hours_clip24"] = gap_before.fillna(24.0).clip(0.0, 24.0)
    df["gap_after_hours_clip24"] = gap_after.fillna(24.0).clip(0.0, 24.0)
    df["has_prev_hour"] = (gap_before == 1.0).astype(float)
    df["has_next_hour"] = (gap_after == 1.0).astype(float)
    df["segment_age_hours_clip24"] = pos.astype(float).clip(0.0, 24.0)
    df["segment_remaining_hours_clip24"] = remaining.astype(float).clip(0.0, 24.0)
    df["is_segment_edge_6h"] = ((pos < 6) | (remaining < 6)).astype(float)
    return df


# -------------------- Basic physics helpers --------------------
def safe_log_ratio(v_high: pd.Series, v_low: pd.Series, h_high: float, h_low: float) -> pd.Series:
    res = pd.Series(np.nan, index=v_high.index, dtype=float)
    mask = (v_high > 0) & (v_low > 0) & v_high.notna() & v_low.notna()
    res.loc[mask] = np.log(v_high.loc[mask] / v_low.loc[mask]) / np.log(h_high / h_low)
    return res


def clipped_alpha(alpha: pd.Series, lo: float = -0.5, hi: float = 1.0) -> pd.Series:
    return alpha.clip(lower=lo, upper=hi)


def interp_power_curve(v_ms: pd.Series | np.ndarray, above_25: str = "clip") -> np.ndarray:
    v = np.asarray(v_ms, dtype=float)
    v_clip = np.clip(v, V_CURVE_MS[0], V_CURVE_MS[-1])
    p = np.interp(v_clip, V_CURVE_MS, P_CURVE_KW)
    p = np.where(v < 0, 0.0, p)
    if above_25 == "zero":
        p = np.where(v > 25.0, 0.0, p)
    elif above_25 == "nan":
        p = np.where(v > 25.0, np.nan, p)
    return p


def wind_at_height_powerlaw(df: pd.DataFrame, height_m: float) -> pd.Series:
    h = float(height_m)
    v10 = df["wind_speed_10m"].astype(float)
    v80 = df["wind_speed_80m"].astype(float)
    v120 = df["wind_speed_120m"].astype(float)

    a10_80 = clipped_alpha(df["alpha_10_80"])
    a80_120 = clipped_alpha(df["alpha_80_120"])

    if h <= 80.0:
        out = v10 * (h / 10.0) ** a10_80
        out = out.where(out.notna(), v80 * (h / 80.0) ** a80_120)
    elif h <= 120.0:
        out = v80 * (h / 80.0) ** a80_120
    else:
        # For our champion/no180 variant, extrapolate above 120 m with alpha_80_120.
        out = v120 * (h / 120.0) ** a80_120
    out = out.where(out.notna(), v120)
    out = out.where(out.notna(), v80)
    return out.clip(lower=0)


def add_rews(df: pd.DataFrame, n_slices: int = 33) -> pd.DataFrame:
    df = df.copy()
    z_offsets = np.linspace(-ROTOR_RADIUS_M, ROTOR_RADIUS_M, n_slices)
    heights = np.maximum(HUB_HEIGHT_M + z_offsets, 1.0)
    weights = np.sqrt(np.maximum(ROTOR_RADIUS_M**2 - z_offsets**2, 0.0))
    weights = weights / weights.sum()

    v3_sum = pd.Series(0.0, index=df.index, dtype=float)
    for h, w in zip(heights, weights):
        vh = wind_at_height_powerlaw(df, float(h))
        v3_sum = v3_sum + w * (vh ** 3)
    df["rews_speed_mps"] = np.power(v3_sum.clip(lower=0), 1.0 / 3.0)
    df["v_lower_tip_18m"] = wind_at_height_powerlaw(df, HUB_HEIGHT_M - ROTOR_RADIUS_M)
    df["v_upper_tip_150m"] = wind_at_height_powerlaw(df, HUB_HEIGHT_M + ROTOR_RADIUS_M)
    df["rotor_shear_tip_to_tip"] = (
        df["v_upper_tip_150m"] - df["v_lower_tip_18m"]
    ) / df["wind_speed_84m"].clip(lower=EPS)
    df["rews_minus_hub"] = df["rews_speed_mps"] - df["wind_speed_84m"]
    return df


def direction_theta_deg1000(s: pd.Series) -> pd.Series:
    # Dataset stores 0.001..0.360 where 0.270 means 270 degrees.
    return np.deg2rad((s.astype(float) * 1000.0) % 360.0)


def angular_diff_rad(a: pd.Series, b: pd.Series) -> pd.Series:
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def add_direction_deg1000_features(df: pd.DataFrame, sector_width: float = 10.0) -> pd.DataFrame:
    df = df.copy()
    for h in [10, 80, 120]:
        col = f"wind_direction_{h}m"
        if col not in df.columns:
            continue
        deg = (df[col].astype(float) * 1000.0) % 360.0
        theta = np.deg2rad(deg)
        df[f"wind_direction_{h}m_deg1000"] = deg
        df[f"theta_{h}m_deg1000"] = theta
        df[f"wind_dir_{h}m_deg1000_sin"] = np.sin(theta)
        df[f"wind_dir_{h}m_deg1000_cos"] = np.cos(theta)
        df[f"wind_sector_{h}m_{int(sector_width)}deg"] = np.floor(deg / sector_width).astype(float)

    if "theta_80m_deg1000" in df.columns:
        # Meteorological direction: direction from which wind blows.
        speed = df.get("rews_density_corrected_speed", df.get("wind_speed_84m", pd.Series(np.nan, index=df.index)))
        df["wind_u_rews_deg1000"] = -speed * np.sin(df["theta_80m_deg1000"])
        df["wind_v_rews_deg1000"] = -speed * np.cos(df["theta_80m_deg1000"])
    if "theta_10m_deg1000" in df.columns and "theta_80m_deg1000" in df.columns:
        df["directional_shear_10_80_deg1000"] = angular_diff_rad(df["theta_80m_deg1000"], df["theta_10m_deg1000"])
    if "theta_80m_deg1000" in df.columns and "theta_120m_deg1000" in df.columns:
        df["directional_shear_80_120_deg1000"] = angular_diff_rad(df["theta_120m_deg1000"], df["theta_80m_deg1000"])
    return df


def add_phase_features(df: pd.DataFrame, cols: Optional[List[str]] = None, windows: Iterable[int] = (3, 5)) -> pd.DataFrame:
    """Safe lead/lag features from NWP/physics features, not target.

    These are useful if NWP peaks are shifted by 1-2 hours. They use only weather/baseline columns from the
    supplied test file, not true generation. Disable if competition rules forbid using neighboring test rows.
    """
    df = df.copy()
    if cols is None:
        cols = DEFAULT_PHASE_COLS
    for col in cols:
        if col not in df.columns:
            continue
        for lag in [1, 2, 3]:
            df[f"{col}_lag{lag}h"] = df[col].shift(lag)
        for lead in [1, 2]:
            df[f"{col}_lead{lead}h"] = df[col].shift(-lead)
        df[f"{col}_delta1h"] = df[col] - df[col].shift(1)
        df[f"{col}_delta2h"] = df[col] - df[col].shift(2)
        for w in windows:
            df[f"{col}_roll_max_{w}h"] = df[col].rolling(w, min_periods=1).max()
            df[f"{col}_roll_min_{w}h"] = df[col].rolling(w, min_periods=1).min()
            df[f"{col}_roll_mean_{w}h"] = df[col].rolling(w, min_periods=1).mean()
    return df


# -------------------- Main feature engineering --------------------
def add_base_features(df: pd.DataFrame, config: ExperimentConfig, has_target: bool) -> pd.DataFrame:
    df = sort_with_row_id(df)
    df = df.copy()

    # Repair/capacity
    if REPAIR_COL not in df.columns:
        df[REPAIR_COL] = 0
    df["active_turbines"] = (N_TURBINES_TOTAL - df[REPAIR_COL].astype(float)).clip(lower=0, upper=N_TURBINES_TOTAL)
    df["repair_fraction"] = df[REPAIR_COL].astype(float) / N_TURBINES_TOTAL
    df["available_capacity_mw"] = df["active_turbines"] * RATED_POWER_ONE_MW
    df["farm_capacity_mw"] = FARM_CAPACITY_MW

    # Calendar
    if "month" not in df.columns:
        df["month"] = df[TIME_COL].dt.month
    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = df[TIME_COL].dt.hour
    df["dayofyear"] = df[TIME_COL].dt.dayofyear.astype(float)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_sin2"] = np.sin(4 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_cos2"] = np.cos(4 * np.pi * df["hour_of_day"] / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 366.0)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 366.0)

    if config.gap_context_features or config.gap_guarded_rolls:
        df = add_gap_context_features(df)

    # Missing flags
    for col in [
        "wind_speed_10m", "wind_speed_80m", "wind_speed_120m", "wind_speed_180m",
        "wind_direction_10m", "wind_direction_80m", "wind_direction_120m", "wind_direction_180m",
        "temperature_80m", "temperature_120m", "pressure_msl",
    ]:
        if col in df.columns:
            df[f"{col}_is_missing"] = df[col].isna().astype(int)

    # Wind shear and hub speed
    df["alpha_10_80"] = safe_log_ratio(df["wind_speed_80m"].astype(float), df["wind_speed_10m"].astype(float), 80.0, 10.0)
    df["alpha_80_120"] = safe_log_ratio(df["wind_speed_120m"].astype(float), df["wind_speed_80m"].astype(float), 120.0, 80.0)
    df["wind_speed_84m"] = df["wind_speed_80m"].astype(float) * (HUB_HEIGHT_M / 80.0) ** clipped_alpha(df["alpha_80_120"])
    df["wind_speed_84m"] = df["wind_speed_84m"].where(df["wind_speed_84m"].notna(), df["wind_speed_80m"])
    df["wind_speed_84m_2"] = df["wind_speed_84m"] ** 2
    df["wind_speed_84m_3"] = df["wind_speed_84m"] ** 3
    df["rotor_shear_proxy_80_120"] = (df["wind_speed_120m"] - df["wind_speed_80m"]) / df["wind_speed_84m"].clip(lower=EPS)
    df["wind_speed_mean_rotor_proxy"] = df[["wind_speed_80m", "wind_speed_120m"]].mean(axis=1)

    # Temperature and density
    df["temperature_84m"] = df["temperature_80m"].astype(float) + (HUB_HEIGHT_M - 80.0) * (
        df["temperature_120m"].astype(float) - df["temperature_80m"].astype(float)
    ) / (120.0 - 80.0)
    df["temp_gradient_80_120"] = (df["temperature_120m"].astype(float) - df["temperature_80m"].astype(float)) / 40.0
    p_pa = df["pressure_msl"].astype(float) * 100.0
    t_k = df["temperature_84m"] + 273.15
    df["pressure_hub_pa"] = p_pa * np.exp(-G * HUB_HEIGHT_M / (R_AIR * t_k.clip(lower=200)))
    df["air_density"] = df["pressure_hub_pa"] / (R_AIR * t_k.clip(lower=200))
    df["density_corrected_speed"] = df["wind_speed_84m"] * (df["air_density"] / RHO_STD) ** (1.0 / 3.0)

    # REWS
    df = add_rews(df)
    df["rews_density_corrected_speed"] = df["rews_speed_mps"] * (df["air_density"] / RHO_STD) ** (1.0 / 3.0)

    # Power curve variants
    df["curve_power_one_kw_density_hub"] = interp_power_curve(df["density_corrected_speed"])
    df["curve_power_one_kw_density_rews"] = interp_power_curve(df["rews_density_corrected_speed"])
    df["curve_power_one_kw_raw_hub"] = interp_power_curve(df["wind_speed_84m"])
    df["curve_power_farm_mw_active_density_rews"] = df["curve_power_one_kw_density_rews"] * df["active_turbines"] / 1000.0
    df["curve_power_farm_mw_total_density_rews"] = df["curve_power_one_kw_density_rews"] * N_TURBINES_TOTAL / 1000.0
    df["curve_power_farm_mw_active_density_hub"] = df["curve_power_one_kw_density_hub"] * df["active_turbines"] / 1000.0
    df["curve_power_farm_mw_total_density_hub"] = df["curve_power_one_kw_density_hub"] * N_TURBINES_TOTAL / 1000.0
    df["curve_power_farm_mw_active_raw_hub"] = df["curve_power_one_kw_raw_hub"] * df["active_turbines"] / 1000.0

    if config.baseline_source == "rews_density":
        p_one = df["curve_power_one_kw_density_rews"]
        speed_for_baseline = df["rews_density_corrected_speed"]
    elif config.baseline_source == "hub_density":
        p_one = df["curve_power_one_kw_density_hub"]
        speed_for_baseline = df["density_corrected_speed"]
    elif config.baseline_source == "hub_raw":
        p_one = df["curve_power_one_kw_raw_hub"]
        speed_for_baseline = df["wind_speed_84m"]
    else:
        raise ValueError(f"Unknown baseline_source: {config.baseline_source}")

    if config.baseline_capacity == "active":
        df["baseline_mw_raw"] = p_one * df["active_turbines"] / 1000.0
    elif config.baseline_capacity == "total":
        df["baseline_mw_raw"] = p_one * N_TURBINES_TOTAL / 1000.0
    else:
        raise ValueError(f"Unknown baseline_capacity: {config.baseline_capacity}")
    df["baseline_speed_mps"] = speed_for_baseline

    # Power curve zones
    v = df["baseline_speed_mps"]
    df["below_start_flag"] = (v < 3.0).astype(int)
    df["ramp_zone_flag"] = ((v >= 3.0) & (v < 10.5)).astype(int)
    df["near_rated_flag"] = ((v >= 10.5) & (v <= 18.0)).astype(int)
    df["high_wind_derating_flag"] = (v > 18.0).astype(int)
    df["above_curve_flag"] = (v > 25.0).astype(int)

    # Direction features, corrected only for selected experiments
    if config.direction_deg1000:
        df = add_direction_deg1000_features(df, sector_width=config.direction_sector_width)

    # Weather
    df["precip_total"] = df.get("rain", 0).astype(float) + df.get("showers", 0).astype(float) + df.get("snowfall", 0).astype(float)
    df["has_precip"] = (df["precip_total"] > 0).astype(int)
    df["snow_flag"] = (df.get("snowfall", 0).astype(float) > 0).astype(int)
    df["low_cloud_flag"] = (df.get("cloud_cover_low", 0).astype(float) > 0.7).astype(int)
    df["icing_risk"] = (
        (df["temperature_84m"].between(-5, 2)) &
        ((df["snow_flag"] == 1) | (df["has_precip"] == 1) | (df["low_cloud_flag"] == 1))
    ).astype(int)

    # Gusts
    df["gust_factor_10"] = df["wind_gusts_10m"].astype(float) / df["wind_speed_10m"].astype(float).clip(lower=EPS)
    df["gust_excess_10"] = df["wind_gusts_10m"].astype(float) - df["wind_speed_10m"].astype(float)
    df["gust_rews_proxy"] = df["gust_factor_10"] * df["rews_speed_mps"]

    # Rolling features from NWP/physics
    for col in ["wind_speed_84m", "rews_speed_mps", "rews_density_corrected_speed", "baseline_mw_raw"]:
        if config.gap_guarded_rolls:
            grouped = df.groupby("__gap_segment_id", sort=False)[col]
            df[f"{col}_roll_mean_3h"] = grouped.transform(lambda s: s.rolling(3, min_periods=1).mean())
            df[f"{col}_roll_std_3h"] = grouped.transform(lambda s: s.rolling(3, min_periods=2).std())
            df[f"{col}_roll_mean_24h"] = grouped.transform(lambda s: s.rolling(24, min_periods=1).mean())
            df[f"{col}_roll_std_24h"] = grouped.transform(lambda s: s.rolling(24, min_periods=2).std())
            df[f"{col}_roll_count_3h"] = grouped.transform(lambda s: s.rolling(3, min_periods=1).count())
            df[f"{col}_roll_count_24h"] = grouped.transform(lambda s: s.rolling(24, min_periods=1).count())
        else:
            df[f"{col}_roll_mean_3h"] = df[col].rolling(3, min_periods=1).mean()
            df[f"{col}_roll_std_3h"] = df[col].rolling(3, min_periods=2).std()
            df[f"{col}_roll_mean_24h"] = df[col].rolling(24, min_periods=1).mean()
            df[f"{col}_roll_std_24h"] = df[col].rolling(24, min_periods=2).std()

    if config.drop_180_features:
        drop_cols = [c for c in df.columns if "180m" in c or "120_180" in c]
        df = df.drop(columns=drop_cols, errors="ignore")

    return df


# -------------------- Baseline calibration --------------------
def speed_bin_index(speed: pd.Series | np.ndarray) -> np.ndarray:
    s = np.asarray(speed, dtype=float)
    # np.digitize gives 1..len(bins), subtract 1; clip to valid bin indices 0..n_bins-2
    idx = np.digitize(s, SPEED_BINS, right=False) - 1
    return np.clip(idx, 0, len(SPEED_BINS) - 2)


def direction_sector_index(direction_raw: pd.Series | np.ndarray, sector_width: float = 10.0) -> np.ndarray:
    deg = (np.asarray(direction_raw, dtype=float) * 1000.0) % 360.0
    n_sectors = int(round(360.0 / sector_width))
    idx = np.floor(deg / sector_width).astype(int)
    return np.clip(idx, 0, n_sectors - 1)


def fit_calibrator(df_train: pd.DataFrame, y_train: pd.Series, config: ExperimentConfig) -> Dict[str, Any]:
    cal_type = config.baseline_calibration
    residual = y_train.astype(float).values - df_train["baseline_mw_raw"].astype(float).values
    speed = df_train["baseline_speed_mps"].astype(float).values
    sidx = speed_bin_index(speed)
    n_bins = len(SPEED_BINS) - 1

    cal: Dict[str, Any] = {
        "type": cal_type,
        "speed_bins": SPEED_BINS.tolist(),
        "direction_sector_width": config.direction_sector_width,
        "shrink_k": config.shrink_k,
    }

    if cal_type == "none":
        return cal

    # Speed-bin median residuals; fallback to global median residual.
    global_med = float(np.nanmedian(residual)) if len(residual) else 0.0
    speed_corr = np.full(n_bins, global_med, dtype=float)
    speed_counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = sidx == b
        speed_counts[b] = int(mask.sum())
        if speed_counts[b] > 0:
            speed_corr[b] = float(np.nanmedian(residual[mask]))
    cal["speed_corr_mw"] = speed_corr.tolist()
    cal["speed_counts"] = speed_counts.tolist()
    cal["global_corr_mw"] = global_med

    if cal_type == "residual_bins":
        return cal

    if cal_type == "speed_dir_bins":
        if "wind_direction_80m" not in df_train.columns:
            raise ValueError("speed_dir_bins calibration requires wind_direction_80m")
        sector_width = config.direction_sector_width
        n_sectors = int(round(360.0 / sector_width))
        didx = direction_sector_index(df_train["wind_direction_80m"], sector_width)
        corr2d = np.zeros((n_bins, n_sectors), dtype=float)
        counts2d = np.zeros((n_bins, n_sectors), dtype=int)
        for b in range(n_bins):
            for d in range(n_sectors):
                mask = (sidx == b) & (didx == d)
                n = int(mask.sum())
                counts2d[b, d] = n
                if n > 0:
                    cell_med = float(np.nanmedian(residual[mask]))
                else:
                    cell_med = float(speed_corr[b])
                # Shrink toward speed-bin correction.
                w = n / (n + config.shrink_k)
                corr2d[b, d] = w * cell_med + (1.0 - w) * speed_corr[b]
        cal["speed_dir_corr_mw"] = corr2d.tolist()
        cal["speed_dir_counts"] = counts2d.tolist()
        return cal

    raise ValueError(f"Unknown baseline_calibration: {cal_type}")


def apply_calibrator(df: pd.DataFrame, calibrator: Dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    cal_type = calibrator.get("type", "none")
    if cal_type == "none":
        df["baseline_calibration_mw"] = 0.0
    else:
        speed = df["baseline_speed_mps"].astype(float).values
        sidx = speed_bin_index(speed)
        if cal_type == "residual_bins":
            corr = np.asarray(calibrator["speed_corr_mw"], dtype=float)[sidx]
            df["baseline_calibration_mw"] = corr
        elif cal_type == "speed_dir_bins":
            sector_width = float(calibrator["direction_sector_width"])
            didx = direction_sector_index(df["wind_direction_80m"], sector_width)
            corr2d = np.asarray(calibrator["speed_dir_corr_mw"], dtype=float)
            df["baseline_calibration_mw"] = corr2d[sidx, didx]
        else:
            raise ValueError(f"Unknown calibrator type: {cal_type}")
    df["baseline_mw"] = df["baseline_mw_raw"] + df["baseline_calibration_mw"]
    df["baseline_mw"] = clip_predictions(df["baseline_mw"].values, df, mode="total")
    df["calibrated_residual_proxy"] = df["baseline_mw"] - df["baseline_mw_raw"]
    return df


def apply_clip_mode(pred: np.ndarray, df: pd.DataFrame, config: ExperimentConfig) -> np.ndarray:
    return clip_predictions(pred, df, config.clip_mode)


def clip_predictions(pred: np.ndarray, df: pd.DataFrame, mode: str = "total") -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    if mode == "available":
        cap = df["available_capacity_mw"].astype(float).values
    else:
        cap = np.full(len(df), FARM_CAPACITY_MW, dtype=float)
    return np.clip(pred, 0.0, cap)


# -------------------- Model helpers --------------------
def prepare_features(df: pd.DataFrame, has_target: bool = True) -> Tuple[pd.DataFrame, List[str]]:
    # Exclude target, time, row id, diagnostic columns.
    exclude = {TARGET_COL, TIME_COL, "__row_id", "split"}
    bad_prefixes = ("pred_", "__")
    features = []
    for c in df.columns:
        if c in exclude:
            continue
        if any(c.startswith(p) for p in bad_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            features.append(c)
    X = df[features].copy()
    # CatBoost can handle NaNs; keep them. Replace infs.
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, features


def split_indices_time(df: pd.DataFrame, train_frac: float = 0.70, valid_frac: float = 0.15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    n_train = int(n * train_frac)
    n_valid = int(n * valid_frac)
    idx = np.arange(n)
    return idx[:n_train], idx[n_train:n_train+n_valid], idx[n_train+n_valid:]


def score_metrics(y_true: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mae = float(mean_absolute_error(y_true, pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, pred)))
    r2 = float(r2_score(y_true, pred)) if len(np.unique(y_true)) > 1 else float("nan")
    bias = float(np.mean(pred - y_true))
    return {
        "mae_mw": mae,
        "score_pct": mae / FARM_CAPACITY_MW * 100.0,
        "rmse_mw": rmse,
        "r2": r2,
        "bias_mw": bias,
    }


def train_catboost_residual(
    df_train: pd.DataFrame,
    df_eval: Optional[pd.DataFrame],
    features: List[str],
    iterations: int = 3000,
    learning_rate: float = 0.03,
    depth: int = 8,
    l2_leaf_reg: float = 8.0,
    random_seed: int = 42,
    early_stopping_rounds: int = 200,
    verbose: int = 200,
) -> CatBoostRegressor:
    if CatBoostRegressor is None:
        raise ImportError("catboost is not installed. Install with: pip install catboost")
    y_res = df_train[TARGET_COL].astype(float).values - df_train["baseline_mw"].astype(float).values
    train_pool = Pool(df_train[features].replace([np.inf, -np.inf], np.nan), y_res)
    eval_set = None
    if df_eval is not None and len(df_eval) > 0:
        y_eval = df_eval[TARGET_COL].astype(float).values - df_eval["baseline_mw"].astype(float).values
        eval_set = Pool(df_eval[features].replace([np.inf, -np.inf], np.nan), y_eval)
    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=random_seed,
        od_type="Iter" if eval_set is not None else None,
        od_wait=early_stopping_rounds if eval_set is not None else None,
        allow_writing_files=False,
        verbose=verbose,
    )
    model.fit(train_pool, eval_set=eval_set, use_best_model=eval_set is not None)
    return model


def predict_final(model: CatBoostRegressor, df: pd.DataFrame, features: List[str], config: ExperimentConfig) -> np.ndarray:
    X = df[features].replace([np.inf, -np.inf], np.nan)
    residual_pred = model.predict(X)
    pred = df["baseline_mw"].astype(float).values + residual_pred
    pred = apply_clip_mode(pred, df, config)
    return pred


# -------------------- Plots --------------------
def save_diagnostic_plots(out_dir: Path, df_eval: pd.DataFrame, pred: np.ndarray, feature_importance: Optional[pd.DataFrame] = None) -> None:
    import matplotlib.pyplot as plt
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    y = df_eval[TARGET_COL].astype(float).values
    t = df_eval[TIME_COL]

    # Time series last 21 days / all if short
    n = min(len(df_eval), 24 * 21)
    fig = plt.figure(figsize=(14, 5))
    plt.plot(t.iloc[-n:], y[-n:], label="actual")
    plt.plot(t.iloc[-n:], df_eval["baseline_mw"].values[-n:], label="baseline")
    plt.plot(t.iloc[-n:], pred[-n:], label="final")
    plt.xticks(rotation=30, ha="right")
    plt.title("Actual vs calibrated baseline vs final prediction")
    plt.legend()
    plt.tight_layout()
    fig.savefig(plots_dir / "timeseries_last_21d.png", dpi=150)
    plt.close(fig)

    # Scatter
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(y, pred, s=8, alpha=0.5)
    lim = [0, FARM_CAPACITY_MW]
    plt.plot(lim, lim)
    plt.xlim(lim); plt.ylim(lim)
    plt.xlabel("Actual MW")
    plt.ylabel("Predicted MW")
    plt.title("Actual vs predicted")
    plt.tight_layout()
    fig.savefig(plots_dir / "scatter_actual_vs_pred.png", dpi=150)
    plt.close(fig)

    # Error by speed bins
    err = pred - y
    tmp = pd.DataFrame({"speed": df_eval["baseline_speed_mps"].values, "abs_err": np.abs(err), "err": err})
    tmp["speed_bin"] = pd.cut(tmp["speed"], SPEED_BINS, include_lowest=True)
    by = tmp.groupby("speed_bin", observed=False).agg(mae=("abs_err", "mean"), bias=("err", "mean"), n=("err", "size")).reset_index()
    fig = plt.figure(figsize=(12, 4))
    plt.bar(np.arange(len(by)), by["mae"].values)
    plt.xticks(np.arange(len(by)), [str(x) for x in by["speed_bin"]], rotation=45, ha="right")
    plt.ylabel("MAE, MW")
    plt.title("MAE by baseline speed bin")
    plt.tight_layout()
    fig.savefig(plots_dir / "mae_by_speed_bin.png", dpi=150)
    plt.close(fig)
    by.to_csv(out_dir / "error_by_speed_bin.csv", index=False)

    if feature_importance is not None and not feature_importance.empty:
        top = feature_importance.head(30)
        fig = plt.figure(figsize=(10, 8))
        y_pos = np.arange(len(top))[::-1]
        plt.barh(y_pos, top["importance"].values[::-1])
        plt.yticks(y_pos, top["feature"].values[::-1])
        plt.title("Top feature importance")
        plt.tight_layout()
        fig.savefig(plots_dir / "feature_importance_top30.png", dpi=150)
        plt.close(fig)


# -------------------- Fit/evaluate/finalize --------------------
def fit_experiment(
    train_csv: str | Path,
    test_csv: str | Path,
    out_dir: str | Path,
    config: ExperimentConfig,
    iterations: int = 3000,
    final_iterations: int = 650,
    learning_rate: float = 0.03,
    depth: int = 8,
    l2_leaf_reg: float = 8.0,
    random_seed: int = 42,
    max_train_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
    make_plots: bool = True,
    verbose: int = 200,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_train = read_dataset(train_csv, has_target=True, max_rows=max_train_rows)
    raw_test = read_dataset(test_csv, has_target=False, max_rows=max_test_rows)
    raw_train["__row_id"] = np.arange(len(raw_train))
    raw_test["__row_id"] = np.arange(len(raw_test))

    # Base features without target-derived calibration.
    feat_train = add_base_features(raw_train, config=config, has_target=True)
    feat_test = add_base_features(raw_test, config=config, has_target=False)

    tr_idx, va_idx, te_idx = split_indices_time(feat_train)
    splits = {
        "train": tr_idx,
        "valid": va_idx,
        "test": te_idx,
    }

    # Holdout calibrator must be fitted only on holdout train slice.
    cal_holdout = fit_calibrator(feat_train.iloc[tr_idx], feat_train.iloc[tr_idx][TARGET_COL], config)
    feat_train_holdout = apply_calibrator(feat_train, cal_holdout)
    if config.phase_features:
        feat_train_holdout = add_phase_features(feat_train_holdout)

    # Prepare feature list after calibration/phase.
    _, features = prepare_features(feat_train_holdout, has_target=True)

    # Train holdout model with valid early stopping.
    holdout_model = train_catboost_residual(
        feat_train_holdout.iloc[tr_idx],
        feat_train_holdout.iloc[va_idx],
        features=features,
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=random_seed,
        early_stopping_rounds=200,
        verbose=verbose,
    )
    best_iteration = holdout_model.get_best_iteration()
    if best_iteration is None or best_iteration <= 0:
        best_iteration = iterations

    # Holdout predictions and metrics.
    metrics: Dict[str, Any] = {}
    pred_holdout_all = np.full(len(feat_train_holdout), np.nan)
    for name, idx in splits.items():
        df_part = feat_train_holdout.iloc[idx]
        pred_base = clip_predictions(df_part["baseline_mw"].values, df_part, mode=config.clip_mode)
        pred_final = predict_final(holdout_model, df_part, features, config)
        pred_holdout_all[idx] = pred_final
        y_part = df_part[TARGET_COL].astype(float).values
        metrics[f"baseline_{name}"] = score_metrics(y_part, pred_base)
        metrics[f"final_{name}"] = score_metrics(y_part, pred_final)

    # Feature importance from holdout model.
    try:
        fi = pd.DataFrame({
            "feature": features,
            "importance": holdout_model.get_feature_importance(Pool(feat_train_holdout.iloc[va_idx][features], feat_train_holdout.iloc[va_idx][TARGET_COL] - feat_train_holdout.iloc[va_idx]["baseline_mw"])),
        }).sort_values("importance", ascending=False)
    except Exception:
        fi = pd.DataFrame({"feature": features, "importance": np.nan})
    fi.to_csv(out_dir / "feature_importance_holdout.csv", index=False)

    holdout_pred_df = feat_train_holdout[[TIME_COL, TARGET_COL, "baseline_mw_raw", "baseline_calibration_mw", "baseline_mw", "baseline_speed_mps", "available_capacity_mw", REPAIR_COL]].copy()
    holdout_pred_df["split"] = ""
    for name, idx in splits.items():
        holdout_pred_df.loc[holdout_pred_df.index[idx], "split"] = name
    holdout_pred_df["pred_final_mw"] = pred_holdout_all
    holdout_pred_df["residual_true_mw"] = holdout_pred_df[TARGET_COL] - holdout_pred_df["baseline_mw"]
    holdout_pred_df.to_csv(out_dir / "holdout_predictions.csv", index=False)

    if make_plots:
        save_diagnostic_plots(out_dir, feat_train_holdout.iloc[te_idx], pred_holdout_all[te_idx], fi)

    # Fit final calibrator on full train and final model on full train.
    cal_final = fit_calibrator(feat_train, feat_train[TARGET_COL], config)
    feat_train_final = apply_calibrator(feat_train, cal_final)
    feat_test_final = apply_calibrator(feat_test, cal_final)
    if config.phase_features:
        feat_train_final = add_phase_features(feat_train_final)
        feat_test_final = add_phase_features(feat_test_final)

    # Align feature list exactly to train final feature columns.
    _, final_features = prepare_features(feat_train_final, has_target=True)
    # If phase leads/lags create same columns in test, ensure missing columns filled.
    for c in final_features:
        if c not in feat_test_final.columns:
            feat_test_final[c] = np.nan
    # Drop unexpected not important.

    final_model = train_catboost_residual(
        feat_train_final,
        None,
        features=final_features,
        iterations=final_iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=random_seed,
        early_stopping_rounds=0,
        verbose=verbose,
    )
    pred_test = predict_final(final_model, feat_test_final, final_features, config)
    # Restore original test row order.
    test_out = feat_test_final[["__row_id", TIME_COL, "baseline_mw_raw", "baseline_calibration_mw", "baseline_mw", "baseline_speed_mps", "available_capacity_mw", REPAIR_COL]].copy()
    test_out["prediction_mw"] = pred_test
    test_out = test_out.sort_values("__row_id").reset_index(drop=True)

    submission = pd.DataFrame({SUBMISSION_COL: test_out["prediction_mw"].values})
    submission.to_csv(out_dir / "submission.csv", index=False)
    test_out.to_csv(out_dir / "test_predictions_full.csv", index=False)

    # Save artifacts.
    final_model.save_model(str(out_dir / "catboost_final_model.cbm"))
    with open(out_dir / "calibrator_final.pkl", "wb") as f:
        pickle.dump(cal_final, f)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, ensure_ascii=False, indent=2)
    with open(out_dir / "features.json", "w", encoding="utf-8") as f:
        json.dump(final_features, f, ensure_ascii=False, indent=2)

    diagnostics = {
        "experiment": asdict(config),
        "n_train_rows": int(len(raw_train)),
        "n_test_rows": int(len(raw_test)),
        "holdout_best_iteration": int(best_iteration),
        "final_iterations": int(final_iterations),
        "n_features": int(len(final_features)),
        "metrics": metrics,
        "submission_path": str(out_dir / "submission.csv"),
        "prediction_min_mw": float(np.nanmin(test_out["prediction_mw"])),
        "prediction_max_mw": float(np.nanmax(test_out["prediction_mw"])),
        "prediction_mean_mw": float(np.nanmean(test_out["prediction_mw"])),
        "prediction_na_count": int(test_out["prediction_mw"].isna().sum()),
        "prediction_above_9009_count": int((test_out["prediction_mw"] > FARM_CAPACITY_MW + 1e-9).sum()),
        "prediction_below_0_count": int((test_out["prediction_mw"] < -1e-9).sum()),
        "submission_rows_match_test": bool(len(submission) == len(raw_test)),
        "submission_columns": list(submission.columns),
    }
    with open(out_dir / "metrics_and_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    # Compact metrics CSV.
    rows = []
    for k, m in metrics.items():
        method, split = k.rsplit("_", 1)
        rows.append({"method": method, "split": split, **m})
    pd.DataFrame(rows).to_csv(out_dir / "metrics_summary.csv", index=False)

    return diagnostics


def load_predict_saved(model_dir: str | Path, test_csv: str | Path, out_dir: str | Path, max_test_rows: Optional[int] = None) -> Dict[str, Any]:
    if CatBoostRegressor is None:
        raise ImportError("catboost is not installed. Install with: pip install catboost")
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        config = ExperimentConfig(**json.load(f))
    with open(model_dir / "features.json", "r", encoding="utf-8") as f:
        features = json.load(f)
    with open(model_dir / "calibrator_final.pkl", "rb") as f:
        calibrator = pickle.load(f)
    model = CatBoostRegressor()
    model.load_model(str(model_dir / "catboost_final_model.cbm"))

    raw_test = read_dataset(test_csv, has_target=False, max_rows=max_test_rows)
    raw_test["__row_id"] = np.arange(len(raw_test))
    feat_test = add_base_features(raw_test, config=config, has_target=False)
    feat_test = apply_calibrator(feat_test, calibrator)
    if config.phase_features:
        feat_test = add_phase_features(feat_test)
    for c in features:
        if c not in feat_test.columns:
            feat_test[c] = np.nan
    pred = predict_final(model, feat_test, features, config)
    test_out = feat_test[["__row_id", TIME_COL, "baseline_mw_raw", "baseline_calibration_mw", "baseline_mw", "baseline_speed_mps", "available_capacity_mw", REPAIR_COL]].copy()
    test_out["prediction_mw"] = pred
    test_out = test_out.sort_values("__row_id").reset_index(drop=True)
    submission = pd.DataFrame({SUBMISSION_COL: test_out["prediction_mw"].values})
    submission.to_csv(out_dir / "submission.csv", index=False)
    test_out.to_csv(out_dir / "test_predictions_full.csv", index=False)
    diag = {
        "model_dir": str(model_dir),
        "submission_path": str(out_dir / "submission.csv"),
        "n_rows": int(len(submission)),
        "prediction_min_mw": float(np.nanmin(test_out["prediction_mw"])),
        "prediction_max_mw": float(np.nanmax(test_out["prediction_mw"])),
        "prediction_mean_mw": float(np.nanmean(test_out["prediction_mw"])),
        "prediction_na_count": int(test_out["prediction_mw"].isna().sum()),
        "submission_columns": list(submission.columns),
    }
    with open(out_dir / "prediction_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
    return diag
