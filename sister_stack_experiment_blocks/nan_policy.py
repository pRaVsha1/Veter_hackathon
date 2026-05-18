from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

TIME_COL = "METEOFORECASTHOUR_OPENM_Datetime"
TARGET_COL = "Выработка. Результирующий расчет"
REPAIR_COL = "Кол-во_ВЭУ_в_ремонте"

CORE_COLS = [
    "wind_speed_10m",
    "wind_speed_80m",
    "wind_speed_120m",
    "wind_direction_10m",
    "wind_direction_80m",
    "wind_direction_120m",
    "temperature_80m",
    "temperature_120m",
    "pressure_msl",
    "wind_gusts_10m",
]

OPTIONAL_WEATHER_COLS = [
    "wind_speed_180m",
    "wind_direction_180m",
    "rain",
    "showers",
    "snowfall",
    "cloud_cover_low",
]

DIRECTION_COLS = [
    "wind_direction_10m",
    "wind_direction_80m",
    "wind_direction_120m",
    "wind_direction_180m",
]

PRECIP_COLS = ["rain", "showers", "snowfall"]


@dataclass
class SourceQuality:
    source: str
    is_usable: bool
    reason: str
    rows: int
    failed_columns: list[str]
    missing_pct_by_core_col: dict[str, float]


def normalize_time(df: pd.DataFrame, time_col: str = TIME_COL) -> pd.DataFrame:
    df = df.copy()
    if time_col not in df.columns:
        # common fallback from Open-Meteo/raw scripts
        for candidate in ["time", "datetime", "date", "Дата", "Дата и время"]:
            if candidate in df.columns:
                df = df.rename(columns={candidate: time_col})
                break
    if time_col not in df.columns:
        raise ValueError(f"Missing time column {time_col!r}. Columns: {list(df.columns)}")
    df[time_col] = pd.to_datetime(df[time_col], errors="raise")
    return df.sort_values(time_col).drop_duplicates(time_col).reset_index(drop=True)


def ensure_columns(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
    return df


def normalize_external_units(df: pd.DataFrame) -> pd.DataFrame:
    """Convert external Open-Meteo units to the raw competition convention expected by azov_exp_core.

    The colleague model interprets wind direction as raw value 0.001..0.360 and multiplies it by 1000.
    Open-Meteo returns direction in degrees. Therefore external directions > 1 are divided by 1000.

    Open-Meteo cloud_cover_low is usually 0..100 percent. The colleague model threshold uses 0.7, so
    external cloud cover > 1 is divided by 100 to become 0..1.
    """
    df = df.copy()
    for col in DIRECTION_COLS:
        if col in df.columns:
            x = pd.to_numeric(df[col], errors="coerce")
            max_abs = x.abs().max(skipna=True)
            if pd.notna(max_abs) and max_abs > 1.0:
                df[col] = (x % 360.0) / 1000.0
            else:
                df[col] = x

    if "cloud_cover_low" in df.columns:
        x = pd.to_numeric(df["cloud_cover_low"], errors="coerce")
        max_val = x.max(skipna=True)
        if pd.notna(max_val) and max_val > 1.0:
            x = x / 100.0
        df["cloud_cover_low"] = x.clip(lower=0.0, upper=1.0)

    return df


def quality_check_source(
    df: pd.DataFrame,
    source: str,
    critical_max_missing_pct: float = 40.0,
    core_cols: Sequence[str] = CORE_COLS,
) -> SourceQuality:
    df = normalize_time(df)
    missing: dict[str, float] = {}
    failed: list[str] = []
    for col in core_cols:
        if col not in df.columns:
            missing[col] = 100.0
            failed.append(col)
            continue
        pct = float(pd.to_numeric(df[col], errors="coerce").isna().mean() * 100.0)
        missing[col] = round(pct, 6)
        if pct >= 100.0 or pct > critical_max_missing_pct:
            failed.append(col)
    if failed:
        return SourceQuality(
            source=source,
            is_usable=False,
            reason=f"critical columns exceed missing threshold {critical_max_missing_pct}%: {failed}",
            rows=int(len(df)),
            failed_columns=failed,
            missing_pct_by_core_col=missing,
        )
    return SourceQuality(
        source=source,
        is_usable=True,
        reason="ok",
        rows=int(len(df)),
        failed_columns=[],
        missing_pct_by_core_col=missing,
    )


def _interpolate_numeric_time(df: pd.DataFrame, col: str, limit: int) -> pd.Series:
    s = pd.to_numeric(df[col], errors="coerce")
    # Works on row order; rows are hourly after source alignment. We do not create fake target rows.
    s = s.interpolate(method="linear", limit=limit, limit_direction="both")
    if s.isna().any():
        s = s.ffill().bfill()
    if s.isna().any():
        arr = s.to_numpy(dtype=float)
        finite = np.isfinite(arr)
        med = float(np.nanmedian(arr[finite])) if finite.any() else 0.0
        s = s.fillna(med)
    return s


def _direction_to_degrees(raw: pd.Series) -> pd.Series:
    x = pd.to_numeric(raw, errors="coerce")
    max_abs = x.abs().max(skipna=True)
    if pd.notna(max_abs) and max_abs <= 1.0:
        return (x * 1000.0) % 360.0
    return x % 360.0


def _degrees_to_raw_deg1000(deg: pd.Series) -> pd.Series:
    return (deg % 360.0) / 1000.0


def _interpolate_direction(df: pd.DataFrame, col: str, limit: int) -> pd.Series:
    deg = _direction_to_degrees(df[col])
    rad = np.deg2rad(deg)
    sin_s = pd.Series(np.sin(rad), index=df.index).where(deg.notna())
    cos_s = pd.Series(np.cos(rad), index=df.index).where(deg.notna())
    tmp = pd.DataFrame({"sin": sin_s, "cos": cos_s})
    tmp["sin"] = tmp["sin"].interpolate(limit=limit, limit_direction="both").ffill().bfill().fillna(0.0)
    tmp["cos"] = tmp["cos"].interpolate(limit=limit, limit_direction="both").ffill().bfill().fillna(1.0)
    out_rad = np.arctan2(tmp["sin"], tmp["cos"])
    out_deg = (np.rad2deg(out_rad) + 360.0) % 360.0
    return _degrees_to_raw_deg1000(pd.Series(out_deg, index=df.index))


def apply_nan_policy(
    df: pd.DataFrame,
    source: str,
    is_train: bool,
    critical_max_missing_pct: float = 40.0,
    short_gap_limit_hours: int = 6,
    save_missing_flags: bool = True,
) -> tuple[pd.DataFrame, SourceQuality, pd.DataFrame]:
    """Validate and impute raw NWP inputs before the colleague model creates lag/lead features.

    We intentionally do not fill NaNs created later by phase lag/lead/window features. CatBoost handles those.
    """
    df = normalize_time(df)
    df = ensure_columns(df, CORE_COLS + OPTIONAL_WEATHER_COLS + [REPAIR_COL])
    df = normalize_external_units(df)
    df = df.replace([np.inf, -np.inf], np.nan)

    report_rows = []
    for col in [c for c in CORE_COLS + OPTIONAL_WEATHER_COLS + [REPAIR_COL] if c in df.columns]:
        report_rows.append(
            {
                "source": source,
                "is_train": bool(is_train),
                "column": col,
                "nan_before": int(pd.to_numeric(df[col], errors="coerce").isna().sum()) if col != REPAIR_COL else int(df[col].isna().sum()),
                "nan_before_pct": float(df[col].isna().mean() * 100.0),
            }
        )

    quality = quality_check_source(df, source=source, critical_max_missing_pct=critical_max_missing_pct)
    if not quality.is_usable:
        return df, quality, pd.DataFrame(report_rows)

    # Missing flags are preserved before imputation.
    if save_missing_flags:
        for col in CORE_COLS + OPTIONAL_WEATHER_COLS:
            if col in df.columns:
                df[f"{col}_was_nan_raw"] = df[col].isna().astype("int8")

    # Direction columns use circular interpolation and are returned to raw deg1000 convention.
    for col in DIRECTION_COLS:
        if col in df.columns:
            df[col] = _interpolate_direction(df, col, limit=short_gap_limit_hours)

    # Core numeric weather. Fill all residual NaNs because physical baseline cannot compute with raw NaNs.
    numeric_impute_cols = [
        "wind_speed_10m",
        "wind_speed_80m",
        "wind_speed_120m",
        "wind_speed_180m",
        "temperature_80m",
        "temperature_120m",
        "pressure_msl",
        "wind_gusts_10m",
        "cloud_cover_low",
    ]
    for col in numeric_impute_cols:
        if col in df.columns:
            df[col] = _interpolate_numeric_time(df, col, limit=short_gap_limit_hours)

    # Precipitation: absent in NWP is safer as 0 than as undefined baseline input.
    for col in PRECIP_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    if "cloud_cover_low" in df.columns:
        df["cloud_cover_low"] = pd.to_numeric(df["cloud_cover_low"], errors="coerce").fillna(0.0).clip(0.0, 1.0)

    if REPAIR_COL in df.columns:
        df[REPAIR_COL] = pd.to_numeric(df[REPAIR_COL], errors="coerce").fillna(0.0).clip(lower=0, upper=26)

    # Target is not imputed. If train has target NaN, drop those rows.
    if is_train and TARGET_COL in df.columns:
        before = len(df)
        df = df[df[TARGET_COL].notna()].reset_index(drop=True)
        dropped = before - len(df)
        if dropped:
            report_rows.append(
                {
                    "source": source,
                    "is_train": bool(is_train),
                    "column": TARGET_COL,
                    "nan_before": int(dropped),
                    "nan_before_pct": float(dropped / max(before, 1) * 100.0),
                }
            )

    after_rows = []
    for col in [c for c in CORE_COLS + OPTIONAL_WEATHER_COLS + [REPAIR_COL] if c in df.columns]:
        after_rows.append(
            {
                "source": source,
                "is_train": bool(is_train),
                "column": col,
                "nan_after": int(pd.to_numeric(df[col], errors="coerce").isna().sum()) if col != REPAIR_COL else int(df[col].isna().sum()),
                "nan_after_pct": float(df[col].isna().mean() * 100.0),
            }
        )
    before_report = pd.DataFrame(report_rows)
    after_report = pd.DataFrame(after_rows)
    report = before_report.merge(after_report, on=["source", "is_train", "column"], how="outer")
    return df, quality, report


def save_reports(source_qualities: list[SourceQuality], nan_reports: list[pd.DataFrame], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    q_rows = []
    for q in source_qualities:
        row = {
            "source": q.source,
            "is_usable": q.is_usable,
            "reason": q.reason,
            "rows": q.rows,
            "failed_columns": ";".join(q.failed_columns),
        }
        row.update({f"missing_pct__{k}": v for k, v in q.missing_pct_by_core_col.items()})
        q_rows.append(row)
    pd.DataFrame(q_rows).to_csv(out / "source_quality.csv", index=False)
    if nan_reports:
        pd.concat(nan_reports, ignore_index=True).to_csv(out / "nan_policy_report.csv", index=False)
