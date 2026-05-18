from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from nan_policy import (
    CORE_COLS,
    OPTIONAL_WEATHER_COLS,
    REPAIR_COL,
    TARGET_COL,
    TIME_COL,
    SourceQuality,
    apply_nan_policy,
    normalize_time,
    save_reports,
)
from nwp_cache import load_or_download_nwp

WEATHER_COLS = CORE_COLS + OPTIONAL_WEATHER_COLS
ORDER_COL = "__input_row_id"


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def parse_time_keep_order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if TIME_COL not in df.columns:
        raise ValueError(f"Missing time column {TIME_COL!r}. Columns={list(df.columns)}")
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="raise")
    return df.reset_index(drop=True)


def period_from_df(df: pd.DataFrame) -> tuple[str, str]:
    x = parse_time_keep_order(df)
    return x[TIME_COL].min().date().isoformat(), x[TIME_COL].max().date().isoformat()


def _side_columns(df: pd.DataFrame) -> list[str]:
    excluded = set([TIME_COL, TARGET_COL] + WEATHER_COLS)
    return [c for c in df.columns if c not in excluded]


def _restore_order_and_drop(df: pd.DataFrame, split: str) -> pd.DataFrame:
    out = df.copy()
    if ORDER_COL in out.columns:
        # For train we prefer chronological order for time-based CV inside the vendor code.
        # For valid/submission we must preserve original row order from valid_features.csv.
        if split == "valid":
            out = out.sort_values(ORDER_COL).reset_index(drop=True)
        out = out.drop(columns=[ORDER_COL])
    return out


def _align_external_to_reference(raw_nwp: pd.DataFrame, reference: pd.DataFrame, has_target: bool) -> pd.DataFrame:
    raw = normalize_time(raw_nwp)
    # Critical: keep reference row order. valid_features.csv is DESCENDING and the platform scores row-wise.
    ref = parse_time_keep_order(reference)
    side_cols = _side_columns(ref)
    keep_ref = [TIME_COL] + side_cols
    if has_target and TARGET_COL in ref.columns:
        keep_ref.append(TARGET_COL)
    out = ref[keep_ref].merge(raw, on=TIME_COL, how="left", sort=False)
    front = [TIME_COL]
    if has_target and TARGET_COL in out.columns:
        front.append(TARGET_COL)
    if REPAIR_COL in out.columns and REPAIR_COL not in front:
        front.append(REPAIR_COL)
    rest = [c for c in out.columns if c not in front]
    return out[front + rest]


def _prepare_competition_source(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Train chronological, valid original order. Vendor will sort internally for phase features and restore by __row_id.
    return normalize_time(train), parse_time_keep_order(valid)


def _prepare_external_source(
    model: str,
    train_ref: pd.DataFrame,
    valid_ref: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    station = cfg["station"]
    om = cfg.get("open_meteo", {})
    paths = cfg["paths"]
    variables = om.get("variables", WEATHER_COLS)
    endpoint = om.get("endpoint", "https://historical-forecast-api.open-meteo.com/v1/forecast")
    request_by = om.get("request_by", "year")
    wind_speed_unit = om.get("wind_speed_unit", "ms")
    timeout_sec = int(om.get("timeout_sec", 90))
    retries = int(om.get("retries", 3))
    sleep_sec = float(om.get("sleep_sec", 2))

    train_start, train_end = period_from_df(train_ref)
    valid_start, valid_end = period_from_df(valid_ref)

    raw_train = load_or_download_nwp(
        model=model,
        start_date=train_start,
        end_date=train_end,
        latitude=float(station["latitude"]),
        longitude=float(station["longitude"]),
        variables=variables,
        cache_dir=paths["cache_dir"],
        timezone=station.get("timezone", "UTC"),
        endpoint=endpoint,
        request_by=request_by,
        wind_speed_unit=wind_speed_unit,
        timeout_sec=timeout_sec,
        retries=retries,
        sleep_sec=sleep_sec,
    )
    raw_valid = load_or_download_nwp(
        model=model,
        start_date=valid_start,
        end_date=valid_end,
        latitude=float(station["latitude"]),
        longitude=float(station["longitude"]),
        variables=variables,
        cache_dir=paths["cache_dir"],
        timezone=station.get("timezone", "UTC"),
        endpoint=endpoint,
        request_by=request_by,
        wind_speed_unit=wind_speed_unit,
        timeout_sec=timeout_sec,
        retries=retries,
        sleep_sec=sleep_sec,
    )
    train = _align_external_to_reference(raw_train, train_ref, has_target=True)
    valid = _align_external_to_reference(raw_valid, valid_ref, has_target=False)
    return train, valid


def build_sister_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg["paths"]
    out_dir = Path(paths["out_dir"])
    prepared_dir = out_dir / "prepared"
    reports_dir = out_dir / "reports"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_raw = read_csv(paths["train_csv"]).reset_index(drop=True)
    valid_raw = read_csv(paths["valid_csv"]).reset_index(drop=True)
    train_raw[ORDER_COL] = range(len(train_raw))
    valid_raw[ORDER_COL] = range(len(valid_raw))

    npol = cfg.get("nan_policy", {})
    critical_max_missing_pct = float(npol.get("critical_max_missing_pct", 40.0))
    short_gap_limit_hours = int(npol.get("short_gap_limit_hours", 6))
    save_missing_flags = bool(npol.get("save_missing_flags", True))

    qualities: list[SourceQuality] = []
    nan_reports: list[pd.DataFrame] = []
    sources_meta: list[dict[str, Any]] = []

    for source in cfg.get("nwp_sources", ["competition_openmeteo"]):
        print(f"\nPreparing source: {source}")
        try:
            if source == "competition_openmeteo":
                train_src, valid_src = _prepare_competition_source(train_raw, valid_raw)
            else:
                train_src, valid_src = _prepare_external_source(source, train_raw, valid_raw, cfg)

            train_clean, q_train, rep_train = apply_nan_policy(
                train_src,
                source=source,
                is_train=True,
                critical_max_missing_pct=critical_max_missing_pct,
                short_gap_limit_hours=short_gap_limit_hours,
                save_missing_flags=save_missing_flags,
            )
            valid_clean, q_valid, rep_valid = apply_nan_policy(
                valid_src,
                source=source,
                is_train=False,
                critical_max_missing_pct=critical_max_missing_pct,
                short_gap_limit_hours=short_gap_limit_hours,
                save_missing_flags=save_missing_flags,
            )
            train_clean = _restore_order_and_drop(train_clean, "train")
            valid_clean = _restore_order_and_drop(valid_clean, "valid")

            qualities.extend([q_train, q_valid])
            nan_reports.extend([rep_train, rep_valid])

            is_usable = q_train.is_usable and q_valid.is_usable
            source_dir = prepared_dir / source
            source_dir.mkdir(parents=True, exist_ok=True)
            if is_usable:
                train_path = source_dir / "train.csv"
                valid_path = source_dir / "valid.csv"
                train_clean.to_csv(train_path, index=False)
                valid_clean.to_csv(valid_path, index=False)
                print(f"Prepared usable source {source}: train={train_clean.shape}, valid={valid_clean.shape}")
            else:
                train_path = None
                valid_path = None
                print(f"Skip unusable source {source}: train={q_train.reason}; valid={q_valid.reason}")

            sources_meta.append(
                {
                    "source": source,
                    "is_usable": is_usable,
                    "train_path": str(train_path) if train_path else None,
                    "valid_path": str(valid_path) if valid_path else None,
                    "train_shape": list(train_clean.shape) if is_usable else list(train_src.shape),
                    "valid_shape": list(valid_clean.shape) if is_usable else list(valid_src.shape),
                    "train_quality": q_train.__dict__,
                    "valid_quality": q_valid.__dict__,
                }
            )
        except Exception as exc:
            print(f"WARNING: source={source} failed and will be skipped. Reason: {exc}")
            sources_meta.append(
                {
                    "source": source,
                    "is_usable": False,
                    "train_path": None,
                    "valid_path": None,
                    "error": str(exc),
                }
            )

    save_reports(qualities, nan_reports, reports_dir)
    manifest = {
        "prepared_dir": str(prepared_dir),
        "sources": sources_meta,
        "usable_sources": [s["source"] for s in sources_meta if s.get("is_usable")],
    }
    with open(out_dir / "prepared_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest
