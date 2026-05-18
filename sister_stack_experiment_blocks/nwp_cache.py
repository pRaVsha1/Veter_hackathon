from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import pandas as pd
import requests


@dataclass(frozen=True)
class NWPRequest:
    model: str
    latitude: float
    longitude: float
    start_date: str
    end_date: str
    variables: tuple[str, ...]
    timezone: str = "UTC"
    endpoint: str = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    wind_speed_unit: str = "ms"


def _date(value: str | date | pd.Timestamp) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    return pd.to_datetime(value).date()


def iter_date_chunks(start_date: str, end_date: str, request_by: str = "year") -> Iterator[tuple[str, str]]:
    """Yield inclusive date chunks. `request_by` is year, quarter, or full."""
    start = _date(start_date)
    end = _date(end_date)
    if start > end:
        raise ValueError(f"start_date > end_date: {start} > {end}")

    if request_by == "full":
        yield start.isoformat(), end.isoformat()
        return

    cur = start
    while cur <= end:
        if request_by == "year":
            chunk_end = date(cur.year, 12, 31)
        elif request_by == "quarter":
            q = (cur.month - 1) // 3
            end_month = (q + 1) * 3
            if end_month == 12:
                chunk_end = date(cur.year, 12, 31)
            else:
                chunk_end = date(cur.year, end_month + 1, 1) - timedelta(days=1)
        else:
            raise ValueError(f"Unsupported request_by={request_by!r}")
        chunk_end = min(chunk_end, end)
        yield cur.isoformat(), chunk_end.isoformat()
        cur = chunk_end + timedelta(days=1)


def request_cache_key(req: NWPRequest) -> str:
    payload = {
        "model": req.model,
        "latitude": round(float(req.latitude), 8),
        "longitude": round(float(req.longitude), 8),
        "start_date": req.start_date,
        "end_date": req.end_date,
        "variables": list(req.variables),
        "timezone": req.timezone,
        "endpoint": req.endpoint,
        "wind_speed_unit": req.wind_speed_unit,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def cache_path(cache_dir: str | Path, req: NWPRequest) -> Path:
    key = request_cache_key(req)
    folder = Path(cache_dir) / "raw_nwp" / req.model
    return folder / f"{req.start_date}_{req.end_date}_{key}.csv.gz"


def _download_one(req: NWPRequest, timeout_sec: int = 90, retries: int = 3, sleep_sec: float = 2.0) -> pd.DataFrame:
    params = {
        "latitude": req.latitude,
        "longitude": req.longitude,
        "start_date": req.start_date,
        "end_date": req.end_date,
        "hourly": ",".join(req.variables),
        "models": req.model,
        "timezone": req.timezone,
        "wind_speed_unit": req.wind_speed_unit,
    }
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(req.endpoint, params=params, timeout=timeout_sec)
            if response.status_code >= 400:
                try:
                    payload = response.json()
                    reason = payload.get("reason", payload)
                except Exception:
                    reason = response.text[:800]
                raise RuntimeError(f"HTTP {response.status_code}: {reason}")
            payload = response.json()
            if "hourly" not in payload:
                raise RuntimeError(f"No 'hourly' in API response: {payload}")
            df = pd.DataFrame(payload["hourly"])
            if "time" not in df.columns:
                raise RuntimeError(f"No 'time' column in hourly response. Columns: {list(df.columns)}")
            df = df.rename(columns={"time": "METEOFORECASTHOUR_OPENM_Datetime"})
            df["METEOFORECASTHOUR_OPENM_Datetime"] = pd.to_datetime(df["METEOFORECASTHOUR_OPENM_Datetime"])
            return df.sort_values("METEOFORECASTHOUR_OPENM_Datetime").reset_index(drop=True)
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(sleep_sec * attempt)
    raise RuntimeError(f"Failed to fetch model={req.model} {req.start_date}..{req.end_date}: {last_error}")


def load_or_download_nwp(
    model: str,
    start_date: str,
    end_date: str,
    latitude: float,
    longitude: float,
    variables: Sequence[str],
    cache_dir: str | Path,
    timezone: str = "UTC",
    endpoint: str = "https://historical-forecast-api.open-meteo.com/v1/forecast",
    request_by: str = "year",
    wind_speed_unit: str = "ms",
    timeout_sec: int = 90,
    retries: int = 3,
    sleep_sec: float = 2.0,
    force: bool = False,
) -> pd.DataFrame:
    """Download NWP data with persistent CSV.GZ cache.

    The cache key includes model, date interval, variables, coordinates, timezone, endpoint, and wind unit.
    """
    frames: list[pd.DataFrame] = []
    cache_dir = Path(cache_dir)
    for chunk_start, chunk_end in iter_date_chunks(start_date, end_date, request_by=request_by):
        req = NWPRequest(
            model=model,
            latitude=latitude,
            longitude=longitude,
            start_date=chunk_start,
            end_date=chunk_end,
            variables=tuple(variables),
            timezone=timezone,
            endpoint=endpoint,
            wind_speed_unit=wind_speed_unit,
        )
        path = cache_path(cache_dir, req)
        meta_path = path.with_suffix(path.suffix + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists() and not force:
            df = pd.read_csv(path, compression="gzip", parse_dates=["METEOFORECASTHOUR_OPENM_Datetime"])
        else:
            print(f"Downloading {model}: {chunk_start}..{chunk_end}")
            df = _download_one(req, timeout_sec=timeout_sec, retries=retries, sleep_sec=sleep_sec)
            df.to_csv(path, index=False, compression="gzip")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(req.__dict__, f, ensure_ascii=False, indent=2)
        frames.append(df)

    if not frames:
        raise RuntimeError(f"No chunks produced for model={model}")
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates("METEOFORECASTHOUR_OPENM_Datetime").sort_values("METEOFORECASTHOUR_OPENM_Datetime")
    return out.reset_index(drop=True)
