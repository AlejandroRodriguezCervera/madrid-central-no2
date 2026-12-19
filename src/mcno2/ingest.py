"""Download and parse raw data.

* Madrid air quality: hourly station data from datos.madrid.es. Each row is
  one station x pollutant x day, with 24 value columns (H01..H24) and 24
  validation flags (V01..V24). Only flag "V" (validated) is kept.
* Weather: hourly METAR observations at Madrid-Barajas from NOAA ISD.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

HOURS = [f"{h:02d}" for h in range(1, 25)]
_UA = {"User-Agent": "mcno2-research/1.0"}


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
def _ckan_resources(dataset_id: str) -> list[dict]:
    r = requests.get(config.CKAN_API, params={"id": dataset_id}, headers=_UA, timeout=60)
    r.raise_for_status()
    return r.json()["result"]["resources"]


def download_air_quality(dest: Path = config.DATA_RAW / "air") -> list[Path]:
    """Download every yearly ZIP of the hourly air-quality dataset."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for res in _ckan_resources(config.AIR_DATASET_ID):
        if res.get("format", "").upper() != "ZIP":
            continue
        out = dest / Path(res["url"]).name
        if not out.exists():
            r = requests.get(res["url"], headers=_UA, timeout=300)
            r.raise_for_status()
            out.write_bytes(r.content)
        paths.append(out)
    return paths


def download_stations(dest: Path = config.DATA_RAW / "stations.csv") -> Path:
    res = next(r for r in _ckan_resources(config.STATIONS_DATASET_ID) if r["format"] == "CSV")
    r = requests.get(res["url"], headers=_UA, timeout=60)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(r.content)
    return dest


def download_weather(years: range, dest: Path = config.DATA_RAW / "weather") -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for y in years:
        out = dest / f"{config.ISD_STATION}_{y}.csv"
        if not out.exists():
            url = config.ISD_URL.format(year=y, station=config.ISD_STATION)
            r = requests.get(url, headers=_UA, timeout=300)
            r.raise_for_status()
            out.write_bytes(r.content)
        paths.append(out)
    return paths


# --------------------------------------------------------------------------
# Parse air quality
# --------------------------------------------------------------------------
def parse_air_csv(buf: io.BytesIO | str | Path, pollutant: int = config.NO2_CODE) -> pd.DataFrame:
    """Parse one Madrid hourly CSV into long format.

    Returns columns: station (int, 8-digit code), time (hour-ending
    timestamp, local time), value (float, ug/m3). Non-validated hours are
    dropped.
    """
    df = pd.read_csv(buf, sep=";", dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df[df["MAGNITUD"].astype(int) == pollutant]
    if df.empty:
        return pd.DataFrame(columns=["station", "time", "value"])

    station = df["PROVINCIA"].astype(int) * 1_000_000 + df["MUNICIPIO"].astype(int) * 1_000 + df["ESTACION"].astype(int)
    date = pd.to_datetime(
        dict(year=df["ANO"].astype(int), month=df["MES"].astype(int), day=df["DIA"].astype(int)),
        errors="coerce",  # files contain rows for e.g. 31 April, all flagged N
    )
    vals = df[[f"H{h}" for h in HOURS]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    flags = df[[f"V{h}" for h in HOURS]].to_numpy(str)
    vals = np.where(np.char.strip(flags.astype(str)) == "V", vals, np.nan)

    out = pd.DataFrame(vals, columns=range(1, 25))
    out["station"] = station.to_numpy()
    out["date"] = date.to_numpy()
    out = out.melt(id_vars=["station", "date"], var_name="hour", value_name="value")
    out = out.dropna(subset=["date", "value"])
    # H01 is the hour 00:00-01:00, so hour-ending time = date + hour.
    out["time"] = out["date"] + pd.to_timedelta(out["hour"].astype(int), unit="h")
    return out[["station", "time", "value"]]


_CSV_IN_ZIP = re.compile(r"\.csv$", re.IGNORECASE)


def parse_air_zips(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        with zipfile.ZipFile(p) as zf:
            for name in zf.namelist():
                if _CSV_IN_ZIP.search(name):
                    frames.append(parse_air_csv(io.BytesIO(zf.read(name))))
    df = pd.concat(frames, ignore_index=True)
    # Some years are published twice (monthly and yearly files): keep one.
    return df.drop_duplicates(["station", "time"]).sort_values(["station", "time"])


def parse_stations(path: Path = config.DATA_RAW / "stations.csv") -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")

    def dms(s: str) -> float:
        nums = [float(x) for x in re.findall(r"[\d.]+", str(s))]
        deg = nums[0] + nums[1] / 60 + (nums[2] if len(nums) > 2 else 0) / 3600
        return -deg if re.search(r"[OW]", str(s)) else deg

    return pd.DataFrame(
        {
            "station": df["CODIGO"].astype(int),
            "name": df["ESTACION"].str.strip(),
            "type": df["NOM_TIPO"].str.strip(),
            "lon": df["LONGITUD_ETRS89"].map(dms),
            "lat": df["LATITUD_ETRS89"].map(dms),
        }
    )


# --------------------------------------------------------------------------
# Parse weather (NOAA ISD)
# --------------------------------------------------------------------------
def _isd_field(series: pd.Series, idx: int, missing: str, scale: float) -> pd.Series:
    part = series.str.split(",", expand=True)[idx]
    val = pd.to_numeric(part, errors="coerce")
    val = val.mask(part.str.lstrip("+-").str.fullmatch(missing.lstrip("+-")))
    return val / scale


def parse_isd(paths: list[Path]) -> pd.DataFrame:
    """Hourly weather: temperature, dew point, wind speed/direction, pressure, rain."""
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype=str, usecols=lambda c: c in {"DATE", "WND", "TMP", "DEW", "SLP", "AA1"})
        out = pd.DataFrame({"time": pd.to_datetime(df["DATE"], utc=True)})
        out["wind_dir"] = _isd_field(df["WND"], 0, "999", 1)
        out["wind_speed"] = _isd_field(df["WND"], 3, "9999", 10)
        out["temp"] = _isd_field(df["TMP"], 0, "9999", 10)
        out["dew"] = _isd_field(df["DEW"], 0, "9999", 10)
        out["slp"] = _isd_field(df["SLP"], 0, "99999", 10)
        if "AA1" in df:
            aa = df["AA1"].fillna("")
            hrs = pd.to_numeric(aa.str.split(",", expand=True)[0], errors="coerce")
            mm = _isd_field(aa, 1, "9999", 10)
            out["rain_mm_per_h"] = (mm / hrs).where(hrs > 0)
        rad = np.deg2rad(out["wind_dir"])
        # Meteorological convention: direction the wind blows FROM.
        out["wind_u"] = -out["wind_speed"] * np.sin(rad)
        out["wind_v"] = -out["wind_speed"] * np.cos(rad)
        frames.append(out.drop(columns="wind_dir"))
    w = pd.concat(frames, ignore_index=True)
    w["time"] = w["time"].dt.tz_convert("Europe/Madrid").dt.tz_localize(None).dt.floor("h")
    return w.groupby("time").mean().sort_index()
