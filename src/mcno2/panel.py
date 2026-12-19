"""Build the daily analysis panel from hourly data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

MIN_HOURS = 18  # a day counts only with >= 18 validated hourly readings (75%)


def daily_no2(hourly: pd.DataFrame) -> pd.DataFrame:
    """Wide table: rows = date, columns = station, values = daily mean NO2."""
    h = hourly.copy()
    # Hour-ending timestamps: 00:00 belongs to the previous day.
    h["date"] = (h["time"] - pd.Timedelta(hours=1)).dt.normalize()
    g = h.groupby(["date", "station"])["value"].agg(["mean", "size"])
    g = g[g["size"] >= MIN_HOURS]["mean"].unstack("station")
    return g.loc[config.PRE_START : config.POST_END]


def daily_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    w = hourly.copy()
    w["date"] = w.index.normalize()
    d = w.groupby("date").agg(
        temp=("temp", "mean"),
        temp_max=("temp", "max"),
        dew=("dew", "mean"),
        slp=("slp", "mean"),
        wind_speed=("wind_speed", "mean"),
        wind_u=("wind_u", "mean"),
        wind_v=("wind_v", "mean"),
        rain=("rain_mm_per_h", "mean"),
    )
    # Synoptic precipitation groups are only reported a few times a day; a day
    # with no report at all is treated as dry.
    d["rain"] = (d["rain"].fillna(0) * 24).clip(lower=0)
    d["rain_any"] = (d["rain"] > 0.2).astype(int)
    # Strong stagnation proxy: calm wind + high pressure.
    d["calm"] = (d["wind_speed"] < 1.5).astype(int)
    return d.interpolate(limit=3).loc[config.PRE_START : config.POST_END]


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Day-of-week, month and national/regional holiday flags."""
    cal = pd.DataFrame(index=index)
    cal["dow"] = index.dayofweek
    cal["month"] = index.month
    cal["doy_sin"] = np.sin(2 * np.pi * index.dayofyear / 365.25)
    cal["doy_cos"] = np.cos(2 * np.pi * index.dayofyear / 365.25)
    # Fixed-date public holidays in Madrid plus the Christmas/August lulls.
    fixed = {(1, 1), (1, 6), (5, 1), (5, 2), (5, 15), (8, 15), (10, 12), (11, 1), (11, 9), (12, 6), (12, 8), (12, 25)}
    cal["holiday"] = [int((d.month, d.day) in fixed) for d in index]
    cal["xmas"] = ((index.month == 12) & (index.day >= 22) | (index.month == 1) & (index.day <= 7)).astype(int)
    cal["august"] = (index.month == 8).astype(int)
    return cal


def station_groups(columns: pd.Index) -> dict[str, list[int]]:
    donors = [s for s in columns if s != config.TREATED and s not in config.RING]
    ring = [s for s in config.RING if s in columns]
    return {"treated": [config.TREATED], "ring": ring, "donors": donors}
