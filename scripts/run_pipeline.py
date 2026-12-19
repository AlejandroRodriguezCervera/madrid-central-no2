"""End-to-end pipeline: download -> panel -> estimators -> figures + results.json.

python scripts/run_pipeline.py            # uses cached raw files if present
python scripts/run_pipeline.py --offline  # skip downloads entirely
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcno2 import analysis as A  # noqa: E402
from mcno2 import config as C  # noqa: E402
from mcno2 import ingest, panel, plots  # noqa: E402


def load(offline: bool):
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    hourly_p = C.DATA_PROCESSED / "no2_hourly.parquet"
    weather_p = C.DATA_PROCESSED / "weather_hourly.parquet"
    if not hourly_p.exists():
        zips = sorted((C.DATA_RAW / "air").glob("*.zip")) if offline else ingest.download_air_quality()
        ingest.parse_air_zips(zips).to_parquet(hourly_p)
    if not weather_p.exists():
        years = range(C.PRE_START.year, C.POST_END.year + 1)
        files = sorted((C.DATA_RAW / "weather").glob("*.csv")) if offline else ingest.download_weather(years)
        ingest.parse_isd(files).to_parquet(weather_p)
    if not (C.DATA_RAW / "stations.csv").exists():
        ingest.download_stations()
    return pd.read_parquet(hourly_p), pd.read_parquet(weather_p), ingest.parse_stations()


def main(offline: bool = False):
    hourly, weather_h, stations = load(offline)
    names = dict(zip(stations["station"], stations["name"]))
    no2 = panel.daily_no2(hourly)
    weather = panel.daily_weather(weather_h)
    cal = panel.calendar_features(no2.index)
    g = panel.station_groups(no2.columns)
    logy = A.log_panel(no2)
    T, donors = C.TREATED, g["donors"]
    no2.to_csv(C.DATA_PROCESSED / "no2_daily_wide.csv.gz", float_format="%.1f")
    weather.to_csv(C.DATA_PROCESSED / "weather_daily.csv.gz", float_format="%.3f")

    res: dict = {"window": [str(C.PRE_START.date()), str(C.POST_END.date())], "n_donors": len(donors)}

    # 1. DiD
    main_did = A.did_gap(logy, weather, cal, T, donors)
    pl = A.placebo_in_space(logy, weather, cal, T, donors)
    p_did = float((np.abs(pl["beta"]) >= abs(main_did.beta)).mean())
    ring = pd.DataFrame([A.did_gap(logy, weather, cal, r, donors).__dict__ for r in g["ring"]])
    res["did"] = {
        "effect_pct": main_did.effect_pct,
        "ci95_pct": main_did.ci_pct,
        "no_controls_effect_pct": A.did_gap(logy, weather, cal, T, donors, controls=False).effect_pct,
        "fines_date_effect_pct": A.did_gap(logy, weather, cal, T, donors, start=C.MC_FINES).effect_pct,
        "placebo_p_value": p_did,
        "placebo_rank": int((pl["beta"] <= main_did.beta).sum()),
        "n_units": len(pl),
        "leave_one_out_range_pct": [float(min(x)), float(max(x))]
        if (x := [A.did_gap(logy, weather, cal, T, [d for d in donors if d != o]).effect_pct for o in donors])
        else None,
        "phases": A.did_phases(logy, weather, cal, T, donors).to_dict("records"),
        "ring": {names[r.station]: {"effect_pct": r.effect_pct, "ci95_pct": r.ci_pct} for r in ring.itertuples()},
    }

    # 2. Synthetic control
    sc, sc_pl = A.sc_placebos(logy, T, donors)
    res["synthetic_control"] = {
        "effect_pct": sc.effect_pct,
        "rmspe_pre": sc.rmspe_pre,
        "rmspe_ratio": sc.ratio,
        "p_value_rmspe_ratio": float(np.mean([p.ratio >= sc.ratio for p in sc_pl] + [True])),
        "weights": {names[k]: round(float(v), 3) for k, v in sc.weights.items() if v > 0.005},
    }

    # 3. ML counterfactual
    cf = A.ml_counterfactual(logy, weather, cal, T, donors)
    oof = A.ml_pre_oof(logy, weather, cal, T, donors)
    fake = pd.date_range("2016-01-01", "2017-11-01", freq="2MS")
    pit = A.ml_placebo_in_time(logy, weather, cal, T, donors, fake)
    res["ml"] = {
        "effect_pct": A.pct(cf["effect"].mean()),
        "effect_first_year_pct": A.pct(cf["effect"].iloc[:365].mean()),
        "pre_oof_mae_log": float(oof["effect"].abs().mean()),
        "pre_oof_bias_pct": A.pct(oof["effect"].mean()),
        "placebo_in_time_pct": {
            "min": float(pit.effect_pct.min()),
            "max": float(pit.effect_pct.max()),
            "mean": float(pit.effect_pct.mean()),
        },
    }

    # Diurnal profile and level summary
    dc = A.diurnal_change(hourly, T, donors)
    res["diurnal"] = {k: {"min_pct": float(dc[k].min()), "hour_of_min": int(dc[k].idxmin())} for k in dc}
    pre = no2.index < C.MC_START
    res["levels_ugm3"] = {
        "treated_pre": float(no2.loc[pre, T].mean()),
        "treated_post": float(no2.loc[~pre, T].mean()),
        "donors_pre": float(no2.loc[pre, donors].mean().mean()),
        "donors_post": float(no2.loc[~pre, donors].mean().mean()),
    }

    # Figures
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    plots.raw_trends(no2, g, C.FIGURES / "01_raw_trends.png")
    plots.event_study(A.adjusted_gap(logy, weather, cal, T, donors), C.FIGURES / "02_event_study.png")
    plots.synthetic_control(sc, sc_pl, C.FIGURES / "03_synthetic_control.png")
    plots.placebo_dots(pl, ring, names, C.FIGURES / "04_placebos_and_spillover.png")
    plots.ml_counterfactual(cf, oof, C.FIGURES / "05_ml_counterfactual.png")
    plots.diurnal(dc, C.FIGURES / "06_diurnal_profile.png")

    out = C.ROOT / "reports" / "results.json"
    out.write_text(json.dumps(res, indent=2, default=float, ensure_ascii=False))
    print(json.dumps(res, indent=2, default=float, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    main(ap.parse_args().offline)
