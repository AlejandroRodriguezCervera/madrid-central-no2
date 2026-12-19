import io

import numpy as np
import pandas as pd

from mcno2 import ingest, panel


def _row(station="35", mag="8", day="01", values=None, flags=None):
    values = values or [str(10 + h) for h in range(24)]
    flags = flags or ["V"] * 24
    hv = ";".join(f"{v};{f}" for v, f in zip(values, flags))
    return f"28;079;{station};{mag};28079{int(station):03d}_8_8;2019;03;{day};{hv}"


HEADER = "PROVINCIA;MUNICIPIO;ESTACION;MAGNITUD;PUNTO_MUESTREO;ANO;MES;DIA;" + ";".join(
    f"H{h:02d};V{h:02d}" for h in range(1, 25)
)


def test_parse_keeps_only_no2_and_validated_hours():
    flags = ["V"] * 23 + ["N"]
    csv = "\n".join([HEADER, _row(flags=flags), _row(mag="1")])
    out = ingest.parse_air_csv(io.StringIO(csv))
    assert len(out) == 23  # SO2 row dropped, one invalid hour dropped
    assert set(out["station"]) == {28079035}
    assert out["time"].min() == pd.Timestamp("2019-03-01 01:00")
    assert out["value"].iloc[0] == 10


def test_parse_drops_impossible_dates():
    csv = "\n".join([HEADER, _row(day="31").replace(";03;31;", ";04;31;")])
    assert ingest.parse_air_csv(io.StringIO(csv)).empty


def test_daily_mean_requires_18_hours():
    times = pd.date_range("2019-03-01 01:00", periods=24, freq="h")
    full = pd.DataFrame({"station": 1, "time": times, "value": 20.0})
    sparse = pd.DataFrame({"station": 2, "time": times[:10], "value": 50.0})
    d = panel.daily_no2(pd.concat([full, sparse]))
    assert d.loc["2019-03-01", 1] == 20.0
    assert 2 not in d.columns or np.isnan(d.loc["2019-03-01", 2])
