import numpy as np
import pandas as pd

from mcno2 import analysis as A
from mcno2 import config as C


def _synthetic_panel(effect=-0.2, n_donors=8, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2016-01-01", "2019-12-31", freq="D")
    common = np.sin(np.arange(len(idx)) * 2 * np.pi / 365) * 0.3 + rng.normal(0, 0.15, len(idx))
    cols = {d: 3.5 + rng.normal(0, 0.2) + common + rng.normal(0, 0.05, len(idx)) for d in range(1, n_donors + 1)}
    treated = 3.7 + common + rng.normal(0, 0.05, len(idx)) + np.where(idx >= C.MC_START, effect, 0)
    cols[C.TREATED] = treated
    logy = pd.DataFrame(cols, index=idx)
    weather = pd.DataFrame({c: rng.normal(size=len(idx)) for c in A.WEATHER_COLS}, index=idx)
    cal = pd.DataFrame(
        {
            "dow": idx.dayofweek,
            "month": idx.month,
            "holiday": 0,
            "xmas": 0,
            "doy_sin": 0.0,
            "doy_cos": 0.0,
            "august": 0,
        },
        index=idx,
    )
    return logy, weather, cal, list(range(1, n_donors + 1))


def test_did_recovers_known_effect():
    logy, w, cal, donors = _synthetic_panel(effect=-0.2)
    r = A.did_gap(logy, w, cal, C.TREATED, donors)
    assert abs(r.beta - (-0.2)) < 0.02
    assert r.ci_pct[0] < r.effect_pct < r.ci_pct[1]


def test_did_is_null_without_effect():
    logy, w, cal, donors = _synthetic_panel(effect=0.0)
    r = A.did_gap(logy, w, cal, C.TREATED, donors)
    assert r.ci_pct[0] < 0 < r.ci_pct[1]


def test_synthetic_control_weights_are_a_simplex():
    logy, _, _, donors = _synthetic_panel(effect=-0.2)
    sc = A.synthetic_control(logy, C.TREATED, donors)
    assert np.isclose(sc.weights.sum(), 1, atol=1e-6)
    assert (sc.weights >= 0).all()
    assert -22 < sc.effect_pct < -14
