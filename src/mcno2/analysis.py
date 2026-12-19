"""Causal estimators.

All estimators work on log daily NO2, so effects read as approximate
percentage changes (reported as exp(beta) - 1).

1. Difference-in-differences on the treated-minus-donors gap, with weather and
   calendar controls and HAC (Newey-West) standard errors, plus
   placebo-in-space inference (every donor station treated as if it were
   inside the zone).
2. Synthetic control (demeaned, simplex weights) with placebo-in-space
   RMSPE-ratio p-values.
3. Machine-learning counterfactual: gradient boosting trained on the pre
   period with donor stations, weather and calendar as features. Its
   uncertainty comes from placebo-in-time runs with fake policy dates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config

WEATHER_COLS = ["temp", "temp_max", "dew", "slp", "wind_speed", "wind_u", "wind_v", "rain", "rain_any", "calm"]


def pct(beta: float) -> float:
    return float(np.expm1(beta) * 100)


def log_panel(no2: pd.DataFrame) -> pd.DataFrame:
    return np.log(no2.clip(lower=1))


def demean_pre(y: pd.DataFrame, start: pd.Timestamp = config.MC_START) -> pd.DataFrame:
    return y - y.loc[y.index < start].mean()


# --------------------------------------------------------------------------
# 1. Gap difference-in-differences
# --------------------------------------------------------------------------
@dataclass
class DiDResult:
    station: int
    beta: float
    se: float
    effect_pct: float
    ci_pct: tuple[float, float]
    n: int


def gap_series(logy: pd.DataFrame, treated: int, donors: list[int], start=config.MC_START) -> pd.Series:
    dm = demean_pre(logy[[treated, *donors]], start)
    return (dm[treated] - dm[donors].mean(axis=1)).rename("gap")


def _design(index: pd.DatetimeIndex, weather: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    X = weather.reindex(index)[WEATHER_COLS].copy()
    X = X.join(pd.get_dummies(cal.reindex(index)["dow"], prefix="dow", drop_first=True, dtype=float))
    X = X.join(pd.get_dummies(cal.reindex(index)["month"], prefix="m", drop_first=True, dtype=float))
    X = X.join(cal.reindex(index)[["holiday", "xmas"]])
    return X


def did_gap(
    logy: pd.DataFrame,
    weather: pd.DataFrame,
    cal: pd.DataFrame,
    treated: int,
    donors: list[int],
    start: pd.Timestamp = config.MC_START,
    controls: bool = True,
) -> DiDResult:
    gap = gap_series(logy, treated, donors, start).dropna()
    X = pd.DataFrame({"post": (gap.index >= start).astype(float)}, index=gap.index)
    if controls:
        X = X.join(_design(gap.index, weather, cal))
    X = sm.add_constant(X).dropna()
    y = gap.loc[X.index]
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    b, se = fit.params["post"], fit.bse["post"]
    return DiDResult(treated, float(b), float(se), pct(b), (pct(b - 1.96 * se), pct(b + 1.96 * se)), int(fit.nobs))


PHASES = {
    "Dec 2018 - mid Mar 2019 (warnings only)": ("2018-11-30", "2019-03-15"),
    "mid Mar - Jun 2019 (fines)": ("2019-03-16", "2019-06-30"),
    "Jul - Dec 2019": ("2019-07-01", "2019-12-31"),
    "Jan - Feb 2020": ("2020-01-01", "2020-02-29"),
}


def did_phases(logy, weather, cal, treated, donors, start=config.MC_START) -> pd.DataFrame:
    """Same gap regression with one dummy per post-policy phase."""
    gap = gap_series(logy, treated, donors, start).dropna()
    X = pd.DataFrame(index=gap.index)
    for name, (a, b) in PHASES.items():
        X[name] = ((gap.index >= a) & (gap.index <= b)).astype(float)
    X = sm.add_constant(X.join(_design(gap.index, weather, cal))).dropna()
    fit = sm.OLS(gap.loc[X.index], X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    rows = []
    for name in PHASES:
        b, se = fit.params[name], fit.bse[name]
        rows.append({"phase": name, "effect_pct": pct(b), "ci_low": pct(b - 1.96 * se), "ci_high": pct(b + 1.96 * se)})
    return pd.DataFrame(rows)


def adjusted_gap(logy, weather, cal, treated, donors, start=config.MC_START) -> pd.Series:
    """Gap after removing weather/calendar effects estimated on the pre period."""
    gap = gap_series(logy, treated, donors, start).dropna()
    X = sm.add_constant(_design(gap.index, weather, cal)).dropna()
    gap = gap.loc[X.index]
    pre = X.index < start
    fit = sm.OLS(gap[pre], X[pre]).fit()
    resid = gap - fit.predict(X)
    return resid.rename("adjusted_gap")


def placebo_in_space(logy, weather, cal, treated, donors, start=config.MC_START) -> pd.DataFrame:
    rows = [did_gap(logy, weather, cal, treated, donors, start).__dict__ | {"role": "treated"}]
    for d in donors:
        others = [x for x in donors if x != d]
        rows.append(did_gap(logy, weather, cal, d, others, start).__dict__ | {"role": "placebo"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Synthetic control
# --------------------------------------------------------------------------
@dataclass
class SCResult:
    station: int
    weights: pd.Series
    gap: pd.Series  # weekly treated - synthetic (log points)
    effect_pct: float
    rmspe_pre: float
    rmspe_post: float

    @property
    def ratio(self) -> float:
        return self.rmspe_post / self.rmspe_pre


def synthetic_control(logy: pd.DataFrame, treated: int, donors: list[int], start=config.MC_START) -> SCResult:
    weekly = demean_pre(logy[[treated, *donors]], start).resample("W").mean().dropna()
    pre = weekly.index < start
    y, Y = weekly[treated].to_numpy(), weekly[donors].to_numpy()
    k = len(donors)

    def loss(w):
        return np.mean((y[pre] - Y[pre] @ w) ** 2)

    res = minimize(
        loss,
        np.full(k, 1 / k),
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    w = pd.Series(res.x.clip(0), index=donors)
    gap = pd.Series(y - Y @ w.to_numpy(), index=weekly.index)
    return SCResult(
        treated,
        w.sort_values(ascending=False),
        gap,
        pct(gap[~pre].mean()),
        float(np.sqrt(np.mean(gap[pre] ** 2))),
        float(np.sqrt(np.mean(gap[~pre] ** 2))),
    )


def sc_placebos(logy, treated, donors, start=config.MC_START) -> tuple[SCResult, list[SCResult]]:
    main = synthetic_control(logy, treated, donors, start)
    placebos = [synthetic_control(logy, d, [x for x in donors if x != d], start) for d in donors]
    return main, placebos


# --------------------------------------------------------------------------
# 3. ML counterfactual
# --------------------------------------------------------------------------
def _ml_features(logy, weather, cal, donors) -> pd.DataFrame:
    X = logy[donors].add_prefix("st_")
    X["donor_mean"] = logy[donors].mean(axis=1)
    X = X.join(weather[WEATHER_COLS]).join(cal[["dow", "doy_sin", "doy_cos", "holiday", "xmas", "august"]])
    return X


def ml_counterfactual(
    logy, weather, cal, treated, donors, start=config.MC_START, horizon_days: int | None = None, seed: int = 0
) -> pd.DataFrame:
    """Train on days before `start`, predict afterwards.

    Returns a frame with actual, predicted and their difference (log points).
    """
    X = _ml_features(logy, weather, cal, donors)
    y = logy[treated]
    ok = y.notna() & X["donor_mean"].notna()
    X, y = X[ok], y[ok]
    train = X.index < start
    test = ~train
    if horizon_days is not None:
        test &= X.index < start + pd.Timedelta(days=horizon_days)
    model = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=seed,
    )
    model.fit(X[train], y[train])
    out = pd.DataFrame({"actual": y[test], "predicted": model.predict(X[test])})
    out["effect"] = out["actual"] - out["predicted"]
    return out


def ml_placebo_in_time(logy, weather, cal, treated, donors, fake_starts, horizon_days: int = 365) -> pd.DataFrame:
    """Fake policy dates inside the pre period: the 'effects' they produce
    show how much the ML counterfactual drifts by chance."""
    rows = []
    for fs in fake_starts:
        cf = ml_counterfactual(logy, weather, cal, treated, donors, fs, horizon_days)
        rows.append({"fake_start": fs, "effect_pct": pct(cf["effect"].mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Diurnal profile
# --------------------------------------------------------------------------
def diurnal_change(hourly: pd.DataFrame, treated: int, donors: list[int], start=config.MC_START) -> pd.DataFrame:
    h = hourly[(hourly["time"] >= config.PRE_START) & (hourly["time"] <= config.POST_END)]
    h = h[h["station"].isin([treated, *donors])].copy()
    h["logv"] = np.log(h["value"].clip(lower=1))
    h["hour"] = (h["time"].dt.hour - 1) % 24  # hour-ending -> hour-starting
    h["post"] = h["time"] >= start
    h["is_t"] = h["station"] == treated
    h["weekday"] = h["time"].dt.dayofweek < 5
    m = h.groupby(["weekday", "hour", "post", "is_t"])["logv"].mean().unstack("is_t")
    g = (m[True] - m[False]).unstack("post")
    return (g[True] - g[False]).apply(pct).unstack("weekday").rename(columns={True: "weekday", False: "weekend"})


def ml_pre_oof(logy, weather, cal, treated, donors, start=config.MC_START) -> pd.DataFrame:
    """Leave-one-year-out predictions over the pre period, to show the
    counterfactual model's honest fit before the policy."""
    X = _ml_features(logy, weather, cal, donors)
    y = logy[treated]
    ok = y.notna() & X["donor_mean"].notna() & (X.index < start)
    X, y = X[ok], y[ok]
    parts = []
    for yr in sorted(set(X.index.year)):
        te = X.index.year == yr
        m = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=0,
        ).fit(X[~te], y[~te])
        parts.append(pd.DataFrame({"actual": y[te], "predicted": m.predict(X[te])}))
    out = pd.concat(parts).sort_index()
    out["effect"] = out["actual"] - out["predicted"]
    return out
