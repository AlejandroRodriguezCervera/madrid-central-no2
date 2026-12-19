"""Static figures for the README (matplotlib, light theme)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

TREATED_C = "#257de0"  # blue: Plaza del Carmen
COUNTER_C = "#f47230"  # orange: counterfactual / synthetic
RING_C = "#00b894"  # aqua: spillover ring
GREY = "#b8b8b8"
TEXT = "#191919"
TEXT2 = "#666666"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": "#d0d0d0",
        "axes.labelcolor": TEXT2,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#ececec",
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def _policy_lines(ax, label=True):
    for d, txt, ha, dx in [(config.MC_START, "Zone opens", "right", -4), (config.MC_FINES, "Fines start", "left", 4)]:
        ax.axvline(d, color=TEXT2, lw=1, ls="--", zorder=1)
        if label:
            ax.annotate(
                txt,
                (d, 1),
                xycoords=("data", "axes fraction"),
                xytext=(dx, -2),
                textcoords="offset points",
                va="top",
                ha=ha,
                fontsize=8,
                color=TEXT2,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"),
            )


def _date_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def raw_trends(no2: pd.DataFrame, groups: dict, path):
    m = no2.resample("MS").mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(m.index, m[groups["donors"]].mean(axis=1), color=GREY, label="Outer stations (mean of 18)")
    ax.plot(
        m.index, m[groups["ring"]].mean(axis=1), color=RING_C, lw=1.5, label="Ring stations around the zone (mean of 5)"
    )
    ax.plot(m.index, m[config.TREATED], color=TREATED_C, label="Plaza del Carmen (inside the zone)")
    _policy_lines(ax)
    _date_axis(ax)
    ax.set_ylabel("NO$_2$, monthly mean (µg/m³)")
    ax.set_title("Monthly NO$_2$ at Madrid monitoring stations, 2014 to Feb 2020")
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def event_study(adj_gap: pd.Series, path):
    m = adj_gap.resample("MS").agg(["mean", "std", "count"])
    m["se"] = m["std"] / np.sqrt(m["count"]) * 2  # x2 widens for serial correlation within month
    eff = np.expm1(m["mean"]) * 100
    lo, hi = np.expm1(m["mean"] - 1.96 * m["se"]) * 100, np.expm1(m["mean"] + 1.96 * m["se"]) * 100
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(m.index, lo, hi, color=TREATED_C, alpha=0.15, lw=0)
    ax.plot(m.index, eff, color=TREATED_C, marker="o", ms=3)
    ax.axhline(0, color=TEXT, lw=0.8)
    _policy_lines(ax)
    _date_axis(ax)
    ax.set_ylabel("Plaza del Carmen vs outer stations (%)")
    ax.set_title("Event study: weather-adjusted NO$_2$ gap by month")
    fig.savefig(path)
    plt.close(fig)


def synthetic_control(main, placebos, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    good = [p for p in placebos if p.rmspe_pre <= 2 * main.rmspe_pre]
    for p in good:
        ax1.plot(p.gap.index, np.expm1(p.gap.rolling(4).mean()) * 100, color=GREY, lw=0.8, alpha=0.8)
    ax1.plot(main.gap.index, np.expm1(main.gap.rolling(4).mean()) * 100, color=TREATED_C, lw=2)
    ax1.axhline(0, color=TEXT, lw=0.8)
    _policy_lines(ax1)
    _date_axis(ax1)
    ax1.set_ylabel("Actual vs synthetic (%), 4-week mean")
    ax1.set_title("Synthetic control: Plaza del Carmen (blue)\nvs placebo stations (grey)")

    ratios = sorted([(p.ratio, p.station) for p in placebos] + [(main.ratio, main.station)])
    ys = np.arange(len(ratios))
    colors = [TREATED_C if s == main.station else GREY for _, s in ratios]
    ax2.barh(ys, [r for r, _ in ratios], color=colors, height=0.7)
    ax2.set_yticks(ys, [str(s)[-3:] for _, s in ratios], fontsize=7)
    ax2.set_xlabel("Post/pre RMSPE ratio")
    ax2.set_ylabel("Station code")
    ax2.set_title("How unusual is the post-policy gap?")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def placebo_dots(pl: pd.DataFrame, ring: pd.DataFrame, names: dict, path):
    d = pd.concat([pl.assign(group=pl["role"]), ring.assign(group="ring")]).sort_values("effect_pct")
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ys = np.arange(len(d))
    color = d["group"].map({"treated": TREATED_C, "placebo": GREY, "ring": RING_C})
    ax.hlines(ys, [c[0] for c in d["ci_pct"]], [c[1] for c in d["ci_pct"]], color=color, lw=1.5)
    ax.scatter(d["effect_pct"], ys, color=color, s=40, zorder=3, edgecolor="white", linewidth=1.5)
    ax.set_yticks(ys, [names.get(s, s) for s in d["station"]], fontsize=8)
    ax.axvline(0, color=TEXT, lw=0.8)
    ax.set_xlabel("Difference-in-differences estimate, % change in NO$_2$ (95% CI)")
    ax.set_title("Each station treated as if it were inside the zone")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=lab)
        for c, lab in [
            (TREATED_C, "Plaza del Carmen (treated)"),
            (RING_C, "Ring stations (spillover test)"),
            (GREY, "Outer stations (placebos)"),
        ]
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def ml_counterfactual(cf: pd.DataFrame, pre_fit: pd.DataFrame, path):
    full = pd.concat([pre_fit, cf])
    m = np.exp(full[["actual", "predicted"]]).resample("MS").mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(m.index, m["predicted"], color=COUNTER_C, label="Counterfactual (gradient boosting)")
    ax.plot(m.index, m["actual"], color=TREATED_C, label="Observed")
    post = m.index >= config.MC_START.to_period("M").to_timestamp()
    ax.fill_between(m.index[post], m["actual"][post], m["predicted"][post], color=COUNTER_C, alpha=0.15, lw=0)
    _policy_lines(ax)
    _date_axis(ax)
    ax.set_ylabel("NO$_2$ at Plaza del Carmen (µg/m³)")
    ax.set_title("Machine-learning counterfactual (out-of-fold before the policy)")
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def diurnal(dc: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(dc.index, dc["weekday"], color=TREATED_C, marker="o", ms=4, label="Weekdays")
    ax.plot(dc.index, dc["weekend"], color=COUNTER_C, marker="o", ms=4, label="Weekends")
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Change in gap vs outer stations (%)")
    ax.set_title("When during the day did NO$_2$ fall?")
    ax.legend(fontsize=9)
    fig.savefig(path)
    plt.close(fig)
