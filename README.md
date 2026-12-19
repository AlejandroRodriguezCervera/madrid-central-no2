# Did Madrid Central cut air pollution? A causal analysis of NO₂

![CI](https://github.com/AlejandroRodriguezCervera/madrid-central-no2/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Madrid Central** was a low-emission zone that closed the historic centre of Madrid to most private car traffic from **30 November 2018** (fines from 16 March 2019). This project estimates how much it changed nitrogen dioxide (NO₂) inside the zone, using 4 million hourly readings from the city's open air-quality network and three independent causal-inference methods.

> **Result:** NO₂ at the only monitoring station inside the zone fell by **about 15%** (≈ 6-7 µg/m³) relative to a weather-adjusted counterfactual over the first 15 months. Three methods agree (−14%, −16%, −18%). The effect peaked at **−31%** in the first months of fines and settled at **around −5%** from July 2019. There is **no sign of traffic displacement** to the zone's edge.

![Event study](reports/figures/02_event_study.png)

---

## Why this is hard

* **One treated unit.** Plaza del Carmen is the only one of Madrid's 24 NO₂ stations inside the perimeter. There is no cross-section of treated stations to average over.
* **Weather dominates.** Day-to-day NO₂ swings by a factor of 3 with wind, rain and thermal inversions. A naive before/after comparison mostly measures the weather.
* **Everything else changes too.** Fleet renewal, the city-wide pollution protocol and economic cycles all move NO₂ at every station at once.
* **COVID-19.** The March 2020 lockdown would swamp any policy signal, so the window ends on 29 Feb 2020.

The strategy is to build the counterfactual "Plaza del Carmen without Madrid Central" from the 18 stations far from the zone, which share the same weather and city-wide shocks, and then stress-test it.

## Data

| Source | What | Period used |
|---|---|---|
| [Ayuntamiento de Madrid open data](https://datos.madrid.es/dataset/201200-0-calidad-aire-horario): hourly air quality | NO₂ at 24 stations, only hours flagged as validated | Jan 2014 to Feb 2020 |
| [Ayuntamiento de Madrid open data](https://datos.madrid.es/dataset/212629-0-estaciones-control-aire): station metadata | Coordinates, station type | |
| [NOAA Integrated Surface Database](https://registry.opendata.aws/noaa-isd/) (AWS Open Data) | Hourly weather at Madrid-Barajas: temperature, dew point, pressure, wind, rain | Jan 2014 to Feb 2020 |

The pipeline downloads everything from the original sources; no data is stored in the repository. A station-day is kept only with at least 18 validated hours (coverage in the window is above 97% for every station).

Stations are split into three groups:

* **Treated:** Plaza del Carmen (inside the zone).
* **Ring (spillover test):** the five stations within 3 km of Puerta del Sol: Plaza de España, Parque del Retiro, Escuelas Aguirre, Méndez Álvaro, Castellana. They are left out of the control group because diverted traffic could affect them.
* **Donors (controls):** the remaining 18 stations.

![Raw trends](reports/figures/01_raw_trends.png)

## Methods

All models work on log daily NO₂, so coefficients read as percentage changes.

### 1. Difference-in-differences on the gap
The daily gap is log NO₂ at Plaza del Carmen minus the mean of the donors, each centred on its own pre-policy mean. The gap is regressed on a post-policy indicator plus weather (temperature, max temperature, dew point, pressure, wind speed and u/v components, rain, calm days), day-of-week, month and holiday dummies. Standard errors are Newey-West (HAC, 14 lags). The event-study plot above shows the monthly weather-adjusted gap: it fluctuates around zero for five years (within about ±15% in most months) and then breaks sharply downwards in early 2019.

### 2. Synthetic control
Non-negative donor weights that sum to one are chosen so that the weighted donors track Plaza del Carmen's weekly pre-policy series (demeaned synthetic control). Inference is by placebo-in-space with the post/pre RMSPE ratio ([Abadie, Diamond & Hainmueller, 2010](https://doi.org/10.1198/jasa.2009.ap08746)).

![Synthetic control](reports/figures/03_synthetic_control.png)

### 3. Machine-learning counterfactual
A gradient-boosting model (scikit-learn `HistGradientBoostingRegressor`) predicts Plaza del Carmen from the donor stations, weather and calendar. It is trained only on pre-policy days and predicts after. The pre-period curve in the figure is leave-one-year-out, so it shows honest out-of-sample fit. To check that the model does not drift on its own, it is re-run with **12 fake policy dates** in 2016-2017: those produce "effects" between 0% and +5%, nowhere near the real −16%.

![ML counterfactual](reports/figures/05_ml_counterfactual.png)

## Results

| Estimator | Effect on NO₂ | Uncertainty |
|---|---|---|
| Difference-in-differences (weather + calendar) | **−14.2%** | 95% CI −18.3% to −9.9% (HAC); permutation rank 2 of 19 |
| DiD without weather controls | −17.8% | |
| DiD dated at the start of fines (16 Mar 2019) | −13.0% | |
| DiD, leave one donor out (18 runs) | −15.2% to −13.2% | |
| Synthetic control | **−18.0%** | RMSPE-ratio rank 2 of 19, p = 0.11 |
| Gradient-boosting counterfactual | **−16.1%** | Fake-date placebos: 0% to +5% |

Mean NO₂ at Plaza del Carmen went from 45.9 to 39.1 µg/m³, while the donor average stayed flat (36.9 → 36.9 µg/m³).

### The effect changed over time

| Phase | DiD effect | 95% CI |
|---|---|---|
| Dec 2018 to mid Mar 2019 (warnings only) | −14.8% | −20.3% to −9.0% |
| Mid Mar to Jun 2019 (fines) | **−30.5%** | −36.3% to −24.2% |
| Jul to Dec 2019 | −5.7% | −8.7% to −2.7% |
| Jan to Feb 2020 | −4.6% | −8.3% to −0.8% |

The strongest drop coincides with the first months of fines. The attenuation from July 2019 coincides with the new city government's announced moratorium on fines (blocked by a court days later) and with drivers adapting their vehicles and routes. This design cannot tell those explanations apart.

### No border effect

If traffic had simply moved around the perimeter, the ring stations would show increases. All five point estimates are negative (−1.5% to −11.6%), consistent with traffic falling in the surroundings as well.

![Placebos and spillover](reports/figures/04_placebos_and_spillover.png)

### When during the day

The fall is largest in the **afternoon** and on **weekends** (up to −44% at 16:00 on weekends), the hours when leisure and shopping trips into the centre dominate, and smallest in the weekday morning rush.

![Diurnal profile](reports/figures/06_diurnal_profile.png)

## Limitations

* **One station.** Everything rests on one sensor. Permutation tests place it 2nd of 19 (one-sided p ≈ 0.11). With a single treated unit the smallest attainable p-value is 1/19 ≈ 0.05, so the placebo test cannot reach conventional significance on its own; the case rests on three methods agreeing, the clean pre-trend and the fake-date checks. Tres Olivos, a background station in the far north, shows a similar drop that is unrelated to the zone.
* **Ring stations are not a pure control.** If the zone also cut traffic around it, using them as controls would understate the effect; they are therefore excluded and analysed separately.
* **Weather from one site.** Barajas airport is 12 km from the centre. Day-level weather is shared by all stations, which the gap design already absorbs, so this mainly affects precision.
* **Short post period.** Fifteen months, chosen to stop before COVID-19.

## Reproduce

```bash
git clone https://github.com/AlejandroRodriguezCervera/madrid-central-no2.git
cd madrid-central-no2
pip install -e ".[dev]"
make analysis   # downloads ~140 MB, rebuilds reports/results.json and all figures (~3 min)
make notebook   # re-executes notebooks/walkthrough.ipynb
make test       # unit tests (parser + estimators on synthetic data with a known effect)
```

## Repository layout

```
├── src/mcno2/
│   ├── config.py      # policy dates, station roles, data URLs
│   ├── ingest.py      # download + parse Madrid open data and NOAA ISD
│   ├── panel.py       # daily panel, weather aggregation, calendar features
│   ├── analysis.py    # DiD, synthetic control, ML counterfactual, placebos
│   └── plots.py       # figures
├── scripts/run_pipeline.py   # end to end: data -> results.json + figures
├── notebooks/walkthrough.ipynb
├── reports/           # results.json and figures
└── tests/             # pytest: parser edge cases, estimators recover a known effect
```

## Data licences

Air-quality data: © Ayuntamiento de Madrid, reused under the terms of the [Madrid open data portal](https://datos.madrid.es) (attribution required). Weather data: NOAA National Centers for Environmental Information, Integrated Surface Database. Code: MIT.
