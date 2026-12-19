"""Project-wide constants: paths, policy dates, station roles."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

# Madrid open data portal (CKAN). Hourly air-quality files, one ZIP per year.
CKAN_API = "https://datos.madrid.es/api/3/action/package_show"
AIR_DATASET_ID = "201200-0-calidad-aire-horario"
STATIONS_DATASET_ID = "212629-0-estaciones-control-aire"

# NOAA Integrated Surface Database (ISD) mirror on AWS Open Data.
# 082210 = Madrid-Barajas airport, a full hourly METAR record.
ISD_URL = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station}.csv"
ISD_STATION = "08221099999"

# Pollutant code used by Madrid's files ("MAGNITUD"). 8 = NO2 (ug/m3).
NO2_CODE = 8

# --- Policy timeline -------------------------------------------------------
# Madrid Central low-emission zone switched on 30 Nov 2018. Cameras issued
# warnings only until 15 Mar 2019; fines started 16 Mar 2019.
MC_START = pd.Timestamp("2018-11-30")
MC_FINES = pd.Timestamp("2019-03-16")
# Analysis stops before the COVID-19 lockdown (state of alarm 14 Mar 2020),
# which would otherwise swamp any policy signal.
PRE_START = pd.Timestamp("2014-01-01")
POST_END = pd.Timestamp("2020-02-29")

# --- Stations --------------------------------------------------------------
# Plaza del Carmen is the only monitoring station inside the Madrid Central
# perimeter.
TREATED = 28079035

# Stations on or right next to the perimeter (< 3 km from Puerta del Sol). Traffic diverted
# around the zone could raise NO2 here, so they are excluded from the donor
# pool and analysed separately as a "spillover ring".
RING = [
    28079004,  # Plaza de España
    28079008,  # Escuelas Aguirre
    28079049,  # Parque del Retiro
    28079047,  # Méndez Álvaro
    28079048,  # Castellana
]
