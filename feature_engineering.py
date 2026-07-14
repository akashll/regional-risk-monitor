"""
feature_engineering.py
Builds the 10-dimensional daily feature vector described in the report
(Chapter 5, Table 5.1) from stored WeatherHistory rows for one state.

IMPORTANT — data-source honesty note:
The report describes 10 features sourced from THREE datasets: OpenWeather
(live), NASA GFMS (satellite flood/soil data), and ERA5 (reanalysis
climate record). This project only has live access to OpenWeather. Two
features (NDVI Anomaly, Flood Detection Flag) and Soil Moisture cannot be
computed from OpenWeather alone, so they are derived as PROXIES from
available weather variables:
  - Soil Moisture proxy   <- humidity + rainfall accumulation
  - NDVI Anomaly proxy    <- assumed 0 (no vegetation data source) unless
                              a real NDVI feed is wired in later
  - Flood Detection Flag  <- proxy rule: 1 if 3-day rainfall exceeds a
                              regional threshold, else 0 (a stand-in for
                              a real NASA GFMS satellite flood mask)
This must be stated explicitly in your report/viva: features F6-F8 are
proxies, not real satellite/reanalysis measurements, because GFMS/ERA5
access was out of scope for this deployment. Swap in real NASA GFMS +
ERA5 pulls later by replacing the two proxy functions below.
"""

import math
import numpy as np

FEATURE_NAMES = [
    "F1_daily_rainfall",
    "F2_rainfall_7day_avg",
    "F3_rainfall_30day_avg",
    "F4_temperature",
    "F5_humidity",
    "F6_soil_moisture_proxy",
    "F7_ndvi_anomaly_proxy",
    "F8_flood_flag_proxy",
    "F9_wind_speed",
    "F10_spi30_proxy",
]
NUM_FEATURES = len(FEATURE_NAMES)
SEQ_LEN = 30  # matches report's 30-day window


def _soil_moisture_proxy(humidity_series, rainfall_series):
    """0-1 proxy: sustained high humidity + recent rain -> wetter soil."""
    h = np.mean(humidity_series) / 100.0
    r = min(1.0, np.sum(rainfall_series[-7:]) / 100.0)  # last 7 days accumulated
    return float(np.clip(0.6 * h + 0.4 * r, 0, 1))


def _flood_flag_proxy(rainfall_series, threshold_mm=60.0):
    """Binary proxy standing in for a NASA GFMS satellite flood mask:
    1 if the last 3 days' rainfall exceeds threshold_mm."""
    last3 = np.sum(rainfall_series[-3:])
    return 1.0 if last3 > threshold_mm else 0.0


def _spi30_proxy(rainfall_series, clim_mean=None, clim_std=None):
    """Standardised Precipitation Index proxy over the available window.
    Real SPI-30 needs a long-term (multi-year) climatology; here the
    climatology is approximated from the window itself when a longer
    history isn't available yet."""
    total = np.sum(rainfall_series)
    if clim_mean is None:
        clim_mean = 90.0   # rough seasonal-average 30-day rainfall assumption (mm)
    if clim_std is None:
        clim_std = 40.0
    return float((total - clim_mean) / clim_std)


def build_feature_sequence(history_rows, seq_len=SEQ_LEN):
    """
    history_rows: list of WeatherHistory-like dicts/objects with
    temperature, humidity, wind_speed, rainfall, ordered oldest->newest.
    Returns: np.ndarray shape (seq_len, NUM_FEATURES)

    If fewer than seq_len readings exist yet (cold start — scheduler just
    started), the earliest available reading is back-filled so the
    sequence shape is always (seq_len, NUM_FEATURES). This is flagged to
    the caller via the `is_backfilled` flag.
    """
    is_backfilled = len(history_rows) < seq_len

    if len(history_rows) == 0:
        raise ValueError("No history rows provided — need at least one reading.")

    # pad at the front by repeating the earliest reading (documented cold-start behaviour)
    if len(history_rows) < seq_len:
        pad = [history_rows[0]] * (seq_len - len(history_rows))
        rows = pad + list(history_rows)
    else:
        rows = list(history_rows)[-seq_len:]

    temps = np.array([r.temperature for r in rows], dtype=np.float32)
    hums = np.array([r.humidity for r in rows], dtype=np.float32)
    winds = np.array([r.wind_speed for r in rows], dtype=np.float32)
    rains = np.array([r.rainfall for r in rows], dtype=np.float32)

    features = np.zeros((seq_len, NUM_FEATURES), dtype=np.float32)
    for t in range(seq_len):
        window_rain = rains[: t + 1]
        f1 = rains[t]
        f2 = np.mean(window_rain[-7:])
        f3 = np.mean(window_rain[-30:])
        f4 = temps[t]
        f5 = hums[t]
        f6 = _soil_moisture_proxy(hums[: t + 1][-7:], window_rain)
        f7 = 0.0  # NDVI anomaly proxy — no vegetation data source wired in
        f8 = _flood_flag_proxy(window_rain)
        f9 = winds[t]
        f10 = _spi30_proxy(window_rain)
        features[t] = [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]

    return features, is_backfilled


def hazard_intensity_series(feature_seq):
    """
    Per-timestep scalar hazard intensity used by the RATC-LSTM's
    risk-aware attention term. Combines rainfall accumulation, soil
    moisture proxy, and flood flag into a single 0-1 signal per day —
    this is the "cumulative hazard intensity" referenced in the RATC-LSTM
    formulation (domain-driven risk signal injected into attention).
    """
    f1 = feature_seq[:, 0]  # daily rainfall
    f3 = feature_seq[:, 2]  # 30-day rolling rainfall avg
    f6 = feature_seq[:, 5]  # soil moisture proxy
    f8 = feature_seq[:, 7]  # flood flag proxy

    rain_norm = np.clip(f1 / 50.0, 0, 1)
    accum_norm = np.clip(f3 / 60.0, 0, 1)
    hazard = 0.4 * rain_norm + 0.3 * accum_norm + 0.2 * f6 + 0.1 * f8
    return np.clip(hazard, 0, 1).astype(np.float32)
