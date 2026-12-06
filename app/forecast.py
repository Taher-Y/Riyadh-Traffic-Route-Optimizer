"""Leakage-free congestion forecasting for the Streamlit demo.

Uses only information available at forecast time: the street's last 2 hours of
jamFactor, the time of day / weekday of the target time, and the street identity.
One gradient-boosting model is trained per horizon (20, 40, ..., 120 minutes).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA = Path(__file__).resolve().parent.parent / "data" / "traffic_data_20min.csv"
COORDS = Path(__file__).resolve().parent.parent / "data" / "street_coordinates.csv"
STEP_MIN = 20
HORIZONS = [1, 2, 3, 4, 5, 6]          # steps of 20 min → up to 2 hours ahead
N_LAGS = 6
FEATURES = [f"lag_{k}" for k in range(N_LAGS)] + [
    "mean_6", "slope", "tod_sin", "tod_cos", "dow", "street_id", "street_mean"]


def load_grid(path=DATA):
    """Return a regular (time × street) grid of mean jamFactor per 20-min slot."""
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], format="mixed", dayfirst=True)
    raw["slot"] = raw["timestamp"].dt.floor(f"{STEP_MIN}min")
    grid = (raw.groupby(["location", "slot"])["jamFactor"].mean()
               .unstack("location").asfreq(f"{STEP_MIN}min"))
    return grid.interpolate(limit=3).ffill().bfill()


def _long_features(grid, street_mean):
    long = grid.stack().rename("jam").reset_index().sort_values(["location", "slot"])
    g = long.groupby("location")["jam"]
    for k in range(N_LAGS):
        long[f"lag_{k}"] = g.shift(k)
    long["mean_6"] = g.transform(lambda s: s.rolling(N_LAGS).mean())
    long["slope"] = long["lag_0"] - long["lag_2"]
    codes = {loc: i for i, loc in enumerate(grid.columns)}
    long["street_id"] = long["location"].map(codes)
    long["street_mean"] = long["location"].map(street_mean)
    return long.reset_index(drop=True)


def _add_target_time(d, h):
    tt = d["slot"] + pd.Timedelta(minutes=STEP_MIN * h)
    mod = tt.dt.hour * 60 + tt.dt.minute
    d = d.copy()
    d["tod_sin"] = np.sin(2 * np.pi * mod / 1440)
    d["tod_cos"] = np.cos(2 * np.pi * mod / 1440)
    d["dow"] = tt.dt.dayofweek
    d["target_time"] = tt
    return d


class CongestionForecaster:
    """Train on all slots before `split_time`; forecast from any later slot."""

    def __init__(self, grid, test_hours=24):
        self.grid = grid
        self.streets = list(grid.columns)
        self.split_time = grid.index.max() - pd.Timedelta(hours=test_hours)
        self.street_mean = grid.loc[grid.index < self.split_time].mean()
        self.long = _long_features(grid, self.street_mean)
        self.models = {}
        for h in HORIZONS:
            d = _add_target_time(self.long, h)
            d["target"] = d.groupby("location")["jam"].shift(-h)
            tr = d[(d["target_time"] < self.split_time)].dropna(subset=FEATURES + ["target"])
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              categorical_features=[FEATURES.index("street_id")],
                                              random_state=42)
            self.models[h] = m.fit(tr[FEATURES], tr["target"])

    def demo_times(self):
        """Slots after the training period that have a full input window."""
        return [t for t in self.grid.index if t >= self.split_time]

    def forecast(self, now, streets=None):
        """DataFrame (horizon_min × street) of forecast jamFactor made at time `now`."""
        streets = streets or self.streets
        rows = self.long[(self.long["slot"] == now) & (self.long["location"].isin(streets))]
        out = {}
        for h, m in self.models.items():
            d = _add_target_time(rows, h)
            out[STEP_MIN * h] = pd.Series(np.clip(m.predict(d[FEATURES]), 0, 10),
                                          index=d["location"].values)
        return pd.DataFrame(out).T.reindex(columns=streets)

    def actual(self, now, streets=None, hours_back=4):
        streets = streets or self.streets
        start = now - pd.Timedelta(hours=hours_back)
        end = now + pd.Timedelta(minutes=STEP_MIN * max(HORIZONS))
        return self.grid.loc[start:end, streets]

    def best_departure(self, now, streets):
        """Average forecast jamFactor along the chosen streets for each departure option."""
        f = self.forecast(now, streets)
        current = self.grid.loc[now, streets].mean()
        options = pd.concat([pd.Series({0: current}), f.mean(axis=1)])
        options.index.name = "leave_in_min"
        return options.rename("avg_jamFactor")


def load_coordinates(path=COORDS):
    """Street points matched from OpenStreetMap (see notebooks/05_street_coordinates_osm.ipynb)."""
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame(columns=["location", "lat", "lon"])
