"""
analysis.py — the tables behind the charts, and the site score.

Each function returns a small DataFrame a chart builder (charts.py) can draw. No
loops: pandas' pivot_table, groupby and merge do the work.
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from .geo import haversine_km, zip_centers
from .settings import (
    DAY_NAMES,
    NEAR_HOME,
    OPEN_HOURS,
    REASONS,
    RIVAL_KM,
    RIVAL_PENALTY,
    SERVED_KM,
    WORKDAY_REASONS,
)


def busy_table(orders: pd.DataFrame, shop: str | None = None) -> pd.DataFrame:
    """Orders by day of the week (rows) and hour of the day (columns).

    Rows are DAY_NAMES in order, columns are OPEN_HOURS, each cell counts the
    orders in that hour on that day (0 if none). With `shop`, only that shop.
    """
    frame = orders if shop is None else orders[orders["shop"] == shop]
    cells = pd.DataFrame({
        "day": frame["timestamp"].dt.dayofweek.map(dict(enumerate(DAY_NAMES))),
        "hour": frame["timestamp"].dt.hour,
        "order_id": frame["order_id"],
    })
    table = cells.pivot_table(index="day", columns="hour", values="order_id",
                              aggfunc="count", fill_value=0)
    return table.reindex(index=DAY_NAMES, columns=OPEN_HOURS, fill_value=0)


def reason_table(visits: pd.DataFrame, shop: str | None = None) -> pd.DataFrame:
    """Visits by reason (rows, in REASONS order) and hour (columns, OPEN_HOURS).

    The eye test for your classifier. With `shop`, only that shop's visits.
    """
    frame = visits if shop is None else visits[visits["shop"] == shop]
    cells = pd.DataFrame({
        "reason": frame["reason"],
        "hour": frame["hour"].astype(int),
        "order_id": frame["order_id"],
    })
    table = cells.pivot_table(index="reason", columns="hour", values="order_id",
                              aggfunc="count", fill_value=0)
    return table.reindex(index=REASONS, columns=OPEN_HOURS, fill_value=0)


def monthly_sales(orders: pd.DataFrame, by: str = "shop") -> pd.DataFrame:
    """Sales per month, broken down by the column `by`.

    Columns: month ("2025-11" ...), `by`, sales (sum of total, rounded to cents)
    and orders (count), sorted by month then `by`. Use by="reason" on visits.
    """
    month = orders["timestamp"].dt.strftime("%Y-%m").rename("month")
    monthly = (orders.groupby([month, by])
               .agg(sales=("total", "sum"), orders=("order_id", "count"))
               .reset_index())
    monthly["sales"] = monthly["sales"].round(2)
    return monthly


def members_by_zip(customers: pd.DataFrame) -> pd.DataFrame:
    """How many members live in each ZIP: columns zip, members, most first.

    Members whose home is in no ZIP are left out.
    """
    counts = (customers.dropna(subset=["home_zip"])
              .groupby("home_zip").size()
              .reset_index(name="members")
              .rename(columns={"home_zip": "zip"}))
    return counts.sort_values("members", ascending=False,
                              kind="stable").reset_index(drop=True)


def add_anchor_zip(visits: pd.DataFrame) -> pd.DataFrame:
    """`visits` with an anchor_zip column: the ZIP the visit is evidence of.

    A workday reason anchors to the member's work_zip, near home to the home_zip,
    and other to nothing (missing). A new DataFrame; `visits` is not changed.
    """
    result = visits.copy()
    result["anchor_zip"] = np.select(
        [result["reason"].isin(WORKDAY_REASONS), result["reason"] == NEAR_HOME],
        [result["work_zip"], result["home_zip"]],
        default=None,
    )
    return result


def demand_by_zip(visits: pd.DataFrame) -> pd.DataFrame:
    """How many visits each ZIP anchors: columns zip, visits, most first.

    Visits with no anchor are left out.
    """
    anchored = add_anchor_zip(visits).dropna(subset=["anchor_zip"])
    counts = (anchored.groupby("anchor_zip").size()
              .reset_index(name="visits")
              .rename(columns={"anchor_zip": "zip"}))
    return counts.sort_values("visits", ascending=False,
                              kind="stable").reset_index(drop=True)


def site_scores(demand: pd.DataFrame, zips: gpd.GeoDataFrame,
                shops: pd.DataFrame) -> pd.DataFrame:
    """Score every ZIP as the place for shop #4, best first.  *(Provided.)*

    `demand` is demand_by_zip's table. Returns one row per ZIP in `zips`:

        zip  visits  ours_km  rival_km  served  score  rank

    - `visits`: from `demand` (0 for a ZIP that anchors none).
    - `ours_km` / `rival_km`: km from the ZIP's center (zip_centers) to the
      nearest of *our* shops / the nearest rival (`kind` in shops), rounded to 2.
    - `served`: True when `ours_km` <= settings.SERVED_KM — we already have a shop
      there, so it is not a candidate.
    - `score`: 0 when served; otherwise `visits`, times settings.RIVAL_PENALTY
      when `rival_km` <= settings.RIVAL_KM.
    - `rank`: 1 for the highest score (`score.rank(ascending=False,
      method="first")` as int), sorted by rank.

    How it works: zip_centers (yours) gives each ZIP's center; a `how="cross"`
    merge pairs every center with every shop, haversine_km measures each pair, and
    `groupby("zip")["km"].min()` keeps the nearest. It works once zip_centers and
    demand_by_zip do.
    """
    centers = zip_centers(zips).merge(demand, on="zip", how="left")
    centers["visits"] = centers["visits"].fillna(0).astype(int)

    def nearest(kind: str) -> pd.Series:
        """km from each ZIP center to the nearest shop of this `kind`, by zip."""
        spots = shops.loc[shops["kind"] == kind, ["lat", "lon"]]
        pairs = centers[["zip", "lat", "lon"]].merge(
            spots.rename(columns={"lat": "s_lat", "lon": "s_lon"}), how="cross")
        pairs["km"] = haversine_km(pairs["lat"], pairs["lon"],
                                   pairs["s_lat"], pairs["s_lon"])
        return pairs.groupby("zip")["km"].min()

    centers["ours_km"] = centers["zip"].map(nearest("ours")).round(2)
    centers["rival_km"] = centers["zip"].map(nearest("rival")).round(2)
    centers["served"] = centers["ours_km"] <= SERVED_KM
    penalty = np.where(centers["rival_km"] <= RIVAL_KM, RIVAL_PENALTY, 1.0)
    centers["score"] = np.where(centers["served"], 0.0, centers["visits"] * penalty)
    centers["rank"] = centers["score"].rank(ascending=False, method="first").astype(int)
    columns = ["zip", "visits", "ours_km", "rival_km", "served", "score", "rank"]
    return centers.sort_values("rank")[columns].reset_index(drop=True)
