"""Delay at each train stop, in seconds, from the daily stop files written by trains.ingest.

    uv run python -m trains.delays 2026-06     # counts for every finished day of the month

Rules:
- Only a time with status REAL is a measurement. Any other status, a missing time or a
  cancelled stop gives no delay (NaN), never a delay of 0.
- Rows identical on every column are copies of one record: one is kept, the others are counted.
- A stop served twice by the same trip (a train that reverses and comes back) is two visits.
  Both are kept, told apart by `stop_seq` (order in the trip) and `visit` (1, 2, ...).
- An actual time more than 12 h away from the planned time carries a wrong date: it is moved
  by a whole number of days, and the move is counted.
- Times are local Swiss time. They are converted to UTC before subtracting, so a delay across a
  clock change is right. A time in the hour that does not exist (spring) or that happens twice
  (autumn) cannot be placed: no delay, and the case is counted.
- An actual time more than 30 min early is kept, but flagged as suspect.
"""

import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd

from trains.ingest import STOPS

TZ = "Europe/Zurich"
DAY = 86_400
MAX_GAP = 12 * 3_600
SUSPECT_EARLY = -30 * 60
TRIP = ["BETRIEBSTAG", "FAHRT_BEZEICHNER"]
EVENTS = {
    "arr": ("ANKUNFTSZEIT", "AN_PROGNOSE", "AN_PROGNOSE_STATUS"),
    "dep": ("ABFAHRTSZEIT", "AB_PROGNOSE", "AB_PROGNOSE_STATUS"),
}
STATUSES = ("REAL", "PROGNOSE", "GESCHAETZT", "UNBEKANNT")


def drop_exact_copies(stops: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    copies = stops.duplicated(keep="first")
    return stops[~copies], int(copies.sum())


def order_stops(stops: pd.DataFrame) -> pd.DataFrame:
    """Keep the order of the file within each trip: it is the order in which the train ran.

    Sorting by planned time is wrong for diverted or partly cancelled trains, seen in June 2026:
    the stops that are not served keep their planned times, and are sometimes listed as a block
    at the start or the end of the trip. A trip whose planned time goes backward along the file is
    flagged in `order_conflict`, with the largest backward step in minutes in `backward_min`.
    Adds `stop_seq` (0, 1, ...) and `visit` (1 for a first visit to a stop, 2 for the next)."""
    ordered = (
        stops.assign(_row=np.arange(len(stops)))
        .sort_values([*TRIP, "_row"], kind="stable")
        .drop(columns="_row")
        .reset_index(drop=True)
    )
    trips = ordered.groupby(TRIP, sort=False)
    ordered["stop_seq"] = trips.cumcount()
    ordered["visit"] = ordered.groupby([*TRIP, "BPUIC"], sort=False).cumcount() + 1
    planned = ordered["ANKUNFTSZEIT"].fillna(ordered["ABFAHRTSZEIT"])
    step = planned.groupby([ordered[c] for c in TRIP], sort=False).diff().dt.total_seconds() / 60
    backward = (-step.clip(upper=0)).groupby([ordered[c] for c in TRIP], sort=False).transform("max")
    ordered["backward_min"] = backward.fillna(0.0)
    ordered["order_conflict"] = ordered["backward_min"] > 0
    return ordered


def _to_utc(local: pd.Series) -> tuple[pd.Series, pd.Series]:
    utc = local.dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    return utc, local.notna() & utc.isna()


def event_delay(planned: pd.Series, actual: pd.Series, status: pd.Series, cancelled: pd.Series) -> pd.DataFrame:
    """Delay of one event (arrival or departure) at each stop, with the flags that explain it."""
    measured = status.eq("REAL").fillna(False) & planned.notna() & actual.notna() & ~cancelled.astype(bool)
    raw = (actual - planned).dt.total_seconds()
    # Days added to the actual time: +1 when it was dated one day too early.
    shift = np.where(measured & (raw.abs() > MAX_GAP), -np.round(raw / DAY), 0.0)
    actual = actual + pd.to_timedelta(shift, unit="D")
    planned_utc, planned_bad = _to_utc(planned)
    actual_utc, actual_bad = _to_utc(actual)
    unresolved = measured & (planned_bad | actual_bad)
    delay = (actual_utc - planned_utc).dt.total_seconds().where(measured & ~unresolved)
    return pd.DataFrame(
        {
            "delay_s": delay,
            "day_shift": shift.astype("int8"),
            "dst_unresolved": unresolved,
            "suspect_early": delay.lt(SUSPECT_EARLY),
            "on_minute": measured & actual.dt.second.eq(0),
        },
        index=planned.index,
    )


def compute(stops: pd.DataFrame) -> tuple[pd.DataFrame, Counter]:
    """Delays for one or more days of stops, and the counts that must be reported with them."""
    counts = Counter(rows_in=len(stops))
    stops, copies = drop_exact_copies(stops)
    counts["exact_copies_removed"] = copies
    # Stop order is taken from the file, so each trip must be one block of rows.
    rows = pd.Series(np.arange(len(stops)), index=stops.index).groupby([stops[c] for c in TRIP]).agg(["min", "max", "size"])
    counts["trips_not_contiguous"] = int((rows["max"] - rows["min"] + 1 != rows["size"]).sum())
    stops = order_stops(stops)
    counts["repeated_visits"] = int((stops["visit"] > 1).sum())
    counts["trips"] = int(stops.groupby(TRIP).ngroups)
    counts["trips_under_2_stops"] = int((stops.groupby(TRIP).size() < 2).sum())
    first = stops[stops["stop_seq"] == 0]
    counts["trips_order_conflict"] = int(first["order_conflict"].sum())
    counts["trips_backward_30min"] = int((first["backward_min"] >= 30).sum())
    cancelled = stops["FAELLT_AUS_TF"].astype(bool)
    counts["cancelled_stops"] = int(cancelled.sum())
    for prefix, (planned, actual, status) in EVENTS.items():
        event = event_delay(stops[planned], stops[actual], stops[status], cancelled)
        for name in event.columns:
            stops[f"{prefix}_{name}"] = event[name]
        has_planned = stops[planned].notna()
        for value in STATUSES:
            counts[f"{prefix}_status_{value}"] = int((has_planned & stops[status].eq(value).fillna(False)).sum())
        counts[f"{prefix}_status_missing"] = int((has_planned & stops[status].isna()).sum())
        is_real = stops[status].eq("REAL").fillna(False)
        counts[f"{prefix}_real_but_cancelled"] = int((is_real & cancelled).sum())
        counts[f"{prefix}_real_without_time"] = int((is_real & has_planned & stops[actual].isna()).sum())
        counts[f"{prefix}_measured"] = int(event["delay_s"].notna().sum())
        counts[f"{prefix}_day_shifted"] = int((event["day_shift"] != 0).sum())
        counts[f"{prefix}_dst_unresolved"] = int(event["dst_unresolved"].sum())
        counts[f"{prefix}_suspect_early"] = int(event["suspect_early"].sum())
        counts[f"{prefix}_on_minute"] = int(event["on_minute"].sum())
    return stops, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    args = parser.parse_args()
    start = time.perf_counter()
    total = Counter()
    paths = sorted((STOPS / args.month).glob("????-??-??.parquet"))
    for path in paths:
        _, counts = compute(pd.read_parquet(path))
        total.update(counts)  # keeps zero counts, unlike +=
        print(path.stem, dict(counts), flush=True)
    print("days", len(paths))
    print("total", dict(total))
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
