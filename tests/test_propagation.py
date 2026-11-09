"""Propagation: exact decomposition of the terminus delay, and delay added or absorbed per station."""

import numpy as np
import pandas as pd

from tests.test_baselines import line_trip, prepared, row
from trains.propagation import concentration, increments, station_sums, summarize_trips, trip_table


def trip(delays_arr_dep, trip_id="t", day="2026-06-10"):
    """Stops A, B, ... 10 min apart; each item is (arrival delay, departure delay) in seconds, None = not REAL."""
    t0 = pd.Timestamp(f"{day} 08:00")
    rows, n = [], len(delays_arr_dep)
    for i, (a, d) in enumerate(delays_arr_dep):
        t = t0 + pd.Timedelta(minutes=10 * i)
        real = lambda s: None if s is None else str(t + pd.Timedelta(seconds=s))  # noqa: E731
        rows.append(row(trip_id, "ABCDEFGH"[i], day=day,
                        arr=None if i == 0 else str(t), arr_real=None if i == 0 else real(a),
                        dep=None if i == n - 1 else str(t), dep_real=None if i == n - 1 else real(d)))
    return rows


def test_terminus_delay_is_origin_plus_running_plus_standing():
    s, _ = prepared(trip([(None, 30), (90, 150), (120, 100), (400, None)]))
    t = trip_table(s).iloc[0]
    assert t["complete"] and t["terminus"] == 400 and t["dep_0"] == 30 and t["dep_1"] == 150
    assert t["running"] == (90 - 30) + (120 - 150) + (400 - 100) and t["standing"] == (150 - 90) + (100 - 120)
    assert t["dep_0"] + t["running"] + t["standing"] == t["terminus"]
    assert np.isnan(t["dep_3"])  # the terminus has no departure


def test_a_missing_time_makes_the_trip_incomplete_but_keeps_the_rest():
    s, _ = prepared(trip([(None, 30), (None, 150), (120, 100), (400, None)]))
    t = trip_table(s).iloc[0]
    assert not t["complete"] and t["terminus"] == 400 and t["dep_1"] == 150


def test_fractions_use_departures_before_the_terminus():
    s, _ = prepared(line_trip("t", [0, 10, 20, 30, 40]))  # 5 stops, last = 4
    t = trip_table(s).iloc[0]
    assert (t["frac_0.25"], t["frac_0.5"], t["frac_0.75"]) == (10, 20, 30)


def test_station_sums_split_added_and_absorbed():
    s, _ = prepared(trip([(None, 30), (90, 150), (120, 100), (400, None)]))
    st = station_sums(increments(s))
    assert st.loc["A", "origin_added"] == 30 and st.loc["A", "running_n"] == 0
    assert st.loc["B", "running_added"] == 60 and st.loc["B", "standing_added"] == 60
    assert st.loc["C", "running_absorbed"] == 30 and st.loc["C", "standing_absorbed"] == 20
    assert st.loc["C", "standing_absorbed_large"] == 0 and st.loc["D", "running_added_large"] == 300
    total_added = st[["origin_added", "running_added", "standing_added"]].to_numpy().sum()
    total_absorbed = st[["origin_absorbed", "running_absorbed", "standing_absorbed"]].to_numpy().sum()
    assert total_added - total_absorbed == 400  # the terminus delay
    assert (st.loc["B", "segment_added"], st.loc["C", "segment_absorbed"], st.loc["D", "segment_added"]) == (120, 50, 300)
    assert st["origin_added"].sum() + st["segment_added"].sum() - st["segment_absorbed"].sum() == 400


def test_bands_use_only_trips_with_a_real_terminus():
    rows = trip([(None, 0), (60, 60), (700, None)], "late") + trip([(None, 0), (60, 60), (None, None)], "unknown")
    s, _ = prepared(rows)
    out = summarize_trips(trip_table(s))
    assert out["trips"] == 2 and out["trips_terminus_real"] == 1 and out["> 10 min"]["trips"] == 1


def test_concentration():
    assert concentration(pd.Series([100.0] + [0.0] * 19)) == 1.0
    assert concentration(pd.Series([1.0] * 20)) == 0.05
