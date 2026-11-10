"""Neighbour information: the graph, the 30-minute window before the forecast, and leakage guards."""

import numpy as np
import pandas as pd

from tests.test_baselines import line_trip, prepared
from trains.gbm import build
from trains.neighbors import COLUMNS, Arrivals, Graph, add, instants, station_state


def network(other_delays=(0, 0, 0), other_start="2026-06-10 07:40"):
    """Trip "t" runs A-B-C-D from 08:00; trip "o" runs X-B-Y and reaches B at other_start + 10 min."""
    rows = line_trip("t", [0, 60, 120, 180], stops="ABCD") + line_trip("o", list(other_delays), start=other_start, stops="XBY")
    s, _ = prepared(rows)
    return s


def test_graph_is_undirected_from_consecutive_planned_stops():
    g = Graph(network())
    nb = lambda x: set(g.stations[g.neighbours(g.code(pd.Series([x]))[0])])  # noqa: E731
    assert nb("B") == {"A", "C", "X", "Y"} and nb("A") == {"B"} and nb("D") == {"C"}


def window_at_b(arrival_offset_s):
    """Count of arrivals at B in the window before an instant placed arrival_offset_s after o's arrival at B."""
    s = network(other_delays=(0, 300, 0), other_start="2026-06-10 06:40")  # o at B at 06:55, t at 08:11
    g = Graph(s)
    a = Arrivals(s, g)
    t_o = instants(pd.Series([pd.Timestamp("2026-06-10 06:50")]), pd.Series([300.0]))[0]
    n, total, _ = a.window(g.code(pd.Series(["B"])), np.array([t_o + arrival_offset_s]))
    return n[0], total[0]


def test_window_is_the_30_minutes_strictly_before_the_instant():
    assert window_at_b(0) == (0, 0)            # an arrival at the forecast instant is not known
    assert window_at_b(1) == (1, 300)
    assert window_at_b(1800) == (1, 300)       # t - 30 min is inside
    assert window_at_b(1801) == (0, 0)


def test_features_never_change_with_arrivals_after_the_forecast():
    base = network()
    pairs = build(base)
    a = add(pairs, base, Graph(base))
    late = base.copy()
    # every arrival of trip "t" after A: delays known only after the departure from A
    later = (late["FAHRT_BEZEICHNER"] == "t") & (late["stop_seq"] > 0)
    late.loc[later, "arr_delay_s"] += 900
    b = add(pairs, late, Graph(late))
    from_a = a["origin_seq"] == 0
    pd.testing.assert_frame_equal(a.loc[from_a, COLUMNS], b.loc[from_a, COLUMNS])


def test_neighbours_are_pooled_and_own_station_is_separate():
    s = network(other_delays=(0, 240, 0), other_start="2026-06-10 07:45")  # o at B at 07:55 + 4 min = 07:59
    g = Graph(s)
    a = Arrivals(s, g)
    t = instants(pd.Series([pd.Timestamp("2026-06-10 08:00")]), pd.Series([0.0]))  # t leaves A at 08:00
    at_a = station_state(a, g, g.code(pd.Series(["A"])), t)
    assert at_a["own_n"][0] == 0 and np.isnan(at_a["own_mean"][0])
    assert (at_a["nb_n"][0], at_a["nb_mean"][0], at_a["nb_late_share"][0]) == (1, 240, 1)


def test_unknown_station_or_instant_gives_missing_values():
    s = network()
    g = Graph(s)
    out = station_state(Arrivals(s, g), g, np.array([-1, 0]), np.array([1e9, np.nan]))
    assert np.isnan(out["own_n"]).all() and np.isnan(out["nb_mean"]).all()


def test_arrival_in_the_repeated_autumn_hour_has_no_instant():
    t = instants(pd.Series(pd.to_datetime(["2026-10-25 02:30", "2026-10-25 03:30"])), pd.Series([0.0, 0.0]))
    assert np.isnan(t[0]) and not np.isnan(t[1])
