"""P0 and P1: pairs, leakage guards, fallback."""

import numpy as np
import pandas as pd

from trains.baselines import MIN_CELL, fit_p1, fit_p2, make_pairs, predict, prepare
from trains.delays import compute


def row(trip, bpuic, arr=None, arr_real=None, dep=None, dep_real=None, day="2026-06-10", cancelled=False,
        status="REAL", line="S1", operator="SBB"):
    ts = lambda v: pd.Timestamp(v) if v else pd.NaT  # noqa: E731
    return {"BETRIEBSTAG": pd.Timestamp(day), "FAHRT_BEZEICHNER": trip, "BETREIBER_ABK": operator, "LINIEN_ID": "1",
            "LINIEN_TEXT": line, "VERKEHRSMITTEL_TEXT": "S", "ZUSATZFAHRT_TF": False, "FAELLT_AUS_TF": cancelled,
            "BPUIC": bpuic, "HALTESTELLEN_NAME": bpuic,
            "ANKUNFTSZEIT": ts(arr), "AN_PROGNOSE": ts(arr_real), "AN_PROGNOSE_STATUS": status if arr else None,
            "ABFAHRTSZEIT": ts(dep), "AB_PROGNOSE": ts(dep_real), "AB_PROGNOSE_STATUS": status if dep else None,
            "DURCHFAHRT_TF": False}


def line_trip(trip, delays, start="2026-06-10 08:00", day="2026-06-10", stops="ABCDEFG", **kw):
    """A trip through `stops`, one every 10 minutes, with the given delay in seconds at each stop."""
    t0 = pd.Timestamp(start)
    rows = []
    for i, (bpuic, d) in enumerate(zip(stops, delays)):
        t = t0 + pd.Timedelta(minutes=10 * i)
        real = None if d is None else str(t + pd.Timedelta(seconds=d))
        f = lambda x: str(x)  # noqa: E731
        rows.append(row(trip, bpuic, day=day,
                        arr=None if i == 0 else f(t), arr_real=None if i == 0 else real,
                        dep=None if i == len(delays) - 1 else f(t), dep_real=None if i == len(delays) - 1 else real, **kw))
    return rows


def prepared(rows):
    computed, _ = compute(pd.DataFrame(rows))
    return prepare(computed)


def test_direction_is_the_planned_terminus_even_if_cancelled():
    rows = line_trip("t", [0, 60, 120, 180])
    rows[-1]["FAELLT_AUS_TF"] = True
    s, _ = prepared(rows)
    assert set(s.direction) == {"D"} and s.is_terminus.sum() == 1


def test_single_stop_and_order_conflict_trips_are_left_out_and_counted():
    rows = line_trip("ok", [0, 60, 120]) + line_trip("one", [0], stops="X")
    bad = line_trip("bad", [0, 60, 120])
    bad[1], bad[2] = bad[2], bad[1]  # planned time goes backward in the file
    s, counts = prepared(rows + bad)
    assert set(s.FAHRT_BEZEICHNER) == {"ok"}
    assert counts == {"trips_order_conflict": 1, "trips_single_stop": 1}


def test_pairs_horizons_and_terminus():
    s, _ = prepared(line_trip("t", [0, 10, 20, 30, 40, 50, 60]))
    pairs, counts = make_pairs(s)
    by_h = pairs.groupby("h").size().to_dict()
    # 6 origins (A..F); h=1: 6 targets, h=3: 4, h=5: 2, terminus: 6.
    assert by_h == {"1": 6, "3": 4, "5": 2, "terminus": 6}
    assert (pairs.stop_seq > pairs.origin_seq).all()
    a = pairs[(pairs.origin_seq == 0) & (pairs.h == "3")].iloc[0]
    assert a.BPUIC == "D" and a.y == 30 and a.dep_delay_s == 0


def test_origin_needs_a_real_departure():
    rows = line_trip("t", [0, 60, 120, 180])
    rows[1]["AB_PROGNOSE_STATUS"] = "PROGNOSE"
    s, _ = prepared(rows)
    pairs, _ = make_pairs(s)
    assert 1 not in set(pairs.origin_seq)


def test_target_without_real_is_counted_and_left_out():
    rows = line_trip("t", [0, 60, None, 180])
    rows[2]["AN_PROGNOSE_STATUS"] = "UNBEKANNT"
    rows[2]["FAELLT_AUS_TF"] = True
    s, _ = prepared(rows)
    pairs, counts = make_pairs(s)
    assert counts["h1_target_without_real"] == 1 and "C" not in set(pairs[pairs.h == "1"].BPUIC)


def test_p0_ignores_everything_after_k():
    base, _ = prepared(line_trip("t", [30, 60, 90, 120, 150]))
    changed_rows = line_trip("t", [30, 600, 900, 1200, 1500])
    changed, _ = prepared(changed_rows)
    p_base = predict(make_pairs(base)[0], fit_p1(base))
    p_changed = predict(make_pairs(changed)[0], fit_p1(base))
    first = lambda p: p[p.origin_seq == 0].set_index("h")["P0"]  # noqa: E731
    assert (first(p_base) == 30).all() and (first(p_changed) == 30).all()


def test_p0_arr_uses_the_arrival_at_k_and_the_departure_at_the_origin():
    rows = line_trip("t", [30, 60, 90, 120])
    rows[1]["AB_PROGNOSE"] = pd.Timestamp(rows[1]["ABFAHRTSZEIT"]) + pd.Timedelta(seconds=95)  # 35 s dwell over-run
    s, _ = prepared(rows)
    p = predict(make_pairs(s)[0], fit_p1(s)).set_index(["origin_seq", "h"])
    assert p.loc[(1, "1"), "P0"] == 95 and p.loc[(1, "1"), "P0-arr"] == 60
    assert p.loc[(0, "1"), "P0-arr"] == 30 and p.loc[(0, "1"), "p0_arr_from_departure"]
    assert not p.loc[(1, "1"), "p0_arr_from_departure"]


def test_p0_arr_ignores_everything_after_k():
    base, _ = prepared(line_trip("t", [30, 60, 90, 120, 150]))
    changed, _ = prepared(line_trip("t", [30, 60, 900, 1200, 1500]))
    pick = lambda s: predict(make_pairs(s)[0], fit_p1(base)).query("origin_seq == 1").set_index("h")["P0-arr"]  # noqa: E731
    assert (pick(base) == 60).all() and (pick(changed) == 60).all()


def test_p1_never_reads_the_test_truth():
    train, _ = prepared(sum((line_trip(f"tr{i}", [0, 60, 120, 180]) for i in range(MIN_CELL)), []))
    test, _ = prepared(line_trip("te", [0, 60, 120, 180], day="2026-06-17", start="2026-06-17 08:00"))
    pairs, _ = make_pairs(test)
    tables = fit_p1(train)
    a = predict(pairs, tables)
    b = predict(pairs.assign(y=pairs.y + 10_000), tables)
    assert np.allclose(a["P1-mean"], b["P1-mean"]) and np.allclose(a["P1-median"], b["P1-median"])
    assert (a.p1_level == "line_direction_stop_hour").all()
    assert np.allclose(a[a.BPUIC == "C"]["P1-mean"], 120)


def test_p1_falls_back_when_a_cell_is_small():
    # Training at 08:00 only; the test trip runs at 15:00: hour cell missing -> line x direction x stop.
    train, _ = prepared(sum((line_trip(f"tr{i}", [0, 60, 120]) for i in range(MIN_CELL)), []))
    test, _ = prepared(line_trip("te", [0, 0, 0], start="2026-06-17 15:00", day="2026-06-17"))
    p = predict(make_pairs(test)[0], fit_p1(train))
    assert set(p.p1_level) == {"line_direction_stop"}
    # One observation fewer than the threshold: every cell is too small -> all stops.
    small, _ = prepared(sum((line_trip(f"tr{i}", [0, 60, 120]) for i in range(MIN_CELL - 1)), []))
    p = predict(make_pairs(test)[0], fit_p1(small))
    assert set(p.p1_level) == {"all"} and np.allclose(p["P1-mean"], 90)


def test_p1_mean_and_median_differ_on_skewed_delays():
    delays = [[0, 0]] * (MIN_CELL - 1) + [[0, 2000]]
    train, _ = prepared(sum((line_trip(f"tr{i}", d, stops="AB") for i, d in enumerate(delays)), []))
    test, _ = prepared(line_trip("te", [0, 0], stops="AB", day="2026-06-17", start="2026-06-17 08:00"))
    p = predict(make_pairs(test)[0], fit_p1(train))
    assert p["P1-median"].iloc[0] == 0 and p["P1-mean"].iloc[0] == 100


def test_suspect_early_variant_drops_them_from_training_and_targets():
    train, _ = prepared(sum((line_trip(f"tr{i}", [0, 60]) for i in range(MIN_CELL)), []) + line_trip("x", [0, -3000]))
    assert fit_p1(train)["all"]["size"] == MIN_CELL + 1 and fit_p1(train, drop_suspect=True)["all"]["size"] == MIN_CELL
    test, _ = prepared(line_trip("te", [0, -3000], day="2026-06-17", start="2026-06-17 08:00"))
    assert len(make_pairs(test)[0]) == 2 and len(make_pairs(test, drop_suspect=True)[0]) == 0


def offset_trip(trip, dep_delays, arr_delays, stops="ABC", day="2026-06-10", start="2026-06-10 08:00", **kw):
    """A trip with chosen departure and arrival delays at each stop (None where there is none)."""
    t0 = pd.Timestamp(start)
    rows = []
    for i, (bpuic, d, a) in enumerate(zip(stops, dep_delays, arr_delays)):
        t = t0 + pd.Timedelta(minutes=10 * i)
        rows.append(row(trip, bpuic, day=day,
                        arr=None if a is None else str(t), arr_real=None if a is None else str(t + pd.Timedelta(seconds=a)),
                        dep=None if d is None else str(t), dep_real=None if d is None else str(t + pd.Timedelta(seconds=d)), **kw))
    return rows


def test_p2_adds_the_segment_offset_to_the_departure_delay():
    # Training: departing A at +60 s, arriving B at +20 s: offset -40 s on A->B.
    train, _ = prepared(sum((offset_trip(f"tr{i}", [60, 60, None], [None, 20, 30]) for i in range(MIN_CELL)), []))
    test, _ = prepared(offset_trip("te", [200, 100, None], [None, 0, 0], day="2026-06-17", start="2026-06-17 08:00"))
    p = predict(make_pairs(test)[0], fit_p1(train), fit_p2(train)).set_index(["origin_seq", "h"])
    assert p.loc[(0, "1"), "P2"] == 200 - 40 and p.loc[(0, "1"), "p2_level"] == "line_direction_segment"
    assert p.loc[(1, "1"), "P2"] == 100 + (30 - 60)   # B->C offset: arrival C +30, departure B +60


def test_p2_falls_back_and_never_reads_the_truth():
    train, _ = prepared(sum((offset_trip(f"tr{i}", [60, 60, None], [None, 20, 30], line="S2") for i in range(MIN_CELL)), []))
    test, _ = prepared(offset_trip("te", [200, 100, None], [None, 0, 0], day="2026-06-17", start="2026-06-17 08:00"))
    pairs = make_pairs(test)[0]
    a = predict(pairs, fit_p1(train), fit_p2(train))
    b = predict(pairs.assign(y=pairs.y + 5000), fit_p1(train), fit_p2(train))
    assert np.allclose(a["P2"], b["P2"])
    assert set(a.p2_level) == {"segment"}           # other line (S1 vs S2): stop k x target stop
    few, _ = prepared(sum((offset_trip(f"tr{i}", [60, 60, None], [None, 20, 30]) for i in range(MIN_CELL - 1)), []))
    c = predict(pairs, fit_p1(few), fit_p2(few)).set_index(["origin_seq", "h"])
    assert c.loc[(0, "1"), "p2_level"] == "all"     # offset of horizon 1 over all pairs: median of -40 and -30
    assert c.loc[(0, "1"), "P2"] == 200 - 35
