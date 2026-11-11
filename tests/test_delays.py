"""Delay computation: statuses, midnight, wrong dates, clock changes, seconds, copies, repeated visits."""

import numpy as np
import pandas as pd
import pytest

from trains.delays import compute

DAY = "2026-06-10"


def stop(bpuic, arr=None, arr_real=None, dep=None, dep_real=None, arr_status="REAL", dep_status="REAL",
         trip="t1", day=DAY, cancelled=False):
    ts = lambda value: pd.Timestamp(value) if value else pd.NaT  # noqa: E731
    return {
        "BETRIEBSTAG": pd.Timestamp(day), "FAHRT_BEZEICHNER": trip, "BETREIBER_ABK": "X", "LINIEN_ID": "1",
        "LINIEN_TEXT": "IR1", "VERKEHRSMITTEL_TEXT": "IR", "ZUSATZFAHRT_TF": False, "FAELLT_AUS_TF": cancelled,
        "BPUIC": bpuic, "HALTESTELLEN_NAME": bpuic,
        "ANKUNFTSZEIT": ts(arr), "AN_PROGNOSE": ts(arr_real), "AN_PROGNOSE_STATUS": arr_status if arr else None,
        "ABFAHRTSZEIT": ts(dep), "AB_PROGNOSE": ts(dep_real), "AB_PROGNOSE_STATUS": dep_status if dep else None,
        "DURCHFAHRT_TF": False,
    }


def run(*rows):
    out, counts = compute(pd.DataFrame(list(rows)))
    return out, counts


def arrival(out, bpuic, visit=1):
    return out.loc[(out.BPUIC == bpuic) & (out.visit == visit)].iloc[0]


# --- seconds and statuses -------------------------------------------------------------------

def test_delay_in_seconds_against_planned_minute():
    out, counts = run(stop("A", dep="2026-06-10 10:00", dep_real="2026-06-10 10:00:42"),
                      stop("B", arr="2026-06-10 10:10", arr_real="2026-06-10 10:11:30"))
    assert out.dep_delay_s.iloc[0] == 42
    assert arrival(out, "B").arr_delay_s == 90
    assert not arrival(out, "B").arr_on_minute


def test_actual_rounded_to_minute_is_kept_and_flagged():
    out, counts = run(stop("B", arr="2026-06-10 10:10", arr_real="2026-06-10 10:12:00"))
    assert out.arr_delay_s.iloc[0] == 120
    assert out.arr_on_minute.iloc[0]
    assert counts["arr_on_minute"] == 1


def test_early_arrival_is_negative():
    out, _ = run(stop("B", arr="2026-06-10 10:10", arr_real="2026-06-10 10:09:15"))
    assert out.arr_delay_s.iloc[0] == -45


@pytest.mark.parametrize("status", ["PROGNOSE", "GESCHAETZT", "UNBEKANNT", None])
def test_only_real_is_a_measurement(status):
    # The actual time equals the planned time: a wrong rule would turn it into a delay of 0.
    row = stop("B", arr="2026-06-10 10:10", arr_real="2026-06-10 10:10:00")
    row["AN_PROGNOSE_STATUS"] = status
    out, counts = run(row)
    assert np.isnan(out.arr_delay_s.iloc[0])
    assert counts["arr_measured"] == 0
    key = f"arr_status_{status}" if status else "arr_status_missing"
    assert counts[key] == 1


def test_cancelled_stop_is_never_a_delay_even_with_real_status():
    out, counts = run(stop("B", arr="2026-06-10 10:10", arr_real="2026-06-10 10:10:00", cancelled=True))
    assert np.isnan(out.arr_delay_s.iloc[0])
    assert counts["cancelled_stops"] == 1
    assert counts["arr_real_but_cancelled"] == 1


def test_real_status_without_time_gives_no_delay():
    out, counts = run(stop("B", arr="2026-06-10 10:10", arr_real=None))
    assert np.isnan(out.arr_delay_s.iloc[0])
    assert counts["arr_real_without_time"] == 1


# --- midnight and wrong dates ---------------------------------------------------------------

def test_trip_across_midnight_correctly_dated():
    out, counts = run(stop("A", dep="2026-06-10 23:50", dep_real="2026-06-10 23:51:00"),
                      stop("B", arr="2026-06-10 23:55", arr_real="2026-06-11 00:03:00"),
                      stop("C", arr="2026-06-11 00:05", arr_real="2026-06-11 00:12:30"))
    assert arrival(out, "B").arr_delay_s == 480
    assert arrival(out, "C").arr_delay_s == 450
    assert counts["arr_day_shifted"] == 0
    assert list(out.BPUIC) == ["A", "B", "C"]


def test_actual_dated_on_operating_day_after_midnight_is_moved_one_day():
    # The error seen in June 2026: planned 00:10 on the next day, actual dated on the operating day.
    out, counts = run(stop("B", arr="2026-06-11 00:10", arr_real="2026-06-10 00:11:05"))
    assert out.arr_delay_s.iloc[0] == 65
    assert out.arr_day_shift.iloc[0] == 1
    assert counts["arr_day_shifted"] == 1


def test_actual_dated_one_day_late_is_moved_back():
    out, _ = run(stop("B", arr="2026-06-10 23:59", arr_real="2026-06-11 23:58:30"))
    assert out.arr_delay_s.iloc[0] == -30
    assert out.arr_day_shift.iloc[0] == -1


def test_long_real_delay_under_12_hours_is_not_moved():
    out, counts = run(stop("B", arr="2026-06-10 10:00", arr_real="2026-06-10 14:00:00"))
    assert out.arr_delay_s.iloc[0] == 4 * 3600
    assert counts["arr_day_shifted"] == 0


def test_early_by_more_than_30_minutes_is_kept_but_suspect():
    out, counts = run(stop("B", arr="2026-06-10 10:00", arr_real="2026-06-10 09:20:00"),
                      stop("C", arr="2026-06-10 10:30", arr_real="2026-06-10 10:05:00"))
    assert arrival(out, "B").arr_delay_s == -2400 and arrival(out, "B").arr_suspect_early
    assert arrival(out, "C").arr_delay_s == -1500 and not arrival(out, "C").arr_suspect_early
    assert counts["arr_suspect_early"] == 1


# --- clock changes (Europe/Zurich, 2026: 29 March and 25 October) ---------------------------

def test_spring_forward_delay_across_the_change():
    # 01:58 CET and 03:01 CEST are 3 minutes apart, not 63.
    out, _ = run(stop("B", arr="2026-03-29 01:58", arr_real="2026-03-29 03:01:00", day="2026-03-29"))
    assert out.arr_delay_s.iloc[0] == 180


def test_fall_back_delay_across_the_change():
    # 01:50 CEST is 23:50 UTC; 03:05 CET is 02:05 UTC: 135 minutes, not 75.
    out, _ = run(stop("B", arr="2026-10-25 01:50", arr_real="2026-10-25 03:05:00", day="2026-10-25"))
    assert out.arr_delay_s.iloc[0] == 135 * 60


def test_nonexistent_local_time_gives_no_delay_and_is_counted():
    out, counts = run(stop("B", arr="2026-03-29 01:58", arr_real="2026-03-29 02:30:00", day="2026-03-29"))
    assert np.isnan(out.arr_delay_s.iloc[0])
    assert counts["arr_dst_unresolved"] == 1 and counts["arr_measured"] == 0


def test_ambiguous_local_time_gives_no_delay_and_is_counted():
    out, counts = run(stop("B", arr="2026-10-25 02:20", arr_real="2026-10-25 02:30:00", day="2026-10-25"))
    assert np.isnan(out.arr_delay_s.iloc[0])
    assert counts["arr_dst_unresolved"] == 1


def test_ordinary_day_is_not_affected_by_time_zone():
    out, counts = run(stop("B", arr="2026-06-10 02:20", arr_real="2026-06-10 02:30:00"))
    assert out.arr_delay_s.iloc[0] == 600 and counts["arr_dst_unresolved"] == 0


# --- copies, repeated visits, order ---------------------------------------------------------

def test_exact_copies_are_removed_and_counted():
    trip = [stop("A", dep="2026-06-10 11:02", dep_real="2026-06-10 11:02:41"),
            stop("B", arr="2026-06-10 11:17", arr_real="2026-06-10 11:19:01",
                 dep="2026-06-10 11:17", dep_real="2026-06-10 11:18:18"),
            stop("C", arr="2026-06-10 11:49", arr_real="2026-06-10 11:50:35")]
    out, counts = run(*trip, *trip[1:])
    assert len(out) == 3 and counts["exact_copies_removed"] == 2
    assert counts["repeated_visits"] == 0
    assert arrival(out, "B").arr_delay_s == 121


def test_stop_served_twice_keeps_both_visits():
    # Like the R72 at Monthey-En Place: out to a terminus stop, reverse, back 10 minutes later.
    out, counts = run(
        stop("A", dep="2026-06-10 07:17", dep_real="2026-06-10 07:17:09"),
        stop("E", arr="2026-06-10 07:21", arr_real="2026-06-10 07:20:02", dep="2026-06-10 07:21", dep_real="2026-06-10 07:20:17"),
        stop("V", arr="2026-06-10 07:24", arr_real="2026-06-10 07:22:08", dep="2026-06-10 07:29", dep_real="2026-06-10 07:30:37"),
        stop("E", arr="2026-06-10 07:31", arr_real="2026-06-10 07:32:29", dep="2026-06-10 07:31", dep_real="2026-06-10 07:32:43"),
        stop("C", arr="2026-06-10 07:33", arr_real="2026-06-10 07:34:27"),
    )
    assert len(out) == 5 and counts["exact_copies_removed"] == 0 and counts["repeated_visits"] == 1
    assert list(out.BPUIC) == ["A", "E", "V", "E", "C"]
    assert arrival(out, "E", visit=1).arr_delay_s == -58
    assert arrival(out, "E", visit=2).arr_delay_s == 89
    assert not out.duplicated(["BETRIEBSTAG", "FAHRT_BEZEICHNER", "stop_seq"]).any()


def test_one_visit_cancelled_the_other_measured():
    out, _ = run(
        stop("E", arr="2026-06-10 11:23", arr_real=None, arr_status="UNBEKANNT", cancelled=True),
        stop("E", arr="2026-06-10 11:31", arr_real="2026-06-10 11:32:00"),
    )
    assert np.isnan(arrival(out, "E", visit=1).arr_delay_s)
    assert arrival(out, "E", visit=2).arr_delay_s == 60


def test_diverted_train_keeps_file_order_and_is_flagged():
    # Like an S7 in June 2026: diverted through F, the skipped stop K keeps its planned time (05:24,
    # before F at 05:27) but has no actual time. The actual times follow the file order.
    out, counts = run(
        stop("B", dep="2026-06-10 05:20", dep_real="2026-06-10 05:20:16"),
        stop("F", arr="2026-06-10 05:27", arr_real="2026-06-10 05:24:30"),
        stop("K", arr="2026-06-10 05:24", arr_real=None, arr_status="UNBEKANNT"),
        stop("O", arr="2026-06-10 05:29", arr_real="2026-06-10 05:29:15"),
    )
    assert list(out.BPUIC) == ["B", "F", "K", "O"] and list(out.stop_seq) == [0, 1, 2, 3]
    assert out.order_conflict.all() and out.backward_min.iloc[0] == 3
    assert counts["trips_order_conflict"] == 1 and counts["trips_backward_30min"] == 0
    assert np.isnan(arrival(out, "K").arr_delay_s)


def test_trip_in_time_order_has_no_conflict():
    out, counts = run(stop("A", dep="2026-06-10 10:00", dep_real="2026-06-10 10:00:10"),
                      stop("B", arr="2026-06-10 10:10", arr_real="2026-06-10 10:10:10"))
    assert not out.order_conflict.any() and counts["trips_order_conflict"] == 0


def test_cancelled_block_at_end_is_flagged_as_a_long_backward_step():
    # Like an IC5 in June 2026: run Biel-Yverdon-Morges-Geneva, with the skipped stops Renens and
    # Lausanne listed at the end of the trip, cancelled.
    out, counts = run(stop("BI", dep="2026-06-10 05:18", dep_real="2026-06-10 05:18:20"),
                      stop("YV", arr="2026-06-10 05:58", arr_real="2026-06-10 05:58:05"),
                      stop("GE", arr="2026-06-10 06:54", arr_real="2026-06-10 06:56:21"),
                      stop("RE", arr="2026-06-10 06:18", arr_real=None, arr_status="UNBEKANNT", cancelled=True),
                      stop("LS", arr="2026-06-10 06:26", arr_real=None, arr_status="UNBEKANNT", cancelled=True))
    assert out.backward_min.iloc[0] == 36 and counts["trips_backward_30min"] == 1
    assert list(out.BPUIC) == ["BI", "YV", "GE", "RE", "LS"]
    assert out.arr_delay_s.iloc[3:].isna().all() and counts["cancelled_stops"] == 2


def test_trips_are_ordered_separately_and_contiguity_is_checked():
    out, counts = run(stop("A", dep="2026-06-10 09:00", dep_real="2026-06-10 09:00:00", trip="t2"),
                      stop("A", dep="2026-06-10 10:00", dep_real="2026-06-10 10:00:00", trip="t1"),
                      stop("B", arr="2026-06-10 09:10", arr_real="2026-06-10 09:10:00", trip="t2"))
    assert counts["trips"] == 2 and counts["trips_under_2_stops"] == 1
    assert counts["trips_not_contiguous"] == 1
    t2 = out[out.FAHRT_BEZEICHNER == "t2"]
    assert list(t2.BPUIC) == ["A", "B"] and list(t2.stop_seq) == [0, 1]


def test_degenerate_trip_has_no_measurement():
    # The TRN trip at Fleurier: an arrival row and a departure row at the same stop, PROGNOSE only.
    out, counts = run(stop("F", dep="2026-06-10 17:51", dep_real="2026-06-10 18:06:04", dep_status="PROGNOSE"),
                      stop("F", arr="2026-06-10 17:51", arr_real="2026-06-10 17:51:00", arr_status="PROGNOSE"))
    assert counts["repeated_visits"] == 1
    assert counts["arr_measured"] == 0 and counts["dep_measured"] == 0


def test_ingest_skips_macos_resource_files():
    from trains.ingest import is_day
    assert is_day("2024-11-19_IstDaten.csv") and is_day("2025-01-28_istdaten.csv")
    assert not is_day("__MACOSX/._2024-11-19_IstDaten.csv") and not is_day("._x.csv") and not is_day("readme.txt")
