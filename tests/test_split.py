"""Leakage guards of the time split: weeks, folds, and the purge at each boundary."""

import numpy as np
import pandas as pd

from trains.split import complete_weeks, folds, purge

JUNE = pd.date_range("2026-06-01", "2026-06-30")  # Monday 1 to Tuesday 30


def test_weeks_start_on_monday_and_partial_week_is_left_out():
    weeks, partial = complete_weeks(JUNE)
    assert [w.day for w in weeks] == [1, 8, 15, 22] and all(w.day_of_week == 0 for w in weeks)
    assert partial == [pd.Timestamp("2026-06-29")]


def test_week_with_a_missing_day_is_not_complete():
    weeks, partial = complete_weeks(JUNE.drop(pd.Timestamp("2026-06-10")))
    assert pd.Timestamp("2026-06-08") in partial and pd.Timestamp("2026-06-08") not in weeks


def test_folds_train_strictly_before_test_with_expanding_window():
    fs = folds(JUNE)
    assert [f.test_week.day for f in fs] == [8, 15, 22]
    assert [len(f.train_weeks) for f in fs] == [1, 2, 3]
    for f in fs:
        assert max(f.train_days) < min(f.test_days)
        assert not set(f.train_days) & set(f.test_days)
        assert pd.Timestamp("2026-06-29") not in f.test_days + f.train_days


def test_sliding_window_keeps_the_last_weeks_only():
    fs = folds(JUNE, max_train_weeks=1)
    assert [f.train_weeks for f in fs] == [(pd.Timestamp("2026-06-01"),), (pd.Timestamp("2026-06-08"),),
                                           (pd.Timestamp("2026-06-15"),)]
    fs = folds(JUNE, max_train_weeks=2, validation_weeks=1)
    assert fs[-1].train_weeks == (pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-08"))
    assert fs[-1].validation_weeks == (pd.Timestamp("2026-06-15"),)


def test_validation_weeks_sit_between_train_and_test():
    fs = folds(JUNE, validation_weeks=1)
    assert [f.test_week.day for f in fs] == [15, 22]
    for f in fs:
        assert max(f.train_days) < min(f.validation_days) and max(f.validation_days) < min(f.test_days)
        assert not set(f.validation_days) & (set(f.train_days) | set(f.test_days))


def trip(day, trip_id, *times, delay=0.0):
    rows = []
    for t in times:
        rows.append({"BETRIEBSTAG": pd.Timestamp(day), "FAHRT_BEZEICHNER": trip_id,
                     "ANKUNFTSZEIT": pd.Timestamp(t), "ABFAHRTSZEIT": pd.NaT, "arr_delay_s": delay, "dep_delay_s": np.nan})
    return rows


def test_purge_drops_trips_crossing_the_boundary():
    earlier = pd.DataFrame(
        trip("2026-06-07", "day", "2026-06-07 10:00", "2026-06-07 11:00")
        + trip("2026-06-07", "night", "2026-06-07 23:50", "2026-06-08 00:20")             # planned after T
        + trip("2026-06-07", "late", "2026-06-07 23:30", "2026-06-07 23:55", delay=600)  # actual after T
    )
    later = pd.DataFrame(
        trip("2026-06-08", "early", "2026-06-07 22:40", "2026-06-08 00:10")   # starts before T
        + trip("2026-06-08", "first", "2026-06-08 00:02", "2026-06-08 00:30")
    )
    e, l, counts = purge(earlier, later)
    assert set(e.FAHRT_BEZEICHNER) == {"day"} and set(l.FAHRT_BEZEICHNER) == {"first"}
    assert counts["earlier_trips_dropped"] == 2 and counts["later_trips_dropped"] == 1


def test_after_purge_nothing_earlier_happens_after_the_later_set_starts():
    earlier = pd.DataFrame(trip("2026-06-07", "a", "2026-06-07 23:00", "2026-06-07 23:58", delay=150)
                           + trip("2026-06-07", "b", "2026-06-07 22:00", "2026-06-07 22:30", delay=30))
    later = pd.DataFrame(trip("2026-06-08", "c", "2026-06-08 00:05", "2026-06-08 00:40"))
    e, l, _ = purge(earlier, later)
    last_earlier = (e.ANKUNFTSZEIT + pd.to_timedelta(e.arr_delay_s, unit="s")).max()
    assert last_earlier < l.ANKUNFTSZEIT.min()
    assert set(e.FAHRT_BEZEICHNER) == {"b"}
