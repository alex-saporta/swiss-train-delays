"""Train, validation and test weeks, with a rolling origin, and the purge at each boundary.

A week runs Monday to Sunday by operating day (BETRIEBSTAG), so a trip is never split between
two sets. Only complete weeks (7 operating days present) are used; a partial week is reported.

Operating days overlap in time: in June 2026 Sunday trips ran until about 02:06 on Monday, while
Monday trips started at 00:02 (one at 22:40 on Sunday). So at each boundary T (00:00 local time
of the first day of the later set):
- a trip of the earlier set is dropped if any of its times, planned or actual, is at or after T;
- a trip of the later set is dropped if its first planned time is before T.
Then nothing in an earlier set happens after anything in the later set starts.
"""

from dataclasses import dataclass

import pandas as pd

from trains.delays import TRIP


@dataclass(frozen=True)
class Fold:
    test_week: pd.Timestamp
    train_weeks: tuple[pd.Timestamp, ...]
    validation_weeks: tuple[pd.Timestamp, ...]

    def days(self, weeks: tuple[pd.Timestamp, ...]) -> list[pd.Timestamp]:
        return [week + pd.Timedelta(days=i) for week in weeks for i in range(7)]

    @property
    def train_days(self):
        return self.days(self.train_weeks)

    @property
    def validation_days(self):
        return self.days(self.validation_weeks)

    @property
    def test_days(self):
        return self.days((self.test_week,))


def week_start(days) -> pd.Series:
    days = pd.Series(pd.to_datetime(days))
    return days - pd.to_timedelta(days.dt.day_of_week, unit="D")


def complete_weeks(days) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """(complete weeks, partial weeks), each week named by its Monday."""
    days = pd.Series(pd.to_datetime(sorted(set(days))))
    sizes = days.groupby(week_start(days).to_numpy()).size()
    return list(sizes.index[sizes == 7]), list(sizes.index[sizes < 7])


def folds(days, min_train_weeks: int = 1, validation_weeks: int = 0, max_train_weeks: int | None = None) -> list[Fold]:
    """One fold per test week. Training uses the earlier complete weeks: all of them (expanding
    window, the default) or only the last `max_train_weeks` (sliding window of fixed size). The
    `validation_weeks` just before the test week are held out for validation."""
    weeks, _ = complete_weeks(days)
    out = []
    for i in range(min_train_weeks + validation_weeks, len(weeks)):
        train = weeks[: i - validation_weeks]
        if max_train_weeks is not None:
            train = train[-max_train_weeks:]
        out.append(Fold(weeks[i], tuple(train), tuple(weeks[i - validation_weeks: i])))
    return out


def trip_bounds(stops: pd.DataFrame) -> pd.DataFrame:
    """First planned time and last known time (planned or actual) of each trip.

    Expects the output of trains.delays.compute (delays already moved to the right day)."""
    planned = stops[["ANKUNFTSZEIT", "ABFAHRTSZEIT"]]
    actual = pd.concat(
        [stops["ANKUNFTSZEIT"] + pd.to_timedelta(stops["arr_delay_s"], unit="s"),
         stops["ABFAHRTSZEIT"] + pd.to_timedelta(stops["dep_delay_s"], unit="s")], axis=1)
    frame = stops[TRIP].assign(first=planned.min(axis=1), last=pd.concat([planned, actual], axis=1).max(axis=1))
    return frame.groupby(TRIP).agg(first=("first", "min"), last=("last", "max")).reset_index()


def purge(earlier: pd.DataFrame, later: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Drop the trips that cross the boundary between two consecutive sets of stops."""
    boundary = later["BETRIEBSTAG"].min()
    early_bounds, late_bounds = trip_bounds(earlier), trip_bounds(later)
    drop_early = early_bounds.loc[early_bounds["last"] >= boundary, TRIP]
    drop_late = late_bounds.loc[late_bounds["first"] < boundary, TRIP]
    keep = lambda stops, drop: stops.merge(drop.assign(_drop=True), on=TRIP, how="left")["_drop"].isna().to_numpy()  # noqa: E731
    counts = {"boundary": boundary, "earlier_trips_dropped": len(drop_early), "later_trips_dropped": len(drop_late),
              "earlier_trips": len(early_bounds), "later_trips": len(late_bounds)}
    return earlier[keep(earlier, drop_early)], later[keep(later, drop_late)], counts
