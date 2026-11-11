"""Grid: test weeks, folds without overlap, tree counts from the pilot."""

import pandas as pd

from trains.grid import EVERY_OTHER, MONTHS, NEIGHBOUR_MONTHS, baseline_fold, fold, pilot_trees
from trains.grid import test_week as week_of


def test_test_week_is_the_second_complete_week_of_the_month():
    assert week_of(pd.Period("2024-11")) == pd.Timestamp("2024-11-11")   # 1 Nov 2024 is a Friday
    assert week_of(pd.Period("2025-09")) == pd.Timestamp("2025-09-08")   # 1 Sep 2025 is a Monday
    assert week_of(pd.Period("2025-03")) == pd.Timestamp("2025-03-10")
    for m in MONTHS:
        w = week_of(m)
        assert w.day_of_week == 0 and w.month == m.month and (w + pd.Timedelta(days=6)).month == m.month


def test_folds_are_two_training_weeks_then_validation_then_test():
    f = fold(pd.Period("2024-11"))
    assert f.train_weeks == (pd.Timestamp("2024-10-21"), pd.Timestamp("2024-10-28"))
    assert f.validation_weeks == (pd.Timestamp("2024-11-04"),) and max(f.validation_days) < min(f.test_days)
    b = baseline_fold(f)
    assert b.train_weeks == (*f.train_weeks, *f.validation_weeks) and b.test_week == f.test_week
    assert len(MONTHS) == 12 and len(EVERY_OTHER) == 6 and EVERY_OTHER <= {str(m) for m in MONTHS} == NEIGHBOUR_MONTHS


def test_pilot_trees_cover_every_horizon_and_loss():
    trees = pilot_trees()
    assert len(trees) == 16 and all(1 <= n <= 2000 for n in trees.values())
    assert all(trees[(h, q)] <= 500 for h in ("1", "3", "5", "terminus") for q in ("q10", "q90"))
