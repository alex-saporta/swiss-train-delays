"""Exploratory runs: the segment offset never sees the row's own week, and the conformal margin covers."""

import numpy as np
import pandas as pd

from trains.explore import Linear, conformal_margin, seg_apply, seg_learning, seg_tables


def pairs(n_per_week=60, weeks=("2025-03-03", "2025-03-10", "2025-03-17"), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, w in enumerate(weeks):
        day = pd.Timestamp(w) + pd.to_timedelta(rng.integers(0, 7, n_per_week), unit="D")
        dep = rng.normal(60, 30, n_per_week)
        rows.append(pd.DataFrame({"BETRIEBSTAG": day, "h": "1", "line": "SBB|S1", "direction": 8500001, "stop_k": 1,
                                  "target_stop": 2, "dep_delay_k": dep, "y": dep - 30 + 10 * i}))
    return pd.concat(rows, ignore_index=True)


def test_learning_rows_are_coded_without_their_own_week():
    p = pairs()
    base = seg_learning(p)
    week = p["BETRIEBSTAG"] < "2025-03-10"
    changed = p.assign(y=np.where(week, p["y"] + 1000, p["y"]))
    after = seg_learning(changed)
    assert np.allclose(after[week], base[week])          # own week changed: own coding unchanged
    assert not np.allclose(after[~week], base[~week])     # other weeks do see it
    assert np.allclose(base[week], -15)                   # weeks 2 and 3 only: offsets -20 and -10

def test_apply_never_reads_the_target():
    learn, target = pairs(), pairs(seed=1)
    tables = seg_tables(learn)
    a = seg_apply(target, tables)
    b = seg_apply(target.drop(columns=["y"]), tables)
    assert np.allclose(a, b)
    small = learn.iloc[:10]  # fewer than 20 observations: falls back to the horizon median
    assert np.allclose(seg_apply(target, seg_tables(small)), np.median(small["y"] - small["dep_delay_k"]))


def test_conformal_margin_reaches_the_coverage():
    rng = np.random.default_rng(0)
    y_cal, y_new = rng.normal(0, 1, 5000), rng.normal(0, 1, 50000)
    lo, hi = np.full(5000, -0.5), np.full(5000, 0.5)       # too narrow: about 38 % coverage
    m = conformal_margin(lo, hi, y_cal)
    assert m > 0 and abs(((y_new >= -0.5 - m) & (y_new <= 0.5 + m)).mean() - 0.8) < 0.02
    wide = conformal_margin(np.full(5000, -3.0), np.full(5000, 3.0), y_cal)
    assert wide < 0                                        # too wide: the margin narrows it


def test_linear_inputs_are_finite_with_missing_values():
    p = pairs().assign(seg_offset=np.nan)
    from trains.gbm import NUMERIC
    for c in NUMERIC:
        p[c] = np.where(np.arange(len(p)) % 3 == 0, np.nan, np.arange(len(p), dtype=float))
    x = Linear(p).inputs(p)
    assert np.isfinite(x).all() and x.shape[1] == 2 * (len(NUMERIC) + 1)
