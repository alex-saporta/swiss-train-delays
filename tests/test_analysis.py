"""Analysis: Holm correction, comparisons and the perturbation flag (known before the forecast)."""

import numpy as np
import pandas as pd

from tests.test_baselines import line_trip, prepared
from trains.analysis import compare, holm, line_perturbation
from trains.neighbors import instants


def test_holm_is_monotone_and_capped():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(out["a"], 0.03) and np.isclose(out["c"], 0.06) and np.isclose(out["b"], 0.06)
    assert holm({"a": 0.9, "b": 0.8})["a"] == 1.0


def test_compare_uses_weekly_differences():
    rng = np.random.default_rng(0)
    per_week = {f"w{i}": {"1": {"n": 100, "m": {"abs_sum": 900.0 + rng.normal()}, "r": {"abs_sum": 1000.0}}} for i in range(12)}
    c = compare(per_week, "m", "r", "1")
    assert c["weeks"] == 12 and c["weeks_better"] == 12 and c["t_p"] < 1e-6 and np.isclose(c["relative_change"], -0.1, atol=1e-3)
    assert compare({"w": per_week["w0"]}, "m", "r", "1") is None


def test_perturbation_uses_only_earlier_arrivals_of_the_line():
    # seven trips A-B-C, 5 min late everywhere, leaving A at 07:00, 07:10, ... 08:00
    rows = sum((line_trip(f"t{i}", [300, 300, 300], start=str(pd.Timestamp("2026-06-10 07:00") + pd.Timedelta(minutes=10 * i)),
                          stops="ABC") for i in range(7)), [])
    s, _ = prepared(rows)
    at = lambda hhmm: np.repeat(instants(pd.Series(pd.to_datetime([f"2026-06-10 {hhmm}"])), pd.Series([0.0])), len(s))  # noqa: E731
    assert not line_perturbation(s, at("07:30")).any()   # only 3 arrivals before 07:30
    assert line_perturbation(s, at("08:00")).all()       # 9 arrivals in the hour before, all 5 min late
    split = s.assign(line=np.where(s["FAHRT_BEZEICHNER"] == "t6", "SBB|S2", s["line"]))
    flags = line_perturbation(split, at("08:00"))
    assert flags[(split["line"] != "SBB|S2").to_numpy()].all() and not flags[(split["line"] == "SBB|S2").to_numpy()].any()
