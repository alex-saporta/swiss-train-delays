"""M1: states, transitions, chaining of matrices, fallback, quantiles, leakage guards."""

import numpy as np
import pandas as pd

from tests.test_baselines import line_trip, prepared
from trains.baselines import make_pairs
from trains.markov import MIN_ROW, N_STATES, fit, forecast, matrices, point_forecasts, state, transitions


def test_state_bins_are_right_closed():
    assert list(state([-61, -60, -1, 0, 1, 60, 61, 180, 300, 600, 1200, 1201])) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7]
    assert state([np.nan])[0] == -1 and N_STATES == 8


def test_transitions_go_to_the_next_planned_stop_only():
    s, _ = prepared(line_trip("t", [0, 100, 200, 400]))
    t = transitions(s)
    assert list(zip(t.from_stop, t.to_stop)) == [("A", "B"), ("B", "C"), ("C", "D")]
    assert list(t.x) == [0, 100, 200] and list(t.y) == [100, 200, 400]


def test_transition_needs_real_at_both_ends():
    rows = line_trip("t", [0, 100, 200, 400])
    rows[2]["AN_PROGNOSE_STATUS"] = "PROGNOSE"
    t = transitions(prepared(rows)[0])
    assert list(zip(t.from_stop, t.to_stop)) == [("A", "B")]  # B->C has no REAL arrival at C, C->D no state at C


def many(delays, n=MIN_ROW, **kw):
    return prepared(sum((line_trip(f"tr{i}", delays, **kw) for i in range(n)), []))[0]


def test_matrices_chain_along_planned_segments():
    # Training: always 30 s at A, 120 s at B, 400 s at C, 700 s at D (states 2, 3, 5, 6).
    train = many([30, 120, 400, 700])
    model = fit(train)
    test, _ = prepared(line_trip("te", [30, 0, 0, 0], day="2026-06-17", start="2026-06-17 08:00"))
    pairs, _ = make_pairs(test)
    out, probs = forecast(test, pairs, model)
    at = lambda seq, h: probs[((out.origin_seq == seq) & (out.h == h)).to_numpy()][0]  # noqa: E731
    assert at(0, "1").argmax() == 3 and at(0, "1").max() == 1
    assert at(0, "3").argmax() == 6 and at(0, "terminus").argmax() == 6
    assert (out[out.origin_seq == 0].first_level == 0).all()
    assert (out[out.origin_seq > 0].first_level == -1).all()  # state 1 (0 s) never seen in training


def test_forecast_never_reads_the_target_truth():
    train = many([30, 120, 400, 700])
    model = fit(train)
    test_a, _ = prepared(line_trip("te", [30, 0, 0, 0], day="2026-06-17", start="2026-06-17 08:00"))
    test_b, _ = prepared(line_trip("te", [30, 5000, 5000, 5000], day="2026-06-17", start="2026-06-17 08:00"))
    pa, pb = make_pairs(test_a)[0], make_pairs(test_b)[0]
    _, probs_a = forecast(test_a, pa, model)
    _, probs_b = forecast(test_b, pb, model)
    first = (pa.origin_seq == 0).to_numpy()
    assert np.allclose(probs_a[first], probs_b[(pb.origin_seq == 0).to_numpy()])


def test_row_falls_back_to_segment_then_line_then_all():
    # Line S1 has too few transitions; line S2 on the same stops has enough: segment level is used.
    train = pd.concat([many([30, 120, 400], n=MIN_ROW - 1, line="S1"), many([30, 700, 700], line="S2")])
    keys = pd.DataFrame({"line": ["SBB|S1", "SBB|S9", "SBB|S1"], "direction": ["C", "C", "Z"],
                         "from_stop": ["A", "X", "Q"], "to_stop": ["B", "Y", "R"]})
    mats, level = matrices(keys, fit(train))
    assert level[0, 2] == 1 and mats[0, 2].argmax() == 6       # S1 A->B from state 2: segment (S2 data)
    assert level[2, 2] == 3                                    # unknown segment and line: all
    assert np.allclose(mats.sum(axis=2), 1)


def test_unseen_state_stays_in_place():
    keys = pd.DataFrame({"line": ["SBB|S1"], "direction": ["C"], "from_stop": ["A"], "to_stop": ["B"]})
    mats, level = matrices(keys, fit(many([30, 120, 400])))
    assert level[0, 7] == -1 and mats[0, 7, 7] == 1


def test_quantiles_of_a_mixture():
    model = {"means": np.array([np.nan, np.nan, 30.0, 120.0, np.nan, np.nan, np.nan, np.nan]),
             "quantiles": np.full((8, 201), np.nan)}
    model["quantiles"][2] = np.linspace(0, 60, 201)     # uniform on [0, 60]
    model["quantiles"][3] = np.linspace(60, 180, 201)   # uniform on [60, 180]
    probs = np.zeros((2, 8))
    probs[0, 2] = 1.0
    probs[1, 2], probs[1, 3] = 0.5, 0.5
    out = point_forecasts(probs, model)
    assert np.allclose(out["M1-median"], [30, 60], atol=0.01)
    assert np.allclose(out["M1-mean"], [30, 75])
    assert np.allclose(out["M1-q10"][0], 6, atol=0.01) and np.allclose(out["M1-q90"][1], 156, atol=0.01)
