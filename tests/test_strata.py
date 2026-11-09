"""Strata: bins of the departure delay at k, never the truth; counts, scores, saving and joining."""

import pandas as pd
import pytest

from tests.test_baselines import line_trip, prepared
from trains import markov
from trains.baselines import fit_p1, fit_p2, make_pairs, predict
from trains.strata import EDGES, KEYS, STRATA, join, save, score_strata, stratum


def test_strata_are_the_m1_states():
    assert tuple(EDGES) == tuple(markov.EDGES) and len(STRATA) == markov.N_STATES
    assert list(stratum([-61, -60, 0, 1, 60, 61, 180, 181, 1200, 1201])) == [0, 0, 1, 2, 2, 3, 3, 4, 6, 7]


def frame(y, dep, model, trips=None, days=None):
    n = len(y)
    return pd.DataFrame({"BETRIEBSTAG": pd.to_datetime(days or ["2026-06-15"] * n), "FAHRT_BEZEICHNER": trips or list("abcdefgh"[:n]),
                         "origin_seq": 0, "h": "1", "y": y, "dep_delay_s": dep, "P2": model})


def test_stratum_never_reads_the_truth():
    a = score_strata(frame([0.0, 0.0], [30.0, 400.0], [0.0, 0.0]))
    b = score_strata(frame([9000.0, -9000.0], [30.0, 400.0], [0.0, 0.0]))
    assert a["1"].keys() == b["1"].keys() == {"0 to 1 min", "5 to 10 min"}


def test_counts_and_scores_by_stratum():
    f = frame(y=[10.0, 30.0, 500.0, 700.0], dep=[20.0, 40.0, 400.0, 400.0], model=[20.0, 20.0, 600.0, 600.0],
              trips=["a", "b", "c", "c"], days=["2026-06-15", "2026-06-16", "2026-06-16", "2026-06-16"])
    f = f.assign(origin_seq=[0, 0, 0, 1], **{"P2-q10": [0.0, 0.0, 450.0, 450.0], "P2-q90": [50.0, 25.0, 650.0, 650.0]})
    s = score_strata(f)["1"]
    small, big = s["0 to 1 min"], s["5 to 10 min"]
    assert (small["pairs"], small["trips"], small["days"]) == (2, 2, 2) and (big["pairs"], big["trips"], big["days"]) == (2, 1, 1)
    assert small["P2"]["mae"] == 10 and small["P2"]["bias"] == 0 and big["P2"]["mae"] == 100
    assert small["P2-interval_80"]["coverage"] == 0.5 and big["P2-interval_80"]["coverage"] == 0.5
    assert "P2-q10" not in small


def test_save_and_join(tmp_path):
    s, _ = prepared(line_trip("t", [10, 20, 40, 80, 160, 320]))
    pairs, _ = make_pairs(s)
    out = predict(pairs, fit_p1(s), fit_p2(s))
    save(out, ["P0", "P2"], tmp_path / "a.parquet")
    a = pd.read_parquet(tmp_path / "a.parquet")
    assert list(a.columns) == [*KEYS, "y", "dep_delay_s", "P0", "P2"] and len(a) == len(pairs)
    assert not list(tmp_path.glob("*.part"))
    other = a[[*KEYS, "y", "dep_delay_s"]].assign(M1=1.0)
    assert len(join([a, other.sample(frac=1, random_state=0)])) == len(a)
    with pytest.raises(AssertionError):
        join([a, other.iloc[1:]])
