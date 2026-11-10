"""G1: features known at k only, category encoding, scores, and one small training."""

import json

import numpy as np
import pandas as pd

from tests.test_baselines import line_trip, prepared
from trains.gbm import CATEGORICAL, FEATURES, build, encode, from_target, run_fold, score, to_target, train_one
from trains.split import Fold


def features_of(delays):
    s, _ = prepared(line_trip("t", delays))
    return build(s).set_index(["origin_seq", "h"])


def test_features_never_depend_on_stops_after_k():
    a = features_of([10, 20, 40, 80, 160, 320])
    b = features_of([10, 20, 40, 9000, 9000, 9000])
    known = [c for c in FEATURES if c != "origin_seq"]  # origin_seq is the index here
    for k in (0, 1, 2):
        pd.testing.assert_frame_equal(a.loc[k, known], b.loc[k, known])
    assert not a.loc[2, "y"].equals(b.loc[2, "y"])  # the targets do differ


def test_feature_values():
    f = features_of([10, 20, 40, 80, 160, 320])
    row = f.loc[(3, "1")]
    assert row.arr_delay_k == 80 and row.dep_delay_k == 80 and row.dwell_excess == 0
    assert row.change_1 == 40 and row.change_3 == 70 and row.max_so_far == 80 and row.origin_delay == 10
    assert row.stops_to_terminus == 2 and row.stops_ahead == 1 and row.planned_minutes == 10
    origin = f.loc[(0, "terminus")]
    assert np.isnan(origin.arr_delay_k) and origin.dep_delay_k == 10 and np.isnan(origin.change_1)
    assert origin.stops_ahead == 5 and origin.planned_minutes == 50


def test_unseen_category_becomes_missing():
    train = pd.DataFrame({c: ["a", "b"] for c in CATEGORICAL})
    test = pd.DataFrame({c: ["b", "z"] for c in CATEGORICAL})
    _, t = encode([train, test], reference=train)
    assert t["line"].isna().tolist() == [False, True]
    assert list(t["line"].cat.categories) == ["a", "b"]


def test_interval_score_sorts_crossed_quantiles():
    y = np.array([0.0, 10.0, 100.0])
    p = {"l2": np.array([0.0, 10.0, 50.0]), "q50": np.array([0.0, 10.0, 90.0]),
         "q10": np.array([-5.0, 20.0, 80.0]), "q90": np.array([5.0, 5.0, 95.0])}  # row 1 crossed
    s = score(y, p)
    assert s["interval_80"]["quantiles_crossed_share"] == 1 / 3
    assert s["interval_80"]["coverage"] == 2 / 3  # row 1 sorted to [5, 20] contains 10; row 2 misses 100
    assert s["G1-mean"]["mae"] == 50 / 3


def synthetic(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(60, 60, n)
    frame = pd.DataFrame({c: 0.0 for c in FEATURES if c not in CATEGORICAL}, index=range(n))
    frame["arr_delay_k"] = x
    for c in CATEGORICAL:
        frame[c] = rng.choice(["a", "b", "c"], n)
    frame["y"] = 0.5 * x + rng.normal(0, 5, n)
    return frame


def test_small_training_learns_and_reports_trees():
    train, valid, test = synthetic(4000, 0), synthetic(1000, 1), synthetic(1000, 2)
    train_e, valid_e = encode([train, valid], reference=train)
    refit = pd.concat([train, valid], ignore_index=True)
    refit_e, test_e = encode([refit, test], reference=refit)
    model, info = train_one(train_e, valid_e, refit_e, "l2")
    error = np.abs(model.predict(test_e[FEATURES]) - test["y"]).mean()
    assert error < 8 and 1 <= info["trees"] <= 2000 and model.num_trees() == info["trees"]


def test_offset_target_round_trip_uses_departure_delay_only():
    f = features_of([10, 20, 40, 80, 160, 320]).reset_index()
    learned = to_target(f, "offset")
    assert (learned["y"] == f["y"] - f["dep_delay_k"]).all() and (f["y"] != learned["y"]).any()
    assert np.allclose(from_target(learned["y"].to_numpy(), f.drop(columns="y"), "offset"), f["y"])  # no y needed
    assert to_target(f, "level")["y"].equals(f["y"])


def test_run_fold_writes_the_chosen_target(tmp_path):
    weeks = [pd.Timestamp("2026-06-01") + pd.Timedelta(weeks=i) for i in range(3)]
    fold = Fold(test_week=weeks[2], train_weeks=(weeks[0],), validation_weeks=(weeks[1],))
    cache = {}
    for d in fold.train_days + fold.validation_days + fold.test_days:
        day = d.date().isoformat()
        cache[d] = prepared(sum((line_trip(f"t{i}", [i, 40 + i, 80 + i, 120 + i], start=f"{day} 0{i}:00", day=day)
                                 for i in range(1, 8)), []))[0]
    for target in ("offset", "level"):
        folder = tmp_path / target
        folder.mkdir()
        run_fold(fold, cache, ["1"], ["l2", "q10", "q50", "q90"], folder, target=target, save_dir=folder / "pred")
        result = json.loads((folder / "2026-06-15_h1.json").read_text(encoding="utf-8"))
        assert result["target"] == target and result["scores"]["n"] > 0
        saved = pd.read_parquet(folder / "pred" / "2026-06-15_h1.parquet")
        name = "G1" if target == "offset" else "G1-level"
        assert len(saved) == result["scores"]["n"] and (saved[f"{name}-q10"] <= saved[f"{name}-q90"]).all()
        assert np.allclose(saved[f"{name}-mean"] - saved["y"], 0, atol=1e3) and saved["dep_delay_s"].notna().all()


def test_run_fold_with_neighbours_uses_the_12_columns(tmp_path):
    weeks = [pd.Timestamp("2026-06-01") + pd.Timedelta(weeks=i) for i in range(3)]
    fold = Fold(test_week=weeks[2], train_weeks=(weeks[0],), validation_weeks=(weeks[1],))
    cache = {}
    for d in fold.train_days + fold.validation_days + fold.test_days:
        day = d.date().isoformat()
        cache[d] = prepared(sum((line_trip(f"t{i}", [i, 40 + i, 80 + i, 120 + i], start=f"{day} 0{i}:00", day=day)
                                 for i in range(1, 8)), []))[0]
    run_fold(fold, cache, ["1"], ["l2", "q10", "q50", "q90"], tmp_path, save_dir=tmp_path / "pred", neighbours=True)
    result = json.loads((tmp_path / "2026-06-15_h1.json").read_text(encoding="utf-8"))
    from trains.neighbors import COLUMNS
    assert result["neighbours"] and set(COLUMNS) <= result["models"]["l2"]["importance_gain"].keys()
    saved = pd.read_parquet(tmp_path / "pred" / "2026-06-15_h1.parquet")
    assert "G1+nb-median" in saved.columns and len(saved) == result["scores"]["n"]
