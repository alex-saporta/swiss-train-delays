"""The grid frozen on 10 November 2026, reduced the same day (study notes, section 5).

    uv run python -m trains.grid                 # every step of every fold; finished steps are skipped
    uv run python -m trains.grid --folds 1       # the first fold only, to measure time and memory

Test weeks: the 2nd complete week (Monday to Sunday inside the month) of each month from
November 2024 to October 2025. Each fold trains on the 2 weeks before a validation week, which
comes just before the test week. P0-P2 and M1 learn on those 3 weeks; G1 refits on them with tree
counts fixed from the June 2026 pilot (fold of 22 June, the same size); R1 and N1 learn on the
2 weeks and stop early on the validation week. N1 and "G1 + neighbours" run on every other
month only. Per-pair forecasts go to results/predictions/grid/<family>/, one JSON per step to
results/grid/.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from trains import baselines, gbm, gnn, gru, markov
from trains.neighbors import Graph
from trains.split import Fold
from trains.strata import save

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "grid"
PREDICTIONS = ROOT / "results" / "predictions" / "grid"
PILOT = ROOT / "results" / "gbm" / "2026-06" / "offset"
MONTHS = pd.period_range("2024-11", "2025-10", freq="M")
EVERY_OTHER = {"2024-11", "2025-01", "2025-03", "2025-05", "2025-07", "2025-09"}  # reduced grid, before the amendment below
NEIGHBOUR_MONTHS = {str(m) for m in MONTHS}  # amendment of 10 November 2026, evening: N1 and G1 + nb on all 12 weeks
QUANTILE_SPEEDUP = 3  # learning rate 0.15 instead of 0.05
QUANTILE_EXTRA = {"q10": {"learning_rate": 0.15}, "q90": {"learning_rate": 0.15}}
MAX_EPOCHS = 20  # amendment of 10 November 2026, evening (10 at the freeze): the GRU was still improving at epoch 10


def test_week(month: pd.Period) -> pd.Timestamp:
    """Monday of the 2nd week lying entirely inside the month."""
    first = month.start_time
    monday = first + pd.Timedelta(days=(7 - first.day_of_week) % 7)
    return monday + pd.Timedelta(weeks=1)


def fold(month: pd.Period) -> Fold:
    week = test_week(month)
    return Fold(test_week=week, train_weeks=(week - pd.Timedelta(weeks=3), week - pd.Timedelta(weeks=2)),
                validation_weeks=(week - pd.Timedelta(weeks=1),))


def baseline_fold(f: Fold) -> Fold:
    """P0-P2 and M1 have nothing to tune: they learn on the training and validation weeks."""
    return Fold(test_week=f.test_week, train_weeks=(*f.train_weeks, *f.validation_weeks), validation_weeks=())


def pilot_trees() -> dict:
    """{(h, loss): trees} from the pilot fold of 22 June 2026; quantiles divided by 3, at most 500."""
    out = {}
    for h in baselines.HORIZONS:
        models = json.loads((PILOT / f"2026-06-22_h{h}.json").read_text(encoding="utf-8"))["models"]
        for loss, info in models.items():
            n = info["trees"]
            out[(h, loss)] = min(500, max(1, round(n / QUANTILE_SPEEDUP))) if loss in QUANTILE_EXTRA else n
    return out


def write(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    partial.replace(path)


def neural(kind: str, f: Fold, cache: dict) -> dict:
    """R1 or N1 on one fold: train on the training weeks, stop early on validation, forecast the test week."""
    start = time.perf_counter()
    train_stops, valid_stops, test_stops, counts = gbm.load_sets(f, cache)
    if kind == "R1":
        tr = gru.Data(train_stops)
        va, te = gru.Data(valid_stops, tr.vocab), gru.Data(test_stops, tr.vocab)
        model, history = gru.train(tr, va, max_epochs=MAX_EPOCHS)
        pred = gru.predict(model, te)
    else:
        graph = Graph(pd.concat([train_stops, valid_stops, test_stops], ignore_index=True))  # planned timetable only
        tr = gnn.Data(train_stops, graph)
        va, te = gnn.Data(valid_stops, graph, tr.vocab), gnn.Data(test_stops, graph, tr.vocab)
        model, history = gnn.train(tr, va, gnn.normalized_adjacency(graph), max_epochs=MAX_EPOCHS)
        pred = gnn.predict(model, te)
    q = np.sort(pred[:, 1:], axis=1)
    frame = te.pairs.rename(columns={"dep_delay_k": "dep_delay_s"}).assign(
        **{f"{kind}-mean": pred[:, 0], f"{kind}-median": pred[:, 2], f"{kind}-q10": q[:, 0], f"{kind}-q90": q[:, 2]})
    save(frame, [f"{kind}-mean", f"{kind}-median", f"{kind}-q10", f"{kind}-q90"],
         PREDICTIONS / kind / f"{f.test_week.date().isoformat()}.parquet")
    scores = {h: {k.replace("R1", kind): v for k, v in s.items()} for h, s in gru.scores(pred, te.pairs).items()}
    return {"max_epochs": MAX_EPOCHS, "counts": {**counts, "train_pairs": len(tr.pairs), "validation_pairs": len(va.pairs), "test_pairs": len(te.pairs)},
            "history": history, "scores": scores, "seconds": round(time.perf_counter() - start, 1)}


def run(month: pd.Period, steps: list[str], caches: dict, trees: dict) -> None:
    """caches: "tuples" for P0-P2 and M1 (stops, counts), "frames" for G1, R1 and N1 (stops)."""
    f = fold(month)
    week = f.test_week.date().isoformat()
    for step in steps:
        if step in ("N1", "G1+nb") and str(month) not in NEIGHBOUR_MONTHS:
            continue
        path = RESULTS / step / f"{week}.json"
        if path.exists():
            print("done already:", step, week, flush=True)
            continue
        start = time.perf_counter()
        print(time.strftime("%H:%M"), step, week, flush=True)
        if step == "baselines":
            result = baselines.run_fold(baseline_fold(f), caches["tuples"], False, PREDICTIONS / "baselines" / f"{week}.parquet")
        elif step == "M1":
            result = markov.run_fold(baseline_fold(f), caches["tuples"], False, PREDICTIONS / "M1" / f"{week}.parquet")
        elif step in ("G1", "G1+nb"):
            nb = step == "G1+nb"
            folder = RESULTS / "gbm" / step
            gbm.run_fold(f, caches["frames"], list(baselines.HORIZONS), ["l2", "q50"] if nb else list(gbm.LOSSES), folder,
                         target="offset", save_dir=PREDICTIONS / step, neighbours=nb, trees=trees, extra=QUANTILE_EXTRA)
            parts = [json.loads((folder / f"{week}_h{h}.json").read_text(encoding="utf-8")) for h in baselines.HORIZONS]
            result = {"horizons": parts, "seconds": round(time.perf_counter() - start, 1)}
        elif step in ("R1", "N1"):
            result = neural(step, f, caches["frames"])
        else:
            raise ValueError(step)
        result |= {"step": step, "test_week": week, "fold": {"train": [str(w.date()) for w in f.train_weeks],
                                                              "validation": [str(w.date()) for w in f.validation_weeks]}}
        write(path, result)
        print(time.strftime("%H:%M"), step, week, round(time.perf_counter() - start), "s", flush=True)
        gc.collect()
    # keep only the days the next fold needs
    for cache in caches.values():
        for day in [d for d in cache if d < f.test_week - pd.Timedelta(weeks=2)]:
            del cache[day]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, default=None, help="only the first folds")
    parser.add_argument("--steps", nargs="*", default=["baselines", "M1", "G1", "R1", "G1+nb", "N1"])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    trees, caches = pilot_trees(), {"tuples": {}, "frames": {}}
    for month in MONTHS[: args.folds]:
        run(month, args.steps, caches, trees)
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
