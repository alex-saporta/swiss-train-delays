"""G1: LightGBM on summaries of the trip so far, one model per horizon and loss, on weekly folds.

    uv run python -m trains.gbm 2026-06                       # every fold and horizon
    uv run python -m trains.gbm 2026-06 --horizons 1 --losses l2 --max-folds 1   # to measure the time
    uv run python -m trains.gbm 2026-06 --target level        # the first version, which predicts y itself

Rules (study notes, 9 November 2026):
- Features known at the actual departure from k, on the trip only: delays at k (arrival, departure,
  their difference), change over the last 1 and 3 stops, maximum so far, delay at the origin, rank
  of k, planned stops to the terminus, planned travel time from k to the target, planned hour at the
  target, day of week, and the categories line, operator, product, stop k, target stop, direction.
- Target (amended 9 November 2026): the offset y - departure delay at k; the forecast adds that delay
  back. Predicting y itself ("level") missed large delays.
- One model per horizon and loss: L2 (G1-mean), quantiles 0.5 (G1-median), 0.1 and 0.9.
- One validation week between training and test, purged at both boundaries. The number of trees is
  chosen by early stopping on it, then the model is refit on training + validation weeks.
- Fixed settings: num_leaves 63, learning_rate 0.05, min_data_in_leaf 200, feature_fraction 0.8,
  at most 2000 trees, early stopping after 50 rounds without gain.

One JSON file per fold and horizon in results/gbm/<month>/<target>/; a file already written is skipped.
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from trains.baselines import HORIZONS, day_path, make_pairs, prepare
from trains.delays import TRIP, compute
from trains.ingest import STOPS
from trains.split import Fold, folds, purge
from trains.neighbors import COLUMNS as NEIGHBOUR_COLUMNS
from trains.neighbors import Graph, add
from trains.strata import save

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "gbm"
LOSSES = {"l2": {"objective": "l2"}, "q50": {"objective": "quantile", "alpha": 0.5},
          "q10": {"objective": "quantile", "alpha": 0.1}, "q90": {"objective": "quantile", "alpha": 0.9}}
PARAMS = {"num_leaves": 63, "learning_rate": 0.05, "min_data_in_leaf": 200, "feature_fraction": 0.8,
          "seed": 0, "verbosity": -1}
MAX_TREES, PATIENCE = 2000, 50
NUMERIC = ["arr_delay_k", "dep_delay_k", "dwell_excess", "change_1", "change_3", "max_so_far", "origin_delay",
           "origin_seq", "stops_to_terminus", "stops_ahead", "planned_minutes", "target_hour", "weekday"]
CATEGORICAL = ["line", "operator", "product", "stop_k", "target_stop", "direction"]
FEATURES = NUMERIC + CATEGORICAL
FEATURES_NEIGHBOURS = NUMERIC + NEIGHBOUR_COLUMNS + CATEGORICAL  # "G1 + neighbours", amendment of 10 November 2026
TARGETS = ("offset", "level")


def to_target(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Training rows with y replaced by what the model learns."""
    return frame.assign(y=frame["y"] - frame["dep_delay_k"]) if target == "offset" else frame


def from_target(prediction: np.ndarray, frame: pd.DataFrame, target: str) -> np.ndarray:
    """Forecast of y from the model output; uses only the departure delay at k."""
    return prediction + frame["dep_delay_k"].to_numpy() if target == "offset" else prediction


def stop_features(stops: pd.DataFrame) -> pd.DataFrame:
    """Per stop, what is known at its actual departure: only this stop and the stops before it."""
    group = [stops[c] for c in TRIP]
    known = stops["arr_delay_s"].fillna(stops["dep_delay_s"])  # delay observed at this stop
    by_trip = known.groupby(group, sort=False)
    return pd.DataFrame({
        **{c: stops[c] for c in TRIP},
        "origin_seq": stops["stop_seq"],
        "arr_delay_k": stops["arr_delay_s"],
        "dep_delay_k": stops["dep_delay_s"],
        "dwell_excess": stops["dep_delay_s"] - stops["arr_delay_s"],
        "change_1": known - by_trip.shift(1),
        "change_3": known - by_trip.shift(3),
        "max_so_far": by_trip.cummax(),
        "origin_delay": stops["dep_delay_s"].where(stops["stop_seq"] == 0).groupby(group, sort=False).transform("first"),
        "stops_to_terminus": stops.groupby(TRIP, sort=False)["stop_seq"].transform("max") - stops["stop_seq"],
        "planned_departure_k": stops["ABFAHRTSZEIT"],
        "operator": stops["BETREIBER_ABK"],
        "product": stops["VERKEHRSMITTEL_TEXT"],
        "stop_k": stops["BPUIC"],
        "weekday": stops["BETRIEBSTAG"].dt.day_of_week,
    })


def build(stops: pd.DataFrame, drop_suspect: bool = False) -> pd.DataFrame:
    """Pairs of every horizon with their features, from prepared stops."""
    pairs, _ = make_pairs(stops, drop_suspect)
    planned_arrival = stops[[*TRIP, "stop_seq", "ANKUNFTSZEIT"]]
    pairs = pairs.merge(planned_arrival, on=[*TRIP, "stop_seq"], how="left")
    feats = stop_features(stops)
    out = pairs[[*TRIP, "origin_seq", "stop_seq", "h", "y", "line", "direction", "BPUIC", "hour", "ANKUNFTSZEIT"]].merge(
        feats, on=[*TRIP, "origin_seq"], how="left")
    out = out.rename(columns={"BPUIC": "target_stop", "hour": "target_hour"})
    out["stops_ahead"] = out["stop_seq"] - out["origin_seq"]
    out["planned_minutes"] = (out["ANKUNFTSZEIT"] - out["planned_departure_k"]).dt.total_seconds() / 60
    return out.drop(columns=["ANKUNFTSZEIT", "planned_departure_k"])


def encode(frames: list[pd.DataFrame], reference: pd.DataFrame) -> list[pd.DataFrame]:
    """Categories fixed by the training rows; a value never seen there becomes missing."""
    out = []
    for frame in frames:
        frame = frame.copy()
        for c in CATEGORICAL:
            categories = pd.Index(reference[c].dropna().unique()).sort_values()
            frame[c] = pd.Categorical(frame[c].where(frame[c].isin(categories)), categories=categories)
        out.append(frame)
    return out


def train_one(train: pd.DataFrame, valid: pd.DataFrame, refit: pd.DataFrame, loss: str,
              features: list[str] = FEATURES, trees: int | None = None, extra: dict | None = None) -> tuple[lgb.Booster, dict]:
    """Early stopping on (train, valid), then a refit; with `trees` given, only the refit with that many trees."""
    params = {**PARAMS, **LOSSES[loss], **(extra or {})}
    start = time.perf_counter()
    if trees is not None:
        d_refit = lgb.Dataset(refit[features], refit["y"], categorical_feature=CATEGORICAL)
        model = lgb.train(params, d_refit, trees)
        return model, {"trees": int(trees), "early_stopping_seconds": 0.0, "refit_seconds": round(time.perf_counter() - start, 1),
                       "validation_score": None, "params": {k: v for k, v in params.items() if k != "verbosity"}}
    d_train = lgb.Dataset(train[features], train["y"], categorical_feature=CATEGORICAL, free_raw_data=False)
    d_valid = lgb.Dataset(valid[features], valid["y"], reference=d_train)
    first = lgb.train(params, d_train, MAX_TREES, valid_sets=[d_valid],
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    trees = first.best_iteration or MAX_TREES
    stopped = time.perf_counter()
    d_refit = lgb.Dataset(refit[features], refit["y"], categorical_feature=CATEGORICAL)
    model = lgb.train(params, d_refit, trees)
    info = {"trees": int(trees), "early_stopping_seconds": round(stopped - start, 1),
            "refit_seconds": round(time.perf_counter() - stopped, 1),
            "validation_score": float(first.best_score["valid_0"][next(iter(first.best_score["valid_0"]))])}
    return model, info


def score(y: np.ndarray, predictions: dict) -> dict:
    out = {"n": int(len(y))}
    for name, loss in [("G1-mean", "l2"), ("G1-median", "q50")]:
        if loss in predictions:
            e = predictions[loss] - y
            out[name] = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                         "bias": float(e.mean()), "within_60s": float((np.abs(e) < 60).mean())}
    if {"q10", "q50", "q90"} <= predictions.keys():
        q = np.sort(np.column_stack([predictions["q10"], predictions["q50"], predictions["q90"]]), axis=1)
        crossed = (predictions["q10"] > predictions["q50"]) | (predictions["q50"] > predictions["q90"])
        pinball = lambda pred, tau: float(np.mean(np.maximum(tau * (y - pred), (tau - 1) * (y - pred))))  # noqa: E731
        out["interval_80"] = {"coverage": float(((y >= q[:, 0]) & (y <= q[:, 2])).mean()),
                              "mean_width": float((q[:, 2] - q[:, 0]).mean()),
                              "pinball_q10": pinball(q[:, 0], 0.1), "pinball_q90": pinball(q[:, 2], 0.9),
                              "quantiles_crossed_share": float(crossed.mean())}
    return out


def load_sets(fold: Fold, cache: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    def load(days):
        frames = []
        for day in days:
            if day not in cache:
                cache[day] = prepare(compute(pd.read_parquet(day_path(day)))[0])[0]
            frames.append(cache[day])
        return pd.concat(frames, ignore_index=True)

    train, valid, test = load(fold.train_days), load(fold.validation_days), load(fold.test_days)
    train, valid, first = purge(train, valid)
    valid, test, second = purge(valid, test)
    counts = {"train_trips_purged": first["earlier_trips_dropped"],
              "validation_trips_purged": first["later_trips_dropped"] + second["earlier_trips_dropped"],
              "test_trips_purged": second["later_trips_dropped"]}
    return train, valid, test, counts


def save_predictions(test: pd.DataFrame, predictions: dict, target: str, path: Path, neighbours: bool = False) -> None:
    """Per-pair G1 forecasts for the strata; the interval bounds are the sorted quantiles, as in `score`."""
    name = ("G1" if target == "offset" else "G1-level") + ("+nb" if neighbours else "")
    columns = {f"{name}-mean": predictions["l2"], f"{name}-median": predictions["q50"]}
    if {"q10", "q90"} <= predictions.keys():
        q = np.sort(np.column_stack([predictions["q10"], predictions["q50"], predictions["q90"]]), axis=1)
        columns |= {f"{name}-q10": q[:, 0], f"{name}-q90": q[:, 2]}
    frame = test.rename(columns={"dep_delay_k": "dep_delay_s"}).assign(**columns)
    save(frame, list(columns), path)


def run_fold(fold: Fold, cache: dict, horizons, losses, folder: Path, drop_suspect: bool = False,
             target: str = "offset", save_dir: Path | None = None, neighbours: bool = False,
             trees: dict | None = None, extra: dict | None = None) -> None:
    """`trees` {(h, loss): n} skips early stopping; `extra` {loss: params} overrides settings per loss."""
    features = FEATURES_NEIGHBOURS if neighbours else FEATURES
    folder.mkdir(parents=True, exist_ok=True)
    sets = None
    for h in horizons:
        path = folder / f"{fold.test_week.date().isoformat()}_h{h}{'_no-suspect' if drop_suspect else ''}.json"
        if path.exists():
            print("done already:", path.name)
            continue
        start = time.perf_counter()
        if sets is None:
            train, valid, test, counts = load_sets(fold, cache)
            sets = [build(x, drop_suspect) for x in (train, valid, test)]
            if neighbours:
                graph = Graph(pd.concat([train, valid, test], ignore_index=True))  # planned timetable only
                sets = [add(pairs, stops, graph) for pairs, stops in zip(sets, (train, valid, test))]
        train, valid, test = (x[x["h"] == h] for x in sets)
        train, valid = to_target(train, target), to_target(valid, target)   # test keeps the true y
        stop_train, stop_valid = encode([train, valid], reference=train)       # for early stopping
        refit = pd.concat([train, valid], ignore_index=True)
        refit_enc, test_enc = encode([refit, test], reference=refit)           # for the final model
        predictions, models = {}, {}
        for loss in losses:
            model, info = train_one(stop_train, stop_valid, refit_enc, loss, features,
                                    None if trees is None else trees[(h, loss)], (extra or {}).get(loss))
            predictions[loss] = from_target(model.predict(test_enc[features]), test, target)
            info["importance_gain"] = dict(zip(features, map(float, model.feature_importance("gain"))))
            models[loss] = info
            print(f"  h={h} {loss}: trees {info['trees']}, {info['early_stopping_seconds']} + {info['refit_seconds']} s", flush=True)
        if save_dir is not None and not drop_suspect and {"l2", "q50"} <= predictions.keys():
            save_predictions(test, predictions, target, save_dir / f"{fold.test_week.date().isoformat()}_h{h}.parquet", neighbours)
        result = {"test_week": fold.test_week.date().isoformat(), "h": h, "target": target, "neighbours": neighbours,
                  "train_weeks": [w.date().isoformat() for w in fold.train_weeks],
                  "validation_weeks": [w.date().isoformat() for w in fold.validation_weeks],
                  "drop_suspect": drop_suspect, "counts": {**counts, "train_rows": len(train), "validation_rows": len(valid),
                                                           "refit_rows": len(refit), "test_rows": len(test)},
                  "models": models, "scores": score(test["y"].to_numpy(), predictions),
                  "seconds": round(time.perf_counter() - start, 1)}
        partial = path.with_suffix(".json.part")
        partial.write_text(json.dumps(result, indent=1), encoding="utf-8")
        partial.replace(path)
        print(path.name, f"{result['seconds']} s", {k: v for k, v in result["scores"].items() if k != "n"}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    parser.add_argument("--horizons", nargs="*", default=list(HORIZONS))
    parser.add_argument("--losses", nargs="*", default=list(LOSSES))
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--no-suspect", action="store_true", help="the variant without suspect early times")
    parser.add_argument("--target", choices=TARGETS, default="offset")
    parser.add_argument("--neighbours", action="store_true", help='"G1 + neighbours": add the 12 neighbour columns')
    parser.add_argument("--out", default=None, help="results folder (default results/gbm/<month>/<target>)")
    args = parser.parse_args()
    start = time.perf_counter()
    days = [pd.Timestamp(p.stem) for p in sorted((STOPS / args.month).glob("????-??-??.parquet"))]
    variant = args.target + ("-neighbours" if args.neighbours else "")
    folder = Path(args.out) if args.out else RESULTS / args.month / variant
    folder.mkdir(parents=True, exist_ok=True)
    cache = {}
    for fold in folds(days, validation_weeks=1)[: args.max_folds]:
        run_fold(fold, cache, args.horizons, args.losses, folder, args.no_suspect, args.target,
                 ROOT / "results" / "predictions" / args.month / f"gbm-{variant}", args.neighbours)
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
