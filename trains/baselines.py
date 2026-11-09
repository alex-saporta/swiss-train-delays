"""Reference forecasts P0 (persistence) and P1 (historical mean and median), on weekly folds.

    uv run python -m trains.baselines 2026-06            # every fold, with and without suspect early times
    uv run python -m trains.baselines 2026-06 --days 14  # first 14 days only, to measure the time

Rules (study notes, 9 November 2026):
- A forecast is made at the actual departure from stop k, which must have a REAL departure time.
  The target is the REAL arrival delay at stop k+h, counted on planned stops (h = 1, 3, 5, or the
  terminus, the last Swiss stop of the trip). A pair whose target has no REAL time is counted, then
  left out of the scores.
- Trips with an order conflict and trips with a single stop are left out, and counted.
- P0: the departure delay at k, for every horizon. P0-arr: the arrival delay at k (known before the
  departure), or the departure delay where k has no REAL arrival, as at the origin. P0 carries the
  extra delay of the stop itself: 70 % of stops are planned with 0 min dwell, for a real dwell of
  about 34 s, which the train makes up before the next arrival.
- P1: the mean (P1-mean) or the median (P1-median) of REAL arrival delays in the training weeks, per
  line (operator, line text) x direction (planned terminus) x target stop x planned hour of arrival.
  Below 20 observations, it falls back to line x direction x stop, then stop, then all stops.
- P2: the departure delay at k plus the training median of (arrival delay at k+h - departure delay
  at k), per line x direction x stop k x target stop, for each horizon. Below 20 observations, it
  falls back to stop k x target stop, then to the offset of the horizon over all pairs. It learns
  the offset that comes from planned times rounded to the minute and from running-time margins.

Each fold writes one JSON file in results/baselines/<month>/, and a fold already written is skipped,
so an interrupted run starts again where it stopped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trains.delays import TRIP, compute
from trains.ingest import STOPS
from trains.split import Fold, folds, purge
from trains.strata import save

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "baselines"
HORIZONS = ("1", "3", "5", "terminus")
MIN_CELL = 20
LEVELS = {
    "line_direction_stop_hour": ["line", "direction", "BPUIC", "hour"],
    "line_direction_stop": ["line", "direction", "BPUIC"],
    "stop": ["BPUIC"],
}
P2_LEVELS = {"line_direction_segment": ["line", "direction", "stop_k", "BPUIC"], "segment": ["stop_k", "BPUIC"]}
MODELS = ("P0", "P0-arr", "P2", "P1-mean", "P1-median")


def prepare(stops: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Output of trains.delays.compute, without the trips that cannot be forecast, with the keys of P1."""
    size = stops.groupby(TRIP, sort=False)["stop_seq"].transform("size")
    trip_starts = stops["stop_seq"] == 0
    counts = {
        "trips_order_conflict": int((trip_starts & stops["order_conflict"]).sum()),
        "trips_single_stop": int((trip_starts & (size < 2)).sum()),
    }
    kept = stops[~stops["order_conflict"] & (size >= 2)].copy()
    kept["line"] = kept["BETREIBER_ABK"].fillna("") + "|" + kept["LINIEN_TEXT"].fillna("")
    last = kept.groupby(TRIP, sort=False)["stop_seq"].transform("max")
    kept["is_terminus"] = kept["stop_seq"] == last
    terminus = kept.loc[kept["is_terminus"], [*TRIP, "BPUIC"]].rename(columns={"BPUIC": "direction"})
    kept = kept.merge(terminus, on=TRIP, how="left")
    kept["hour"] = kept["ANKUNFTSZEIT"].dt.hour
    return kept, counts


def make_pairs(stops: pd.DataFrame, drop_suspect: bool = False) -> tuple[pd.DataFrame, dict]:
    """(origin k, target k+h) pairs from prepared stops, with the information known at k only:
    the departure delay at k. The target columns are the planned keys of P1 and the truth `y`."""
    origin_ok = stops["dep_delay_s"].notna()
    arrival_k = stops["arr_delay_s"]
    if drop_suspect:
        origin_ok &= ~stops["dep_suspect_early"]
        arrival_k = arrival_k.where(~stops["arr_suspect_early"])
    origins = stops.assign(arr_delay_k=arrival_k).loc[origin_ok, [*TRIP, "stop_seq", "BPUIC", "dep_delay_s", "arr_delay_k"]]
    origins = origins.rename(columns={"stop_seq": "origin_seq", "BPUIC": "stop_k"})
    last = stops.groupby(TRIP, sort=False)["stop_seq"].max().rename("last_seq").reset_index()
    origins = origins.merge(last, on=TRIP)
    targets = stops[[*TRIP, "stop_seq", "BPUIC", "line", "direction", "hour", "arr_delay_s", "arr_suspect_early"]]
    parts, counts = [], {}
    for h in HORIZONS:
        o = origins.copy()
        o["stop_seq"] = o["last_seq"] if h == "terminus" else o["origin_seq"] + int(h)
        o = o[o["stop_seq"] > o["origin_seq"]]
        pairs = o.merge(targets, on=[*TRIP, "stop_seq"], how="inner")
        truth = pairs["arr_delay_s"].notna()
        suspect = truth & pairs["arr_suspect_early"] if drop_suspect else pd.Series(False, index=pairs.index)
        counts[f"h{h}_pairs"] = len(pairs)
        counts[f"h{h}_target_without_real"] = int((~truth).sum())
        counts[f"h{h}_target_suspect_dropped"] = int(suspect.sum())
        parts.append(pairs[truth & ~suspect].assign(h=h))
    pairs = pd.concat(parts, ignore_index=True).rename(columns={"arr_delay_s": "y"})
    return pairs.drop(columns=["arr_suspect_early", "last_seq"]), counts


def fit_p1(train: pd.DataFrame, drop_suspect: bool = False) -> dict:
    """Mean, median and count per cell, from REAL arrivals of the training stops only."""
    obs = train[train["arr_delay_s"].notna()]
    if drop_suspect:
        obs = obs[~obs["arr_suspect_early"]]
    tables = {name: obs.groupby(keys)["arr_delay_s"].agg(["mean", "median", "size"]).reset_index()
              for name, keys in LEVELS.items()}
    tables["all"] = {"mean": float(obs["arr_delay_s"].mean()), "median": float(obs["arr_delay_s"].median()),
                     "size": len(obs)}
    return tables


def fit_p2(train: pd.DataFrame, drop_suspect: bool = False) -> dict:
    """Median offset (target arrival delay - departure delay at k) per horizon and cell, from the
    training pairs only."""
    pairs, _ = make_pairs(train, drop_suspect)
    pairs = pairs.assign(offset=pairs["y"] - pairs["dep_delay_s"])
    tables = {name: pairs.groupby(["h", *keys])["offset"].agg(["median", "size"]).reset_index()
              for name, keys in P2_LEVELS.items()}
    tables["all"] = pairs.groupby("h")["offset"].agg(["median", "size"]).reset_index()
    return tables


def predict(pairs: pd.DataFrame, tables: dict, p2_tables: dict | None = None) -> pd.DataFrame:
    """P0, P0-arr, P2 and P1 for each pair; `p1_level` and `p2_level` name the cells used. Never reads `y`."""
    out = pairs.copy()
    out["P0"] = out["dep_delay_s"]
    out["p0_arr_from_departure"] = out["arr_delay_k"].isna()
    out["P0-arr"] = out["arr_delay_k"].fillna(out["dep_delay_s"])
    out["P1-mean"] = np.nan
    out["P1-median"] = np.nan
    out["p1_level"] = "all"
    for name, keys in LEVELS.items():
        cell = out[keys].merge(tables[name], on=keys, how="left")
        use = (cell["size"] >= MIN_CELL).to_numpy() & out["P1-mean"].isna().to_numpy()
        out.loc[use, "P1-mean"] = cell["mean"].to_numpy()[use]
        out.loc[use, "P1-median"] = cell["median"].to_numpy()[use]
        out.loc[use, "p1_level"] = name
    rest = out["P1-mean"].isna()
    out.loc[rest, "P1-mean"] = tables["all"]["mean"]
    out.loc[rest, "P1-median"] = tables["all"]["median"]
    if p2_tables is not None:
        offset = pd.Series(np.nan, index=out.index)
        out["p2_level"] = "all"
        for name, keys in P2_LEVELS.items():
            cell = out[["h", *keys]].merge(p2_tables[name], on=["h", *keys], how="left")
            use = (cell["size"] >= MIN_CELL).to_numpy() & offset.isna().to_numpy()
            offset[use] = cell["median"].to_numpy()[use]
            out.loc[use, "p2_level"] = name
        overall = out[["h"]].merge(p2_tables["all"], on="h", how="left")["median"].to_numpy()
        offset = offset.fillna(pd.Series(overall, index=out.index))
        out["P2"] = out["dep_delay_s"] + offset
    return out


def score(predicted: pd.DataFrame) -> dict:
    """Per horizon and model: n, MAE, RMSE, bias, share within 60 s; and P1 fallback shares."""
    scores = {}
    for h, group in predicted.groupby("h", sort=False):
        scores[h] = {"n": len(group)}
        for model in (m for m in MODELS if m in group):
            error = group[model] - group["y"]
            scores[h][model] = {"mae": float(error.abs().mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                                "bias": float(error.mean()), "within_60s": float((error.abs() < 60).mean())}
        scores[h]["p1_level_share"] = group["p1_level"].value_counts(normalize=True).round(6).to_dict()
        scores[h]["p0_arr_from_departure_share"] = float(group["p0_arr_from_departure"].mean())
        if "p2_level" in group:
            scores[h]["p2_level_share"] = group["p2_level"].value_counts(normalize=True).round(6).to_dict()
    return scores


def day_path(day: pd.Timestamp) -> Path:
    return STOPS / day.strftime("%Y-%m") / f"{day.date().isoformat()}.parquet"


def run_fold(fold: Fold, cache: dict, drop_suspect: bool, save_to: Path | None = None) -> dict:
    start = time.perf_counter()
    counts = {}

    def load(days):
        frames = []
        for day in days:
            if day not in cache:
                computed, _ = compute(pd.read_parquet(day_path(day)))
                cache[day] = prepare(computed)
            frames.append(cache[day][0])
            for key, value in cache[day][1].items():
                counts[key] = counts.get(key, 0) + value
        return pd.concat(frames, ignore_index=True)

    train, test = load(fold.train_days), load(fold.test_days)
    train, test, purged = purge(train, test)
    tables = fit_p1(train, drop_suspect)
    p2_tables = fit_p2(train, drop_suspect)
    pairs, pair_counts = make_pairs(test, drop_suspect)
    predicted = predict(pairs, tables, p2_tables)
    if save_to is not None:
        save(predicted, list(MODELS), save_to)
    scores = score(predicted)
    return {
        "test_week": fold.test_week.date().isoformat(),
        "train_weeks": [w.date().isoformat() for w in fold.train_weeks],
        "drop_suspect": drop_suspect,
        "counts": {**counts, **pair_counts, "train_trips_purged": purged["earlier_trips_dropped"],
                   "test_trips_purged": purged["later_trips_dropped"], "train_real_arrivals": tables["all"]["size"]},
        "scores": scores,
        "seconds": round(time.perf_counter() - start, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    parser.add_argument("--days", type=int, default=None, help="only the first days of the month")
    args = parser.parse_args()
    start = time.perf_counter()
    days = [pd.Timestamp(p.stem) for p in sorted((STOPS / args.month).glob("????-??-??.parquet"))][: args.days]
    folder = RESULTS / args.month
    folder.mkdir(parents=True, exist_ok=True)
    cache = {}
    for fold in folds(days):
        for drop_suspect in (False, True):
            target = folder / f"{fold.test_week.date().isoformat()}{'_no-suspect' if drop_suspect else ''}.json"
            if target.exists():
                print("done already:", target.name)
                continue
            week = fold.test_week.date().isoformat()
            save_to = None if drop_suspect else ROOT / "results" / "predictions" / args.month / "baselines" / f"{week}.parquet"
            result = run_fold(fold, cache, drop_suspect, save_to)
            partial = target.with_suffix(".json.part")
            partial.write_text(json.dumps(result, indent=1), encoding="utf-8")
            partial.replace(target)
            print(target.name, f"{result['seconds']} s",
                  {h: {m: round(s[m]["mae"], 1) for m in MODELS} for h, s in result["scores"].items()}, flush=True)
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
