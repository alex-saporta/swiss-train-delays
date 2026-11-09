"""M1: Markov chain on delay states, from one planned stop to the next, on weekly folds.

    uv run python -m trains.markov 2026-06            # every fold, with and without suspect early times
    uv run python -m trains.markov 2026-06 --days 14  # first 14 days only, to measure the time

Rules (study notes, 9 November 2026):
- State: the arrival delay at a stop (the departure delay at the origin), in 8 bins:
  <= -1 min, -1 to 0, 0 to 1, 1 to 3, 3 to 5, 5 to 10, 10 to 20, > 20 min.
- Transition: from a stop to the next planned stop, REAL at both ends, training weeks only.
  One matrix per line x direction x segment. A row (a starting state) with fewer than 50
  transitions falls back to the segment over all lines, then line x direction, then all.
- Forecast at k+h: start from the state at k (the delay used by P0-arr), chain the matrices of
  the planned segments. The delay within a bin follows its training distribution (all stops).
  Point forecasts: M1-mean (expectation) and M1-median; also the 10 % and 90 % quantiles.

Pairs, purge and folds are those of trains.baselines and trains.split. One JSON file per fold in
results/markov/<month>/; a fold already written is skipped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trains.baselines import day_path, make_pairs, prepare
from trains.delays import TRIP, compute
from trains.ingest import STOPS
from trains.split import Fold, folds, purge
from trains.strata import save

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "markov"
EDGES = np.array([-60, 0, 60, 180, 300, 600, 1200])  # right-closed bins: (-inf, -60], (-60, 0], ...
N_STATES = len(EDGES) + 1
MIN_ROW = 50
LEVELS = {
    "line_direction_segment": ["line", "direction", "from_stop", "to_stop"],
    "segment": ["from_stop", "to_stop"],
    "line_direction": ["line", "direction"],
}
QUANTILE_GRID = np.linspace(0, 1, 201)
MODELS = ("M1-mean", "M1-median")


def state(delay) -> np.ndarray:
    """Bin index of each delay, in seconds; -1 where the delay is missing."""
    delay = np.asarray(delay, dtype=float)
    out = np.searchsorted(EDGES, delay, side="left")
    return np.where(np.isnan(delay), -1, out)


def current_delay(stops: pd.DataFrame, drop_suspect: bool = False) -> pd.Series:
    """Delay that defines the state at each stop: arrival, or departure at the origin."""
    arrival = stops["arr_delay_s"]
    departure = stops["dep_delay_s"]
    if drop_suspect:
        arrival = arrival.where(~stops["arr_suspect_early"])
        departure = departure.where(~stops["dep_suspect_early"])
    return arrival.where(stops["stop_seq"] > 0, departure)


def segments(stops: pd.DataFrame) -> pd.DataFrame:
    """For each stop row, the segment to the next planned stop of the same trip (NaN at the end)."""
    nxt = stops.groupby(TRIP, sort=False)["BPUIC"].shift(-1)
    return pd.DataFrame({"line": stops["line"], "direction": stops["direction"], "from_stop": stops["BPUIC"],
                         "to_stop": nxt}, index=stops.index)


def transitions(stops: pd.DataFrame, drop_suspect: bool = False) -> pd.DataFrame:
    seg = segments(stops)
    arrival_next = stops["arr_delay_s"]
    if drop_suspect:
        arrival_next = arrival_next.where(~stops["arr_suspect_early"])
    seg["x"] = current_delay(stops, drop_suspect)
    seg["y"] = arrival_next.groupby([stops[c] for c in TRIP], sort=False).shift(-1)
    seg = seg.dropna(subset=["to_stop", "x", "y"])
    seg["sx"], seg["sy"] = state(seg["x"]), state(seg["y"])
    return seg


def fit(train: pd.DataFrame, drop_suspect: bool = False) -> dict:
    """Transition counts at every level, and the delay distribution within each state."""
    t = transitions(train, drop_suspect)
    model = {"n_transitions": len(t)}
    for name, keys in [*LEVELS.items(), ("all", [])]:
        counts = t.groupby([*keys, "sx", "sy"]).size().unstack("sy", fill_value=0)
        counts = counts.reindex(columns=range(N_STATES), fill_value=0)
        model[name] = counts.reset_index()
    quantiles = np.full((N_STATES, len(QUANTILE_GRID)), np.nan)
    means = np.full(N_STATES, np.nan)
    for s, values in t.groupby("sy")["y"]:
        quantiles[s] = np.quantile(values.to_numpy(), QUANTILE_GRID)
        means[s] = values.mean()
    model["quantiles"], model["means"] = quantiles, means
    return model


def matrices(keys: pd.DataFrame, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrix of each row of `keys` (line, direction, from_stop, to_stop), assembled row by
    row from the finest level with at least MIN_ROW transitions. Returns (n, 8, 8) and the level index
    (0 finest .. 3 all) of each (key, starting state)."""
    n = len(keys)
    out = np.zeros((n, N_STATES, N_STATES))
    level = np.full((n, N_STATES), -1)
    grid = keys.reset_index(drop=True).assign(_key=np.arange(n))
    grid = grid.merge(pd.DataFrame({"sx": range(N_STATES)}), how="cross")
    cols = list(range(N_STATES))
    for i, name in enumerate([*LEVELS, "all"]):
        on = [*(LEVELS.get(name, [])), "sx"]
        table = model[name]
        joined = grid[["_key", *on]].merge(table, on=on, how="left")
        counts = joined[cols].fillna(0).to_numpy()
        total = counts.sum(axis=1)
        k, s = joined["_key"].to_numpy(), joined["sx"].to_numpy()
        use = (total >= (MIN_ROW if name != "all" else 1)) & (level[k, s] < 0)
        out[k[use], s[use]] = counts[use] / total[use, None]
        level[k[use], s[use]] = i
    empty = level < 0  # a state never seen anywhere in training: stay in the same state
    out[empty] = 0.0
    kk, ss = np.nonzero(empty)
    out[kk, ss, ss] = 1.0
    return out, level


def forecast(test: pd.DataFrame, pairs: pd.DataFrame, model: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Distribution over states at each pair's target, by chaining segment matrices from k.

    The starting state is the delay used by P0-arr (arrival at k, else departure). Returns the pairs
    (same order) with `start_state` and `first_level`, and the (n, 8) state probabilities."""
    test = test.reset_index(drop=True)
    seg_keys = LEVELS["line_direction_segment"]
    seg = segments(test)
    has_next = seg["to_stop"].notna().to_numpy()
    keys = seg.loc[has_next, seg_keys].drop_duplicates().reset_index(drop=True)
    mats, levels = matrices(keys, model)
    ids = seg.loc[has_next, seg_keys].merge(keys.assign(_id=np.arange(len(keys))), on=seg_keys, how="left")["_id"]
    row_matrix = np.full(len(test), -1)
    row_matrix[has_next] = ids.to_numpy()
    rows = test[[*TRIP, "stop_seq"]].assign(_row=np.arange(len(test)))
    offset = rows["_row"] - rows["stop_seq"]
    assert offset.groupby([rows[c] for c in TRIP]).nunique().eq(1).all(), "each trip must be one block, in stop order"

    origins = pairs[[*TRIP, "origin_seq"]].drop_duplicates().reset_index(drop=True)
    origins = origins.merge(rows.rename(columns={"stop_seq": "origin_seq"}), on=[*TRIP, "origin_seq"], how="left")
    out = pairs.merge(origins[[*TRIP, "origin_seq"]].assign(_o=np.arange(len(origins))), on=[*TRIP, "origin_seq"], how="left")
    start = out.groupby("_o")[["arr_delay_k", "dep_delay_s"]].first()
    start_state = state(start["arr_delay_k"].fillna(start["dep_delay_s"]).reindex(range(len(origins))).to_numpy())
    origin_row = origins["_row"].to_numpy()
    first_matrix = row_matrix[origin_row]
    ok = (start_state >= 0) & (first_matrix >= 0)
    first_level = np.full(len(origins), -1)
    first_level[ok] = levels[first_matrix[ok], start_state[ok]]

    o = out["_o"].to_numpy()
    steps = (out["stop_seq"] - out["origin_seq"]).to_numpy()
    need = np.zeros(len(origins), dtype=int)
    np.maximum.at(need, o, steps)
    dist = np.zeros((len(origins), N_STATES))
    valid = np.nonzero(start_state >= 0)[0]
    dist[valid, start_state[valid]] = 1.0
    probs = np.zeros((len(out), N_STATES))
    position = origin_row.copy()
    for step in range(1, int(need.max(initial=0)) + 1):
        idx = np.nonzero((row_matrix[position] >= 0) & (need >= step))[0]
        dist[idx] = np.einsum("ni,nij->nj", dist[idx], mats[row_matrix[position[idx]]])
        position[idx] += 1
        here = steps == step
        probs[here] = dist[o[here]]
    out = out.assign(start_state=start_state[o], first_level=first_level[o]).drop(columns="_o")
    return out, probs


def point_forecasts(probs: np.ndarray, model: dict) -> dict:
    """Mean, and the 10 / 50 / 90 % quantiles of the mixture of within-state distributions."""
    q, means = model["quantiles"], model["means"]
    seen = ~np.isnan(means)
    p = np.where(seen[None, :], probs, 0.0)
    p = p / np.where(p.sum(axis=1, keepdims=True) > 0, p.sum(axis=1, keepdims=True), 1.0)
    out = {"M1-mean": p @ np.nan_to_num(means)}
    lo = np.full(len(p), np.nanmin(q[:, 0]))
    hi = np.full(len(p), np.nanmax(q[:, -1]))

    def cdf(v):
        total = np.zeros(len(p))
        for s in np.nonzero(seen)[0]:
            total += p[:, s] * np.interp(v, q[s], QUANTILE_GRID, left=0.0, right=1.0)
        return total

    for level, name in [(0.1, "M1-q10"), (0.5, "M1-median"), (0.9, "M1-q90")]:
        a, b = lo.copy(), hi.copy()
        for _ in range(40):
            mid = (a + b) / 2
            below = cdf(mid) < level
            a, b = np.where(below, mid, a), np.where(below, b, mid)
        out[name] = (a + b) / 2
    return out


def score(predicted: pd.DataFrame) -> dict:
    scores = {}
    for h, g in predicted.groupby("h", sort=False):
        scores[h] = {"n": len(g)}
        for model in MODELS:
            e = g[model] - g["y"]
            scores[h][model] = {"mae": float(e.abs().mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                                "bias": float(e.mean()), "within_60s": float((e.abs() < 60).mean())}
        inside = (g["y"] >= g["M1-q10"]) & (g["y"] <= g["M1-q90"])
        pinball = lambda q, tau: float(np.mean(np.maximum(tau * (g["y"] - q), (tau - 1) * (g["y"] - q))))  # noqa: E731
        scores[h]["interval_80"] = {"coverage": float(inside.mean()), "mean_width": float((g["M1-q90"] - g["M1-q10"]).mean()),
                                    "pinball_q10": pinball(g["M1-q10"], 0.1), "pinball_q90": pinball(g["M1-q90"], 0.9)}
        names = {i: n for i, n in enumerate([*LEVELS, "all"])} | {-1: "no_state"}
        scores[h]["first_step_level_share"] = g["first_level"].map(names).value_counts(normalize=True).round(6).to_dict()
    return scores


def run_fold(fold: Fold, cache: dict, drop_suspect: bool, save_to: Path | None = None) -> dict:
    start = time.perf_counter()

    def load(days):
        frames = []
        for day in days:
            if day not in cache:
                cache[day] = prepare(compute(pd.read_parquet(day_path(day)))[0])
            frames.append(cache[day][0])
        return pd.concat(frames, ignore_index=True)

    train, test, purged = purge(load(fold.train_days), load(fold.test_days))
    model = fit(train, drop_suspect)
    pairs, pair_counts = make_pairs(test, drop_suspect)
    out, probs = forecast(test, pairs, model)
    out = out.assign(**point_forecasts(probs, model))
    if save_to is not None:
        save(out, [*MODELS, "M1-q10", "M1-q90"], save_to)
    return {
        "test_week": fold.test_week.date().isoformat(),
        "train_weeks": [w.date().isoformat() for w in fold.train_weeks],
        "drop_suspect": drop_suspect,
        "counts": {**pair_counts, "train_transitions": model["n_transitions"],
                   "train_trips_purged": purged["earlier_trips_dropped"], "test_trips_purged": purged["later_trips_dropped"]},
        "scores": score(out),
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
            save_to = None if drop_suspect else ROOT / "results" / "predictions" / args.month / "markov" / f"{week}.parquet"
            result = run_fold(fold, cache, drop_suspect, save_to)
            partial = target.with_suffix(".json.part")
            partial.write_text(json.dumps(result, indent=1), encoding="utf-8")
            partial.replace(target)
            print(target.name, f"{result['seconds']} s",
                  {h: {m: round(s[m]["mae"], 1) for m in MODELS} | {"cov80": round(s["interval_80"]["coverage"], 3)}
                   for h, s in result["scores"].items()}, flush=True)
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
