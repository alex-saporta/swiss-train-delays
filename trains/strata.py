"""Scores by stratum of the delay known at k (study notes, amendment of 9 November 2026).

    uv run python -m trains.strata 2026-06

The stratum is the M1 state of the departure delay at k, the last delay known at the forecast
instant; it never depends on the truth. The baselines, M1 and G1 runs save their per-pair
predictions in results/predictions/<month>/<family>/; this script joins them for each test week
(the pairs must be the same) and writes one JSON per week to results/strata/<month>/.
For each horizon and stratum: number of pairs, trips and days; MAE, RMSE and bias of each point
forecast; coverage and mean width of each 10-90 % interval.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trains.delays import TRIP

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "results" / "predictions"
RESULTS = ROOT / "results" / "strata"
KEYS = [*TRIP, "origin_seq", "h"]
EDGES = (-60, 0, 60, 180, 300, 600, 1200)  # the M1 states, in seconds; checked against trains.markov in the tests
STRATA = ("< -1 min", "-1 to 0 min", "0 to 1 min", "1 to 3 min", "3 to 5 min", "5 to 10 min", "10 to 20 min", "> 20 min")


def stratum(departure_delay) -> np.ndarray:
    """Index in STRATA of each departure delay at k, bins closed on the right as in M1."""
    return np.searchsorted(EDGES, np.asarray(departure_delay, dtype=float), side="left")


def save(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    """Per-pair predictions: keys, truth, departure delay at k and the given forecast columns."""
    out = frame[[*KEYS, "y", "dep_delay_s", *columns]].copy()
    for c in ["y", "dep_delay_s", *columns]:
        out[c] = out[c].astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    out.to_parquet(partial, index=False)
    partial.replace(path)


def join(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """One row per pair with every model; fails if the families do not hold the same pairs."""
    out = frames[0]
    for frame in frames[1:]:
        assert len(frame) == len(out), "families hold a different number of pairs"
        out = out.merge(frame.drop(columns=["y", "dep_delay_s"]), on=KEYS, how="inner", validate="one_to_one")
        assert len(out) == len(frame), "families hold different pairs"
    return out


def intervals(columns) -> dict:
    return {c[: -len("-q10")]: (c, c[: -len("-q10")] + "-q90") for c in columns if c.endswith("-q10")}


def score_strata(frame: pd.DataFrame) -> dict:
    bands = intervals(frame.columns)
    points = [c for c in frame.columns if c not in {*KEYS, "y", "dep_delay_s"} and not c.endswith(("-q10", "-q90"))]
    frame = frame.assign(_s=stratum(frame["dep_delay_s"]))
    out = {}
    for (h, s), g in frame.groupby(["h", "_s"], sort=True):
        entry = {"pairs": len(g), "trips": len(g[TRIP].drop_duplicates()), "days": int(g["BETRIEBSTAG"].nunique())}
        for m in points:
            e = (g[m] - g["y"]).astype(float)
            entry[m] = {"mae": float(e.abs().mean()), "rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean())}
        for name, (lo, hi) in bands.items():
            inside = (g["y"] >= g[lo]) & (g["y"] <= g[hi])
            entry[f"{name}-interval_80"] = {"coverage": float(inside.mean()), "mean_width": float((g[hi] - g[lo]).mean())}
        out.setdefault(h, {})[STRATA[s]] = entry
    return out


def load_week(folder: Path, week: str) -> pd.DataFrame:
    frames = []
    for family in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = sorted(family.glob(f"{week}*.parquet"))
        if files:
            frames.append(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    return join(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    args = parser.parse_args()
    start = time.perf_counter()
    folder, out = PREDICTIONS / args.month, RESULTS / args.month
    out.mkdir(parents=True, exist_ok=True)
    weeks = sorted({p.name[:10] for p in folder.glob("*/*.parquet")})
    for week in weeks:
        frame = load_week(folder, week)
        result = {"test_week": week, "families": sorted(p.name for p in folder.iterdir() if any(p.glob(f"{week}*.parquet"))),
                  "pairs": len(frame), "strata": score_strata(frame)}
        target = out / f"{week}.json"
        partial = target.with_name(target.name + ".part")
        partial.write_text(json.dumps(result, indent=1), encoding="utf-8")
        partial.replace(target)
        print(target.name, result["families"], result["pairs"], "pairs", flush=True)
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
