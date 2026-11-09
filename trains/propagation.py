"""Where delays come from and how they spread (question 2), on every finished day of a month.

    uv run python -m trains.propagation 2026-06

Descriptive only: no forecast, so every REAL time of the month is used. Writes one JSON per month
to results/propagation/<month>.json and a per-station table to results/propagation/<month>-stations.parquet.

- Decomposition (H3): for each trip, the arrival delay at the terminus against the departure delay
  at the origin and at the next stops (j = 1, 2, 3, ...), and at 25 %, 50 % and 75 % of its stops.
  Only trips with a REAL terminus arrival and a REAL departure at the stop compared.
  On trips where every event is REAL: terminus delay = origin departure delay + delay added while
  running + delay added while standing, exactly.
- Stations (H4): delay added at a station = the departure delay minus the arrival delay at that
  stop (standing), plus the arrival delay at that stop minus the departure delay at the previous
  stop (running into it), plus the departure delay at the origin (born there). Positive parts are "added", negative parts "absorbed". Two variants:
  every increment, and increments of at least 60 s (planned times are to the minute).
  Variant "segment": departure to next departure (arrival at the terminus), attributed to the
  stop reached; it avoids counting the dwell as added and the running margin as absorbed.
- Transitions (M1): counts from the state at a stop to the state at the next planned stop, all lines.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trains.baselines import prepare
from trains.delays import TRIP, compute
from trains.ingest import STOPS
from trains.markov import N_STATES, transitions

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "propagation"
NEXT_STOPS = (0, 1, 2, 3, 5)
FRACTIONS = (0.25, 0.5, 0.75)
BANDS = (-np.inf, 0, 180, 600, np.inf)  # terminus delay bands, seconds
BAND_NAMES = ("<= 0", "0 to 3 min", "3 to 10 min", "> 10 min")
LARGE = 60
KINDS = ("origin", "running", "standing")
SEGMENT = ("origin", "segment")
VARIANTS = {"stop": KINDS, "segment": SEGMENT}


def trip_table(stops: pd.DataFrame) -> pd.DataFrame:
    """One row per trip: terminus delay, departure delay at given stops, and the exact decomposition."""
    by = [stops[c] for c in TRIP]
    last = stops.groupby(by, sort=False)["stop_seq"].transform("max")
    term = stops.loc[stops["stop_seq"] == last, [*TRIP, "arr_delay_s", "stop_seq"]].rename(
        columns={"arr_delay_s": "terminus", "stop_seq": "last"})
    wide = stops.pivot_table(index=TRIP, columns="stop_seq", values="dep_delay_s", aggfunc="first")
    out = term.set_index(TRIP)
    for j in NEXT_STOPS:
        # a departure only exists before the terminus
        col = wide[j] if j in wide.columns else np.nan
        out[f"dep_{j}"] = pd.Series(col, index=wide.index).reindex(out.index).where(out["last"] > j)
    pos = stops.assign(_last=last)
    for f in FRACTIONS:
        target = np.ceil(f * pos["_last"])
        at = pos[(pos["stop_seq"] == target) & (pos["stop_seq"] < pos["_last"])].set_index(TRIP)["dep_delay_s"]
        out[f"frac_{f}"] = at.reindex(out.index)
    # exact decomposition, on trips whose every event is REAL
    arr_prev = stops["arr_delay_s"]
    dep_prev = stops.groupby(by, sort=False)["dep_delay_s"].shift(1)
    running = (arr_prev - dep_prev).where(stops["stop_seq"] > 0)
    standing = (stops["dep_delay_s"] - stops["arr_delay_s"]).where((stops["stop_seq"] > 0) & (stops["stop_seq"] < last))
    needed = ((stops["stop_seq"] == 0) & stops["dep_delay_s"].isna()) | ((stops["stop_seq"] > 0) & running.isna()) \
        | ((stops["stop_seq"] > 0) & (stops["stop_seq"] < last) & standing.isna())
    parts = pd.DataFrame({"running": running, "standing": standing, "missing": needed}).groupby(by, sort=False).agg(
        running=("running", "sum"), standing=("standing", "sum"), missing=("missing", "any"))
    out = out.join(parts)
    out["complete"] = ~out["missing"] & out["dep_0"].notna() & out["terminus"].notna()
    return out.drop(columns="missing").reset_index()


def increments(stops: pd.DataFrame) -> pd.DataFrame:
    """Delay added at each stop row: standing at the stop, and running into it from the previous stop."""
    by = [stops[c] for c in TRIP]
    last = stops.groupby(by, sort=False)["stop_seq"].transform("max")
    dep_prev = stops.groupby(by, sort=False)["dep_delay_s"].shift(1)
    return pd.DataFrame({
        "BPUIC": stops["BPUIC"], "name": stops["HALTESTELLEN_NAME"],
        "running": (stops["arr_delay_s"] - dep_prev).where(stops["stop_seq"] > 0),
        "standing": (stops["dep_delay_s"] - stops["arr_delay_s"]).where((stops["stop_seq"] > 0) & (stops["stop_seq"] < last)),
        "origin": stops["dep_delay_s"].where(stops["stop_seq"] == 0),
        # departure to departure (arrival at the terminus): the dwell and the running margin cancel out
        "segment": stops["dep_delay_s"].where(stops["stop_seq"] < last, stops["arr_delay_s"]).sub(dep_prev).where(stops["stop_seq"] > 0),
    })


def station_sums(inc: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for kind in (*KINDS, "segment"):
        v = inc[kind]
        rows[f"{kind}_n"] = v.notna()
        rows[f"{kind}_added"] = v.clip(lower=0)
        rows[f"{kind}_absorbed"] = (-v).clip(lower=0)
        rows[f"{kind}_added_large"] = v.where(v >= LARGE, 0)
        rows[f"{kind}_absorbed_large"] = (-v).where(-v >= LARGE, 0)
    frame = pd.DataFrame(rows).fillna(0).assign(BPUIC=inc["BPUIC"], passages=1)
    return frame.groupby("BPUIC").sum()


def concentration(values: pd.Series, top: float = 0.05) -> float:
    v = np.sort(values.to_numpy(dtype=float))[::-1]
    k = max(1, int(np.ceil(top * len(v))))
    return float(v[:k].sum() / v.sum()) if v.sum() > 0 else float("nan")


def summarize_trips(trips: pd.DataFrame) -> dict:
    out = {"trips": len(trips), "trips_terminus_real": int(trips["terminus"].notna().sum())}
    t = trips[trips["terminus"].notna()]
    for name, lo, hi in zip(BAND_NAMES, BANDS[:-1], BANDS[1:]):
        g = t[(t["terminus"] > lo) & (t["terminus"] <= hi)]
        entry = {"trips": len(g), "mean_terminus_s": float(g["terminus"].mean())}
        for col in [*(f"dep_{j}" for j in NEXT_STOPS), *(f"frac_{f}" for f in FRACTIONS)]:
            h = g[g[col].notna()]
            entry[col] = {"trips": len(h), "mean_s": float(h[col].mean()),
                          "aggregate_share": float(h[col].sum() / h["terminus"].sum()) if len(h) else float("nan"),
                          "share_trips_half_present": float((h[col] >= 0.5 * h["terminus"]).mean()) if len(h) else float("nan"),
                          "corr": float(h[col].corr(h["terminus"])) if len(h) > 2 else float("nan")}
        c = g[g["complete"]]
        entry["complete"] = {"trips": len(c), "origin_s": float(c["dep_0"].mean()), "running_s": float(c["running"].mean()),
                             "standing_s": float(c["standing"].mean()), "terminus_s": float(c["terminus"].mean()),
                             "max_identity_error_s": float((c["dep_0"] + c["running"] + c["standing"] - c["terminus"]).abs().max())
                             if len(c) else float("nan")}
        out[name] = entry
    return out


def summarize_stations(st: pd.DataFrame) -> dict:
    out = {"stations": len(st)}
    share_passages = concentration(st["passages"])
    for variant, suffix, kinds in ((f"{v}_{size}", suffix, kinds) for v, kinds in VARIANTS.items()
                                   for size, suffix in (("all", ""), ("large", "_large"))):
        added = sum(st[f"{k}_added{suffix}"] for k in kinds)
        absorbed = sum(st[f"{k}_absorbed{suffix}"] for k in kinds)
        top = added.sort_values(ascending=False).index[: max(1, int(np.ceil(0.05 * len(st))))]
        out[variant] = {"added_hours": float(added.sum() / 3600), "absorbed_hours": float(absorbed.sum() / 3600),
                        "top5_share_added": concentration(added),
                        "top5_share_passages_of_those": float(st.loc[top, "passages"].sum() / st["passages"].sum()),
                        "top1_share_added": concentration(added, 0.01),
                        **{f"{k}_share_of_added": float(st[f"{k}_added{suffix}"].sum() / added.sum()) for k in kinds}}
    out["top5_share_passages"] = share_passages
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    args = parser.parse_args()
    start = time.perf_counter()
    trips, stations, names, matrix = [], [], {}, np.zeros((N_STATES, N_STATES), dtype=np.int64)
    days = sorted((STOPS / args.month).glob("????-??-??.parquet"))
    for path in days:
        stops, _ = prepare(compute(pd.read_parquet(path))[0])
        trips.append(trip_table(stops))
        inc = increments(stops)
        stations.append(station_sums(inc))
        names.update(inc.drop_duplicates("BPUIC").set_index("BPUIC")["name"].to_dict())
        t = transitions(stops)
        np.add.at(matrix, (t["sx"].to_numpy(), t["sy"].to_numpy()), 1)
        print(path.stem, len(trips[-1]), "trips", round(time.perf_counter() - start), "s", flush=True)
    trips = pd.concat(trips, ignore_index=True)
    st = pd.concat(stations).groupby(level=0).sum()
    st["name"] = st.index.map(names)
    result = {"month": args.month, "days": len(days), "trips": summarize_trips(trips), "stations": summarize_stations(st),
              "transitions": matrix.tolist(), "seconds": None}
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = RESULTS / f"{args.month}-stations.parquet"
    st.reset_index().to_parquet(table.with_name(table.name + ".part"), index=False)
    table.with_name(table.name + ".part").replace(table)
    trips_path = RESULTS / f"{args.month}-trips.parquet"
    trips.to_parquet(trips_path.with_name(trips_path.name + ".part"), index=False)
    trips_path.with_name(trips_path.name + ".part").replace(trips_path)
    result["seconds"] = round(time.perf_counter() - start, 1)
    target = RESULTS / f"{args.month}.json"
    target.with_name(target.name + ".part").write_text(json.dumps(result, indent=1), encoding="utf-8")
    target.with_name(target.name + ".part").replace(target)
    print("seconds", result["seconds"])


if __name__ == "__main__":
    main()
