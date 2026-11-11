"""H3 and H4 on the grid period, from the monthly outputs of trains.propagation (frozen 10 November 2026).

    uv run python -m trains.h34 2024-11 2025-10

H3: on trips whose REAL terminus arrival is at least 3 min late, the sum of the departure delays at
the origin is at least 50 % of the sum of the terminus delays, over the whole period (also per month).
H4: delay added at a station = origin departure delay (at the origin) plus the departure-to-departure
step (arrival at the terminus) at the station reached, steps of 60 s or more only. The 5 % of
stations that add the most produce more than 50 % of it. Writes results/h34.json and a station table.
"""

import argparse
import json

import numpy as np
import pandas as pd

from trains.propagation import RESULTS, SEGMENT, concentration

LATE = 180


def h3(trips: pd.DataFrame) -> dict:
    t = trips[(trips["terminus"] >= LATE) & trips["dep_0"].notna()]
    return {"trips": len(t), "share_present_at_origin": float(t["dep_0"].sum() / t["terminus"].sum()),
            "share_trips_half_present": float((t["dep_0"] >= 0.5 * t["terminus"]).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", help="YYYY-MM")
    parser.add_argument("last", help="YYYY-MM")
    args = parser.parse_args()
    months = [str(m) for m in pd.period_range(args.first, args.last, freq="M")]
    trips = {m: pd.read_parquet(RESULTS / f"{m}-trips.parquet") for m in months}
    stations = pd.concat([pd.read_parquet(RESULTS / f"{m}-stations.parquet") for m in months])
    names = stations.groupby("BPUIC")["name"].first()
    st = stations.drop(columns="name").groupby("BPUIC").sum()
    st["name"] = names
    st["added_s"] = sum(st[f"{k}_added_large"] for k in SEGMENT)
    st["absorbed_s"] = sum(st[f"{k}_absorbed_large"] for k in SEGMENT)
    st["origin_added_s"] = st["origin_added_large"]
    st["per_passage_s"] = st["added_s"] / st["passages"]
    top = st["added_s"].sort_values(ascending=False).index[: int(np.ceil(0.05 * len(st)))]
    share = concentration(st["added_s"])
    whole = h3(pd.concat(trips.values(), ignore_index=True))
    result = {
        "months": months,
        "H3": {**whole, "threshold": 0.5, "holds": whole["share_present_at_origin"] >= 0.5,
               "per_month": {m: h3(t) for m, t in trips.items()}},
        "H4": {"stations": len(st), "top5_stations": len(top), "top5_share_added": share, "threshold": 0.5, "holds": share > 0.5,
               "top5_share_passages": float(st.loc[top, "passages"].sum() / st["passages"].sum()),
               "added_hours": float(st["added_s"].sum() / 3600), "absorbed_hours": float(st["absorbed_s"].sum() / 3600),
               "origin_share_of_added": float(st["origin_added_s"].sum() / st["added_s"].sum())},
    }
    st.reset_index().to_parquet(RESULTS / "grid-stations.parquet", index=False)
    (RESULTS.parent / "h34.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: {a: b for a, b in v.items() if a != "per_month"} if isinstance(v, dict) else v for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
