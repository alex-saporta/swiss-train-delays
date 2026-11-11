"""Tests of the frozen hypotheses on the grid (study notes, section 5, freeze and amendment of 10 November 2026).

    uv run python -m trains.analysis

Reads the per-pair forecasts in results/predictions/grid/ and writes results/analysis.json.
- MAE of a model = MAE of its median forecast (P0, P0-arr and P2 are single forecasts).
- Persistence, per horizon: the one of P0, P0-arr and P2 with the lowest MAE over all test weeks.
- A comparison: weekly MAE differences (model - reference), two-sided paired t-test, Holm over the
  28 comparisons of H1, H2 and H6. "Clearly better": pooled MAE at least 5 % lower and significant.
  The sign test and a Shapiro-Wilk check of the differences are reported beside it.
- H5: coverage of the G1 80 % interval off-peak, at peak and in perturbation, per week.
  Peak: Monday to Friday, planned departure from k in [6 h, 9 h) or [16 h, 19 h).
  Perturbation: in the 60 min before the forecast instant, REAL arrivals of the same line
  (operator + line text) have a mean delay of at least 3 min, with at least 5 arrivals.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from trains.baselines import HORIZONS, day_path, prepare
from trains.delays import TRIP, compute
from trains.neighbors import forecast_instant, instants
from trains.strata import KEYS, PREDICTIONS, join

ROOT = Path(__file__).resolve().parent.parent
GRID = PREDICTIONS / "grid"
OUT = ROOT / "results" / "analysis.json"
PERSISTENCE = ("P0", "P0-arr", "P2")
CLEAR = 0.05
LINE_WINDOW, LINE_LATE, LINE_MIN = 3600, 180, 5


def point(model: str) -> str:
    return model if model in PERSISTENCE else f"{model}-median"


def weeks() -> list[str]:
    return sorted({p.name[:10] for p in GRID.glob("*/*.parquet")})


def load(week: str) -> pd.DataFrame:
    frames = []
    for family in sorted(p for p in GRID.iterdir() if p.is_dir()):
        files = sorted(family.glob(f"{week}*.parquet"))
        if files:
            frames.append(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    return join(frames)


def context(week: str) -> pd.DataFrame:
    """Per origin stop of the test week: peak flag and perturbation flag, from information known at k."""
    days = pd.date_range(week, periods=7)
    stops = pd.concat([prepare(compute(pd.read_parquet(day_path(d)))[0])[0] for d in days], ignore_index=True)
    out = forecast_instant(stops)
    hour = stops["ABFAHRTSZEIT"].dt.hour
    weekday = stops["BETRIEBSTAG"].dt.day_of_week < 5
    out["peak"] = (weekday & (hour.between(6, 8) | hour.between(16, 18))).to_numpy()
    out["perturbation"] = line_perturbation(stops, out["t_forecast"].to_numpy())
    return out


def line_perturbation(stops: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    """True where the line's REAL arrivals in [t - 60 min, t) average 3 min late or more, 5 arrivals at least."""
    line = pd.Index(stops["line"].unique())
    code = line.get_indexer(stops["line"])
    ta = instants(stops["ANKUNFTSZEIT"], stops["arr_delay_s"])
    ok = ~np.isnan(ta)
    order = np.lexsort((ta[ok], code[ok]))
    span = 10 ** 10
    keys = (code[ok].astype(np.int64) * span + ta[ok].astype(np.int64))[order]
    total = np.concatenate([[0.0], np.cumsum(stops["arr_delay_s"].to_numpy(float)[ok][order])])
    valid = ~np.isnan(t)
    tt = np.where(valid, t, 0)
    base = code.astype(np.int64) * span
    lo = np.searchsorted(keys, base + np.ceil(tt - LINE_WINDOW).astype(np.int64), side="left")
    hi = np.searchsorted(keys, base + np.ceil(tt).astype(np.int64), side="left")
    n = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, (total[hi] - total[lo]) / n, 0)
    return valid & (n >= LINE_MIN) & (mean >= LINE_LATE)


def weekly(frame: pd.DataFrame, models: list[str]) -> dict:
    out = {}
    for h, g in frame.groupby("h"):
        entry = {"n": len(g), "n_perturbation": int(g["perturbation"].sum())}
        pert = g["perturbation"].to_numpy()
        for m in models:
            if point(m) in g:
                e = (g[point(m)] - g["y"]).to_numpy(float)
                entry[m] = {"abs_sum": float(np.abs(e).sum()), "sq_sum": float((e ** 2).sum()),
                            "abs_sum_perturbation": float(np.abs(e[pert]).sum())}
        if "G1-q10" in g:
            inside = (g["y"] >= g["G1-q10"]) & (g["y"] <= g["G1-q90"])
            offpeak = ~g["peak"] & ~g["perturbation"]
            entry["coverage"] = {k: {"inside": int(inside[mask].sum()), "n": int(mask.sum())}
                                 for k, mask in (("offpeak", offpeak), ("peak", g["peak"]), ("perturbation", g["perturbation"]))}
        out[h] = entry
    return out


def holm(pvalues: dict) -> dict:
    names = sorted(pvalues, key=pvalues.get)
    m, out, running = len(names), {}, 0.0
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = running
    return out


def compare(per_week: dict, model: str, reference: str, h: str) -> dict | None:
    rows = [w[h] for w in per_week.values() if h in w and model in w[h] and reference in w[h]]
    if len(rows) < 3:
        return None
    mae = lambda r, m: r[m]["abs_sum"] / r["n"]  # noqa: E731
    d = np.array([mae(r, model) - mae(r, reference) for r in rows])
    pooled_model = sum(r[model]["abs_sum"] for r in rows) / sum(r["n"] for r in rows)
    pooled_ref = sum(r[reference]["abs_sum"] for r in rows) / sum(r["n"] for r in rows)
    wins = int((d < 0).sum())
    return {"weeks": len(rows), "mae_model": pooled_model, "mae_reference": pooled_ref,
            "relative_change": pooled_model / pooled_ref - 1, "mean_weekly_difference": float(d.mean()),
            "t_p": float(stats.ttest_1samp(d, 0).pvalue), "weeks_better": wins,
            "sign_p": float(stats.binomtest(wins, len(d)).pvalue), "shapiro_p": float(stats.shapiro(d).pvalue)}


def main() -> None:
    start = time.perf_counter()
    models = ["P0", "P0-arr", "P2", "P1", "M1", "G1", "R1", "G1+nb", "N1"]
    per_week = {}
    for week in weeks():
        frame = load(week)
        frame = frame.merge(context(week), on=[*TRIP, "origin_seq"], how="left", validate="many_to_one")
        frame[["peak", "perturbation"]] = frame[["peak", "perturbation"]].fillna(False).astype(bool)
        per_week[week] = weekly(frame, models)
        print(week, len(frame), "pairs", round(time.perf_counter() - start), "s", flush=True)
    # persistence per horizon, chosen on pooled MAE
    persistence = {}
    for h in HORIZONS:
        pooled = {m: sum(w[h][m]["abs_sum"] for w in per_week.values()) / sum(w[h]["n"] for w in per_week.values())
                  for m in PERSISTENCE}
        persistence[h] = min(pooled, key=pooled.get)
        for w in per_week.values():
            w[h]["persistence"] = w[h][persistence[h]]
    family = {}
    for h in HORIZONS:
        for m in ("G1", "R1", "N1"):
            family[f"H1|{m} vs persistence|{h}"] = compare(per_week, m, "persistence", h)
        family[f"H2|R1 vs G1|{h}"] = compare(per_week, "R1", "G1", h)
        family[f"H6|N1 vs G1+nb|{h}"] = compare(per_week, "N1", "G1+nb", h)
        family[f"H6|G1+nb vs G1|{h}"] = compare(per_week, "G1+nb", "G1", h)
        family[f"H6|N1 vs R1|{h}"] = compare(per_week, "N1", "R1", h)
    tested = {k: v for k, v in family.items() if v is not None}
    adjusted = holm({k: v["t_p"] for k, v in tested.items()})
    for k, v in tested.items():
        v["holm_p"] = adjusted[k]
        v["significant"] = adjusted[k] < 0.05
        v["clearly_better"] = v["significant"] and v["relative_change"] <= -CLEAR
        v["clearly_worse"] = v["significant"] and v["relative_change"] >= CLEAR
    # P0 alone, reported beside (not in the family)
    versus_p0 = {f"{m}|{h}": compare(per_week, m, "P0", h) for h in HORIZONS for m in ("G1", "R1", "N1")}
    # H5
    h5 = {}
    for h in HORIZONS:
        rows = [w[h]["coverage"] for w in per_week.values() if "coverage" in w[h]]
        if not rows:
            continue
        cov = {k: np.array([r[k]["inside"] / r[k]["n"] if r[k]["n"] else np.nan for r in rows]) for k in ("offpeak", "peak", "perturbation")}
        pooled = {k: sum(r[k]["inside"] for r in rows) / max(1, sum(r[k]["n"] for r in rows)) for k in cov}
        tests = {}
        for other in ("peak", "perturbation"):
            d = cov["offpeak"] - cov[other]
            d = d[~np.isnan(d)]
            tests[other] = {"mean_weekly_difference": float(d.mean()), "t_p": float(stats.ttest_1samp(d, 0).pvalue), "weeks": len(d)}
        adj = holm({k: v["t_p"] for k, v in tests.items()})
        for k in tests:
            tests[k]["holm_p"] = adj[k]
            tests[k]["lower_than_offpeak"] = adj[k] < 0.05 and tests[k]["mean_weekly_difference"] > 0
        h5[h] = {"pooled_coverage": pooled, "offpeak_in_78_82": 0.78 <= pooled["offpeak"] <= 0.82,
                 "pairs": {k: sum(r[k]["n"] for r in rows) for k in cov}, "tests": tests}
    pooled_mae = {h: {m: sum(w[h][m]["abs_sum"] for w in per_week.values() if m in w[h]) /
                      sum(w[h]["n"] for w in per_week.values() if m in w[h])
                      for m in models if any(m in w[h] for w in per_week.values())} for h in HORIZONS}
    # H6: the perturbation subset is described, not tested
    perturbation_mae = {h: {m: sum(w[h][m]["abs_sum_perturbation"] for w in per_week.values() if m in w[h]) /
                            max(1, sum(w[h]["n_perturbation"] for w in per_week.values() if m in w[h]))
                            for m in models if any(m in w[h] for w in per_week.values())} for h in HORIZONS}
    result = {"weeks": list(per_week), "persistence": persistence, "pooled_mae": pooled_mae,
              "perturbation_mae": perturbation_mae, "family": family,
              "family_size_tested": len(tested), "versus_p0": versus_p0, "h5": h5, "per_week": per_week,
              "seconds": round(time.perf_counter() - start, 1)}
    OUT.with_name(OUT.name + ".part").write_text(json.dumps(result, indent=1), encoding="utf-8")
    OUT.with_name(OUT.name + ".part").replace(OUT)
    print("seconds", result["seconds"])


if __name__ == "__main__":
    main()
