"""Exploratory runs, chosen after the grid results were seen (study notes, amendment of 11 November 2026).

    uv run python -m trains.explore              # every step of every fold; finished steps are skipped
    uv run python -m trains.explore --folds 1    # the first fold only, to measure time
    uv run python -m trains.explore --analyse    # comparisons and interval coverage -> results/explore.json

These are leads, not confirmations: they change no verdict of H1-H6. Same folds as trains.grid.
- seg_offset: median of (y - departure delay at k) in the cells of P2 (line, direction, stop k,
  target; then stop k, target; then the horizon alone), 20 observations at least. Rows of a week the
  model learns from are coded from its other learning weeks only; validation and test rows from all
  of its learning weeks.
- G1+seg: G1 plus seg_offset, same fixed trees, refit on the 3 weeks.
- R1+seg: R1 plus seg_offset among the head inputs.
- L1: one linear model per horizon on the numeric features of G1 plus seg_offset, the 4 outputs and
  the loss of R1, early stopping on the validation week.
- CQR: q10 and q90 of G1 trained on the 2 training weeks; on the validation week, the conformal margin
  that gives 80 % coverage, one for all pairs and one per perturbation flag. In --analyse the margins
  widen (or narrow) the G1 test intervals of the grid.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from trains import analysis, gbm, grid, gru
from trains.baselines import HORIZONS, MIN_CELL
from trains.delays import TRIP
from trains.strata import join, save

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "explore"
PREDICTIONS = ROOT / "results" / "predictions" / "explore"
OUT = ROOT / "results" / "explore.json"
SEG_LEVELS = (["line", "direction", "stop_k", "target_stop"], ["stop_k", "target_stop"])
STEPS = ("G1+seg", "CQR", "R1+seg", "L1")
COVERAGE = 0.8
L1_BATCH, L1_LR = 8192, 1e-2


# ---- segment offset -------------------------------------------------------------------------------

def week_of(frame: pd.DataFrame) -> pd.Series:
    day = frame["BETRIEBSTAG"]
    return (day - pd.to_timedelta(day.dt.day_of_week, unit="D")).dt.normalize()


def seg_tables(pairs: pd.DataFrame) -> tuple[list[pd.DataFrame], pd.Series]:
    """Median offset and count per cell, from learning pairs (which hold y)."""
    p = pairs.assign(offset=pairs["y"] - pairs["dep_delay_k"]).dropna(subset=["offset"])
    levels = [p.groupby(["h", *k], dropna=False)["offset"].agg(["median", "size"]).reset_index() for k in SEG_LEVELS]
    return levels, p.groupby("h")["offset"].median()


def seg_apply(pairs: pd.DataFrame, tables) -> np.ndarray:
    """seg_offset of each pair from the tables; never reads the pair's own y."""
    levels, overall = tables
    out = np.full(len(pairs), np.nan)
    for keys, table in zip(SEG_LEVELS, levels):
        cell = pairs[["h", *keys]].merge(table, on=["h", *keys], how="left")
        use = (cell["size"].to_numpy() >= MIN_CELL) & np.isnan(out)
        out[use] = cell["median"].to_numpy()[use]
    rest = np.isnan(out)
    out[rest] = pairs["h"].map(overall).to_numpy(dtype=float)[rest]
    return out


def seg_learning(learn: pd.DataFrame) -> np.ndarray:
    """seg_offset of learning pairs: each week coded from the other learning weeks only."""
    weeks = week_of(learn).to_numpy()
    out = np.full(len(learn), np.nan)
    for w in np.unique(weeks):
        own = weeks == w
        out[own] = seg_apply(learn[own], seg_tables(learn[~own]))
    return out


# ---- steps ----------------------------------------------------------------------------------------

def gbm_seg(f, cache: dict, trees: dict) -> dict:
    """G1+seg: G1 features plus seg_offset, refit on training + validation weeks with the fixed trees."""
    start = time.perf_counter()
    train_s, valid_s, test_s, counts = gbm.load_sets(f, cache)
    refit_all = pd.concat([gbm.build(train_s), gbm.build(valid_s)], ignore_index=True)
    test_all = gbm.build(test_s)
    test_all["seg_offset"] = seg_apply(test_all, seg_tables(refit_all))
    refit_all["seg_offset"] = seg_learning(refit_all)
    features = [*gbm.NUMERIC, "seg_offset", *gbm.CATEGORICAL]
    frames, scores, models = [], {}, {}
    for h in HORIZONS:
        refit = gbm.to_target(refit_all[refit_all["h"] == h], "offset")
        test = test_all[test_all["h"] == h]
        refit_enc, test_enc = gbm.encode([refit, test], reference=refit)
        predictions = {}
        for loss in gbm.LOSSES:
            model, info = gbm.train_one(refit_enc, refit_enc, refit_enc, loss, features, trees[(h, loss)],
                                        grid.QUANTILE_EXTRA.get(loss))
            predictions[loss] = gbm.from_target(model.predict(test_enc[features]), test, "offset")
            info["importance_gain"] = dict(zip(features, map(float, model.feature_importance("gain"))))
            models.setdefault(h, {})[loss] = info
            print(f"  h={h} {loss}: {info['refit_seconds']} s", flush=True)
        scores[h] = gbm.score(test["y"].to_numpy(), predictions)
        q = np.sort(np.column_stack([predictions["q10"], predictions["q50"], predictions["q90"]]), axis=1)
        frames.append(test.assign(**{"G1+seg-mean": predictions["l2"], "G1+seg-median": predictions["q50"],
                                     "G1+seg-q10": q[:, 0], "G1+seg-q90": q[:, 2]}))
    frame = pd.concat(frames, ignore_index=True).rename(columns={"dep_delay_k": "dep_delay_s"})
    save(frame, ["G1+seg-mean", "G1+seg-median", "G1+seg-q10", "G1+seg-q90"], PREDICTIONS / "G1+seg" / f"{f.test_week.date()}.parquet")
    return {"counts": {**counts, "refit_pairs": len(refit_all), "test_pairs": len(test_all)}, "models": models,
            "scores": scores, "seconds": round(time.perf_counter() - start, 1)}


def conformal_margin(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, coverage: float = COVERAGE) -> float:
    """Split-conformal margin m: [lo - m, hi + m] covers y with probability >= coverage (CQR)."""
    e = np.maximum(lo - y, y - hi)
    n = len(e)
    if n == 0:
        return float("nan")
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(e, level, method="higher"))


def cqr(f, cache: dict, trees: dict) -> dict:
    """Margins from q10 and q90 of G1 trained on the 2 training weeks and scored on the validation week."""
    start = time.perf_counter()
    train_s, valid_s, _, counts = gbm.load_sets(f, cache)
    train_all, valid_all = gbm.build(train_s), gbm.build(valid_s)
    valid_week = str(f.validation_weeks[0].date())
    flags = analysis.context(valid_week)[[*TRIP, "origin_seq", "perturbation"]]
    valid_all = valid_all.merge(flags, on=[*TRIP, "origin_seq"], how="left", validate="many_to_one")
    valid_all["perturbation"] = valid_all["perturbation"].fillna(False).astype(bool)
    margins = {}
    for h in HORIZONS:
        train = gbm.to_target(train_all[train_all["h"] == h], "offset")
        valid = valid_all[valid_all["h"] == h]
        train_enc, valid_enc = gbm.encode([train, valid], reference=train)
        q = {}
        for loss in ("q10", "q90"):
            model, _ = gbm.train_one(train_enc, train_enc, train_enc, loss, gbm.FEATURES, trees[(h, loss)], grid.QUANTILE_EXTRA[loss])
            q[loss] = gbm.from_target(model.predict(valid_enc[gbm.FEATURES]), valid, "offset")
        lo, hi = np.minimum(q["q10"], q["q90"]), np.maximum(q["q10"], q["q90"])
        y, pert = valid["y"].to_numpy(), valid["perturbation"].to_numpy()
        margins[h] = {"all": conformal_margin(lo, hi, y), "perturbation": conformal_margin(lo[pert], hi[pert], y[pert]),
                      "other": conformal_margin(lo[~pert], hi[~pert], y[~pert]),
                      "validation_coverage_before": float(((y >= lo) & (y <= hi)).mean()),
                      "pairs": int(len(y)), "perturbation_pairs": int(pert.sum())}
        print(f"  h={h}", {k: round(v, 3) if isinstance(v, float) else v for k, v in margins[h].items()}, flush=True)
    return {"counts": counts, "validation_week": valid_week, "margins": margins, "seconds": round(time.perf_counter() - start, 1)}


def seg_input(tables=None):
    """extra() for gru.Data: seg_offset in minutes; learning pairs coded week out, others from `tables`."""
    def extra(pairs):
        s = seg_learning(pairs) if tables is None else seg_apply(pairs, tables)
        return (np.clip(s, -1800, 1800) / gru.SCALE)[:, None]
    return extra


def gru_seg(f, cache: dict) -> dict:
    start = time.perf_counter()
    train_s, valid_s, test_s, counts = gbm.load_sets(f, cache)
    tr = gru.Data(train_s, extra=seg_input())
    tables = seg_tables(tr.pairs)
    va, te = gru.Data(valid_s, tr.vocab, seg_input(tables)), gru.Data(test_s, tr.vocab, seg_input(tables))
    model, history = gru.train(tr, va, max_epochs=grid.MAX_EPOCHS)
    pred = gru.predict(model, te)
    q = np.sort(pred[:, 1:], axis=1)
    frame = te.pairs.rename(columns={"dep_delay_k": "dep_delay_s"}).assign(
        **{"R1+seg-mean": pred[:, 0], "R1+seg-median": pred[:, 2], "R1+seg-q10": q[:, 0], "R1+seg-q90": q[:, 2]})
    save(frame, ["R1+seg-mean", "R1+seg-median", "R1+seg-q10", "R1+seg-q90"], PREDICTIONS / "R1+seg" / f"{f.test_week.date()}.parquet")
    scores = {h: {k.replace("R1", "R1+seg"): v for k, v in s.items()} for h, s in gru.scores(pred, te.pairs).items()}
    return {"max_epochs": grid.MAX_EPOCHS, "counts": {**counts, "train_pairs": len(tr.pairs), "test_pairs": len(te.pairs)},
            "history": history, "scores": scores, "seconds": round(time.perf_counter() - start, 1)}


class Linear:
    """Standardised numeric inputs with missing flags; the scaling is fitted on the training pairs."""

    def __init__(self, train: pd.DataFrame):
        x = train[self.columns()].astype(float)
        self.mean, self.std = x.mean(), x.std().replace(0, 1).fillna(1)

    @staticmethod
    def columns():
        return [*gbm.NUMERIC, "seg_offset"]

    def inputs(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.columns()].astype(float)
        z = ((x - self.mean) / self.std).clip(-5, 5)
        return np.column_stack([z.fillna(0).to_numpy(), x.isna().to_numpy()]).astype(np.float32)


def linear_fit(x_tr, y_tr, x_va, y_va, seed: int = 0, max_epochs: int = grid.MAX_EPOCHS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Linear(x_tr.shape[1], 1 + len(gru.QUANTILES))
    opt = torch.optim.Adam(model.parameters(), lr=L1_LR)
    xt, yt, xv, yv = map(torch.from_numpy, (x_tr, y_tr, x_va, y_va))
    history, best, best_state, waited = [], np.inf, None, 0
    for epoch in range(max_epochs):
        for idx in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // L1_BATCH)):
            opt.zero_grad()
            loss = gru.loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            valid = float(gru.loss_fn(model(xv), yv))
        history.append({"epoch": epoch + 1, "valid_loss": valid})
        if valid < best - 1e-4:
            best, best_state, waited = valid, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= gru.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, history


def linear(f, cache: dict) -> dict:
    start = time.perf_counter()
    train_s, valid_s, test_s, counts = gbm.load_sets(f, cache)
    train_all, valid_all, test_all = gbm.build(train_s), gbm.build(valid_s), gbm.build(test_s)
    tables = seg_tables(train_all)
    valid_all["seg_offset"], test_all["seg_offset"] = seg_apply(valid_all, tables), seg_apply(test_all, tables)
    train_all["seg_offset"] = seg_learning(train_all)
    frames, histories = [], {}
    offset = lambda d: ((d["y"] - d["dep_delay_k"]) / gru.SCALE).to_numpy(np.float32)  # noqa: E731
    for h in HORIZONS:
        tr, va, te = (d[d["h"] == h] for d in (train_all, valid_all, test_all))
        tr, va = tr[tr["dep_delay_k"].notna()], va[va["dep_delay_k"].notna()]
        scale = Linear(tr)
        model, histories[h] = linear_fit(scale.inputs(tr), offset(tr), scale.inputs(va), offset(va))
        with torch.no_grad():
            pred = model(torch.from_numpy(scale.inputs(te))).numpy() * gru.SCALE + te["dep_delay_k"].to_numpy()[:, None]
        q = np.sort(pred[:, 1:], axis=1)
        frames.append(te.assign(**{"L1-mean": pred[:, 0], "L1-median": pred[:, 2], "L1-q10": q[:, 0], "L1-q90": q[:, 2]}))
    frame = pd.concat(frames, ignore_index=True)
    scores = {h: {"n": len(g), "L1-median": {"mae": float((g["L1-median"] - g["y"]).abs().mean())}} for h, g in frame.groupby("h")}
    save(frame.rename(columns={"dep_delay_k": "dep_delay_s"}), ["L1-mean", "L1-median", "L1-q10", "L1-q90"],
         PREDICTIONS / "L1" / f"{f.test_week.date()}.parquet")
    return {"counts": counts, "history": histories, "scores": scores, "seconds": round(time.perf_counter() - start, 1)}


def run(month: pd.Period, steps: list[str], cache: dict, trees: dict) -> None:
    f = grid.fold(month)
    week = f.test_week.date().isoformat()
    for step in steps:
        path = RESULTS / step / f"{week}.json"
        if path.exists():
            print("done already:", step, week, flush=True)
            continue
        start = time.perf_counter()
        print(time.strftime("%H:%M"), step, week, flush=True)
        result = {"G1+seg": lambda: gbm_seg(f, cache, trees), "CQR": lambda: cqr(f, cache, trees),
                  "R1+seg": lambda: gru_seg(f, cache), "L1": lambda: linear(f, cache)}[step]()
        result |= {"step": step, "test_week": week, "exploratory": True}
        grid.write(path, result)
        print(time.strftime("%H:%M"), step, week, round(time.perf_counter() - start), "s", flush=True)
        gc.collect()
    for day in [d for d in cache if d < f.test_week - pd.Timedelta(weeks=2)]:
        del cache[day]


# ---- analysis -------------------------------------------------------------------------------------

def coverage_counts(frame: pd.DataFrame, margins: dict | None) -> dict:
    """Inside counts off-peak, at peak and in perturbation, for the raw and the corrected G1 intervals."""
    out = {}
    for h, g in frame.groupby("h"):
        y, lo, hi = g["y"], g["G1-q10"], g["G1-q90"]
        bands = {"G1": (lo, hi), "G1+seg": (g["G1+seg-q10"], g["G1+seg-q90"])}
        if margins is not None:
            m = margins[h]
            bands["G1 CQR"] = (lo - m["all"], hi + m["all"])
            mm = np.where(g["perturbation"], m["perturbation"], m["other"])
            bands["G1 CQR by perturbation"] = (lo - mm, hi + mm)
        offpeak = ~g["peak"] & ~g["perturbation"]
        out[h] = {name: {k: {"inside": int(((y >= a) & (y <= b))[mask].sum()), "n": int(mask.sum()),
                             "width_sum": float((b - a)[mask].sum())}
                         for k, mask in (("offpeak", offpeak), ("peak", g["peak"]), ("perturbation", g["perturbation"]))}
                  for name, (a, b) in bands.items()}
    return out


def analyse() -> None:
    start = time.perf_counter()
    models = ["P0", "P0-arr", "P2", "G1", "R1", "G1+seg", "R1+seg", "L1"]
    per_week, cover = {}, {}
    for week in analysis.weeks():
        frames = [analysis.load(week)]
        for family in (PREDICTIONS / s for s in ("G1+seg", "R1+seg", "L1")):
            frames.append(pd.read_parquet(family / f"{week}.parquet"))
        frame = join(frames).merge(analysis.context(week), on=[*TRIP, "origin_seq"], how="left", validate="many_to_one")
        frame[["peak", "perturbation"]] = frame[["peak", "perturbation"]].fillna(False).astype(bool)
        per_week[week] = analysis.weekly(frame, models)
        cqr_file = RESULTS / "CQR" / f"{week}.json"
        margins = json.loads(cqr_file.read_text(encoding="utf-8"))["margins"] if cqr_file.exists() else None
        cover[week] = coverage_counts(frame, margins)
        print(week, len(frame), "pairs", round(time.perf_counter() - start), "s", flush=True)
        del frame, frames
        gc.collect()
    for w in per_week.values():
        for h in HORIZONS:
            w[h]["persistence"] = w[h]["P2"]  # the persistence of the grid at every horizon
    family = {}
    for h in HORIZONS:
        for model, ref in (("G1+seg", "G1"), ("R1+seg", "R1"), ("R1+seg", "G1+seg"), ("L1", "persistence"), ("G1+seg", "L1")):
            family[f"{model} vs {ref}|{h}"] = analysis.compare(per_week, model, ref, h)
    tested = {k: v for k, v in family.items() if v is not None}
    adjusted = analysis.holm({k: v["t_p"] for k, v in tested.items()})
    for k, v in tested.items():
        v["holm_p"] = adjusted[k]
        v["significant"] = adjusted[k] < 0.05
        v["clearly_better"] = v["significant"] and v["relative_change"] <= -analysis.CLEAR
        v["clearly_worse"] = v["significant"] and v["relative_change"] >= analysis.CLEAR
    pooled = {h: {m: sum(w[h][m]["abs_sum"] for w in per_week.values()) / sum(w[h]["n"] for w in per_week.values())
                  for m in models} for h in HORIZONS}
    coverage = {}
    for h in HORIZONS:
        for name in cover[next(iter(cover))][h]:
            rows = [c[h][name] for c in cover.values() if name in c[h]]
            coverage.setdefault(h, {})[name] = {
                k: {"coverage": sum(r[k]["inside"] for r in rows) / max(1, sum(r[k]["n"] for r in rows)),
                    "mean_width": sum(r[k]["width_sum"] for r in rows) / max(1, sum(r[k]["n"] for r in rows)),
                    "weeks": len(rows)} for k in ("offpeak", "peak", "perturbation")}
    result = {"exploratory": True, "weeks": list(per_week), "pooled_mae": pooled, "family": family,
              "family_size_tested": len(tested), "coverage": coverage, "per_week": per_week,
              "seconds": round(time.perf_counter() - start, 1)}
    OUT.with_name(OUT.name + ".part").write_text(json.dumps(result, indent=1), encoding="utf-8")
    OUT.with_name(OUT.name + ".part").replace(OUT)
    print("seconds", result["seconds"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=int, default=None, help="only the first folds")
    parser.add_argument("--steps", nargs="*", default=list(STEPS))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--analyse", action="store_true")
    args = parser.parse_args()
    if args.analyse:
        analyse()
        return
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    trees, cache = grid.pilot_trees(), {}
    for month in grid.MONTHS[: args.folds]:
        run(month, args.steps, cache, trees)
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
