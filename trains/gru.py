"""R1: a small GRU over the stops already passed, one model for every horizon (amendment of 10 November 2026).

    uv run python -m trains.gru 2026-06 --time    # pilot timing: train on week 1, score on week 2

The GRU reads a trip stop by stop. Its state at stop k only depends on stops 0..k, and each step
only holds what is known at the actual departure from that stop: arrival and departure delays,
planned dwell and planned running time from the previous stop. For each pair (k, k+h) the state at
k is joined with what is planned for the target (horizon, stops ahead, planned minutes, hour,
weekday, line, stop k, target stop) and a small network gives 4 outputs on the target of G1, the
offset y - departure delay at k: the mean (L2 loss) and the quantiles 0.1, 0.5 and 0.9 (pinball).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from trains.baselines import HORIZONS
from trains.delays import TRIP
from trains.gbm import build, load_sets
from trains.ingest import STOPS
from trains.split import folds

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "gru"
STEP = ["arr", "arr_known", "dep", "dep_known", "dwell", "run"]
QUANTILES = (0.1, 0.5, 0.9)
EMBED = {"line": 16, "stop_k": 16, "target_stop": 16}
HIDDEN, BATCH_TRIPS, MAX_EPOCHS, PATIENCE, LR = 64, 256, 20, 2, 2e-3
SCALE = 60.0  # seconds per unit: inputs and outputs in minutes


def steps(stops: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step inputs for every stop row, the trip start offsets and lengths. Stops are in trip order."""
    group = [stops[c] for c in TRIP]
    prev_dep = stops.groupby(group, sort=False)["ABFAHRTSZEIT"].shift(1)
    minutes = lambda d: d.dt.total_seconds().div(60).fillna(0).clip(-30, 120)  # noqa: E731
    x = pd.DataFrame({
        "arr": stops["arr_delay_s"].div(SCALE).fillna(0).clip(-30, 120),
        "arr_known": stops["arr_delay_s"].notna().astype(float),
        "dep": stops["dep_delay_s"].div(SCALE).fillna(0).clip(-30, 120),
        "dep_known": stops["dep_delay_s"].notna().astype(float),
        "dwell": minutes(stops["ABFAHRTSZEIT"] - stops["ANKUNFTSZEIT"]),
        "run": minutes(stops["ANKUNFTSZEIT"] - prev_dep),
    })[STEP].to_numpy(dtype=np.float32)
    first = (stops["stop_seq"] == 0).to_numpy()
    starts = np.flatnonzero(first)
    assert (stops["stop_seq"].to_numpy() == np.arange(len(stops)) - np.repeat(starts, np.diff(np.append(starts, len(stops))))).all(),         "stops must be in trip order, each trip starting at stop_seq 0"
    lengths = np.diff(np.append(starts, len(stops)))
    return x, starts, lengths


class Vocab:
    def __init__(self, train: pd.DataFrame):
        self.maps = {c: {v: i + 1 for i, v in enumerate(pd.Index(train[c].dropna().unique()).sort_values())} for c in EMBED}

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([frame[c].map(m).fillna(0).astype(np.int64).to_numpy() for c, m in self.maps.items()])


def pair_numeric(pairs: pd.DataFrame) -> np.ndarray:
    hour = pairs["target_hour"].fillna(0).to_numpy()
    return np.column_stack([
        *(pairs["h"].eq(h).to_numpy() for h in HORIZONS),
        pairs["stops_ahead"].clip(upper=60) / 10, pairs["planned_minutes"].fillna(0).clip(0, 600) / 60,
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        *(pairs["weekday"].eq(d).to_numpy() for d in range(7)),
    ]).astype(np.float32)


class Data:
    """One set (train, validation or test): step inputs per trip and pairs per trip."""

    def __init__(self, stops: pd.DataFrame, vocab: Vocab | None = None, extra=None):
        """`extra(pairs) -> array` adds numeric pair inputs (trains.explore, amendment of 11 November 2026)."""
        stops = stops.reset_index(drop=True)
        self.x, self.starts, self.lengths = steps(stops)
        trip_id = pd.Series(np.repeat(np.arange(len(self.starts)), self.lengths))
        ids = pd.DataFrame({**{c: stops[c] for c in TRIP}, "trip_id": trip_id}).drop_duplicates(TRIP)
        pairs = build(stops).merge(ids, on=TRIP, how="left", validate="many_to_one").sort_values(["trip_id", "origin_seq", "h"])
        self.pairs = pairs.reset_index(drop=True)
        self.vocab = vocab or Vocab(self.pairs)
        self.num = pair_numeric(self.pairs)
        if extra is not None:
            self.num = np.column_stack([self.num, extra(self.pairs)]).astype(np.float32)
        self.cat = self.vocab.encode(self.pairs)
        self.trip = self.pairs["trip_id"].to_numpy()
        self.pos = self.pairs["origin_seq"].to_numpy()
        self.offset = ((self.pairs["y"] - self.pairs["dep_delay_k"]) / SCALE).to_numpy(dtype=np.float32)
        self.bounds = np.searchsorted(self.trip, np.arange(len(self.starts) + 1))
        self.order = np.argsort(self.lengths, kind="stable")  # similar lengths together: less padding

    def batches(self, shuffle: bool, rng: np.random.Generator | None = None):
        chunks = [self.order[i: i + BATCH_TRIPS] for i in range(0, len(self.order), BATCH_TRIPS)]
        if shuffle:
            rng.shuffle(chunks)
        for trips in chunks:
            lo, hi = self.bounds[trips], self.bounds[trips + 1]
            rows = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(trips) else np.array([], int)
            if len(rows) == 0:
                continue
            length = self.lengths[trips].max()
            seq = np.zeros((len(trips), length, len(STEP)), dtype=np.float32)
            for i, t in enumerate(trips):
                seq[i, : self.lengths[t]] = self.x[self.starts[t]: self.starts[t] + self.lengths[t]]
            where = np.searchsorted(trips[np.argsort(trips)], self.trip[rows])
            slot = np.argsort(trips)[where]
            yield (torch.from_numpy(seq), torch.from_numpy(slot), torch.from_numpy(self.pos[rows]),
                   torch.from_numpy(self.num[rows]), torch.from_numpy(self.cat[rows]), torch.from_numpy(self.offset[rows]), rows)


class R1(nn.Module):
    def __init__(self, vocab: Vocab, n_num: int):
        super().__init__()
        self.gru = nn.GRU(len(STEP), HIDDEN, batch_first=True)
        self.embed = nn.ModuleList(nn.Embedding(len(vocab.maps[c]) + 1, d) for c, d in EMBED.items())
        width = HIDDEN + n_num + sum(EMBED.values())
        self.head = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1 + len(QUANTILES)))

    def forward(self, seq, slot, pos, num, cat):
        states, _ = self.gru(seq)                      # causal: the state at k has read stops 0..k
        h = states[slot, pos]
        e = [emb(cat[:, i]) for i, emb in enumerate(self.embed)]
        return self.head(torch.cat([h, num, *e], dim=1))


def loss_fn(out, y):
    mse = ((out[:, 0] - y) ** 2).mean()
    pinball = sum(torch.maximum(q * (y - out[:, i + 1]), (q - 1) * (y - out[:, i + 1])).mean() for i, q in enumerate(QUANTILES))
    return mse + pinball


def predict(model: R1, data: Data) -> np.ndarray:
    model.eval()
    out = np.zeros((len(data.pairs), 1 + len(QUANTILES)), dtype=np.float32)
    with torch.no_grad():
        for seq, slot, pos, num, cat, _, rows in data.batches(shuffle=False):
            out[rows] = model(seq, slot, pos, num, cat).numpy()
    return out * SCALE + data.pairs["dep_delay_k"].to_numpy()[:, None]


def mean_loss(model: R1, data: Data) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for seq, slot, pos, num, cat, y, _ in data.batches(shuffle=False):
            total += float(loss_fn(model(seq, slot, pos, num, cat), y)) * len(y)
            n += len(y)
    return total / n


def train(train_data: Data, valid_data: Data, seed: int = 0, max_epochs: int = MAX_EPOCHS) -> tuple[R1, list[dict]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = R1(train_data.vocab, train_data.num.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history, best, best_state, waited = [], np.inf, None, 0
    for epoch in range(max_epochs):
        start = time.perf_counter()
        model.train()
        for seq, slot, pos, num, cat, y, _ in train_data.batches(shuffle=True, rng=rng):
            opt.zero_grad()
            loss = loss_fn(model(seq, slot, pos, num, cat), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        trained = time.perf_counter()
        valid = mean_loss(model, valid_data)
        history.append({"epoch": epoch + 1, "valid_loss": valid, "train_seconds": round(trained - start, 1),
                        "valid_seconds": round(time.perf_counter() - trained, 1)})
        print(history[-1], flush=True)
        if valid < best - 1e-4:
            best, best_state, waited = valid, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, history


def scores(pred: np.ndarray, pairs: pd.DataFrame) -> dict:
    out = {}
    for h, g in pairs.groupby("h"):
        y, p = g["y"].to_numpy(), pred[g.index]
        q = np.sort(p[:, 1:], axis=1)
        out[h] = {"n": len(g), "R1-mean": {"mae": float(np.abs(p[:, 0] - y).mean()), "rmse": float(np.sqrt(((p[:, 0] - y) ** 2).mean()))},
                  "R1-median": {"mae": float(np.abs(p[:, 2] - y).mean()), "rmse": float(np.sqrt(((p[:, 2] - y) ** 2).mean()))},
                  "interval_80": {"coverage": float(((y >= q[:, 0]) & (y <= q[:, 2])).mean()), "mean_width": float((q[:, 2] - q[:, 0]).mean())}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    parser.add_argument("--time", action="store_true", help="pilot timing on the first fold's validation week")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    days = [pd.Timestamp(p.stem) for p in sorted((STOPS / args.month).glob("????-??-??.parquet"))]
    fold = folds(days, validation_weeks=1)[0]
    train_stops, valid_stops, _, counts = load_sets(fold, {})
    train_data = Data(train_stops)
    valid_data = Data(valid_stops, train_data.vocab)
    prepared = time.perf_counter()
    print("pairs", len(train_data.pairs), len(valid_data.pairs), "prepared in", round(prepared - start, 1), "s", flush=True)
    model, history = train(train_data, valid_data)
    pred = predict(model, valid_data)
    result = {"mode": "timing", "train_weeks": [w.date().isoformat() for w in fold.train_weeks],
              "scored_week": fold.validation_weeks[0].date().isoformat(), "threads": args.threads,
              "parameters": int(sum(p.numel() for p in model.parameters())), "pairs": [len(train_data.pairs), len(valid_data.pairs)],
              "prepare_seconds": round(prepared - start, 1), "history": history, "scores": scores(pred, valid_data.pairs),
              "seconds": round(time.perf_counter() - start, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / f"{args.month}_timing.json"
    target.with_name(target.name + ".part").write_text(json.dumps(result, indent=1), encoding="utf-8")
    target.with_name(target.name + ".part").replace(target)
    print(json.dumps(result["scores"], indent=1), "\nseconds", result["seconds"])


if __name__ == "__main__":
    main()
