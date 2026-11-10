"""N1: R1 plus the state of the network around the train (amendment of 10 November 2026).

    uv run python -m trains.gnn 2026-06 --time    # pilot timing: train on week 1, score on week 2

Written from scratch in plain PyTorch. N1 sees everything R1 sees, plus:
- the 12 neighbour columns of "G1 + neighbours" (trains.neighbors), at the exact forecast instant;
- two graph convolution layers over every station. A station's input is the state of its REAL
  arrivals in the 30 minutes before a snapshot: mean delay, log(1 + count), share 3 min late or
  more, and whether it had any arrival. Snapshots are every 5 minutes; a pair uses the last
  snapshot at or before its forecast instant, so nothing after that instant is read. Each layer
  mixes a station with its neighbours, weighted by 1 / sqrt(degree_i * degree_j), self included.
  The outputs at station k and at the target station join the R1 head.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from trains import gru
from trains.delays import TRIP
from trains.gbm import load_sets
from trains.ingest import STOPS
from trains.neighbors import COLUMNS, Arrivals, Graph, add, forecast_instant
from trains.split import folds

SNAPSHOT = 5 * 60
NODE_FEATURES = 4
GRAPH_HIDDEN = 32
RESULTS = gru.ROOT / "results" / "gnn"


def neighbour_inputs(frame: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in COLUMNS:
        v = frame[c].to_numpy(dtype=float)
        if c.endswith("_mean"):
            cols += [np.nan_to_num(np.clip(v / gru.SCALE, -30, 120)), np.isnan(v)]
        elif c.endswith("_n"):
            cols.append(np.log1p(np.nan_to_num(v)))
        else:
            cols.append(np.nan_to_num(v))
    return np.column_stack(cols).astype(np.float32)


def snapshots(arrivals: Arrivals, n_stations: int, times: np.ndarray) -> np.ndarray:
    """Node inputs (snapshot, station, feature) for the given snapshot instants."""
    code = np.tile(np.arange(n_stations), len(times))
    t = np.repeat(times, n_stations).astype(float)
    n, total, late = arrivals.window(code, t)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, total / n, 0.0)
        share = np.where(n > 0, late / n, 0.0)
    x = np.column_stack([np.clip(mean / gru.SCALE, -30, 120), np.log1p(n), share, n > 0]).astype(np.float32)
    return x.reshape(len(times), n_stations, NODE_FEATURES)


def normalized_adjacency(graph: Graph) -> torch.Tensor:
    n = len(graph.stations)
    rows = np.concatenate([np.repeat(np.arange(n), np.diff(graph.indptr)), np.arange(n)])
    cols = np.concatenate([graph.indices, np.arange(n)])
    degree = np.bincount(rows, minlength=n).astype(np.float32)
    values = 1 / np.sqrt(degree[rows] * degree[cols])
    return torch.sparse_coo_tensor(np.vstack([rows, cols]), values.astype(np.float32), (n, n), check_invariants=True).coalesce()


class Data(gru.Data):
    """R1 data plus the neighbour columns, the snapshot of each pair and the station codes."""

    def __init__(self, stops: pd.DataFrame, graph: Graph, vocab: gru.Vocab | None = None):
        super().__init__(stops, vocab)
        stops = stops.reset_index(drop=True)
        arrivals = Arrivals(stops, graph)
        pairs = add(self.pairs, stops, graph, arrivals)
        self.num = np.hstack([self.num, neighbour_inputs(pairs)])
        t = self.pairs.merge(forecast_instant(stops), on=[*TRIP, "origin_seq"], how="left", validate="many_to_one")["t_forecast"].to_numpy()
        snap = np.floor(t / SNAPSHOT) * SNAPSHOT            # at or before the forecast instant
        known = ~np.isnan(snap)
        self.times = np.unique(snap[known])
        self.snap = np.full(len(t), -1, dtype=np.int64)
        self.snap[known] = np.searchsorted(self.times, snap[known])
        self.nodes = torch.from_numpy(snapshots(arrivals, len(graph.stations), self.times))
        self.codes = np.column_stack([graph.code(self.pairs["stop_k"]), graph.code(self.pairs["target_stop"])])
        first = stops.groupby([stops[c] for c in TRIP], sort=False)["ABFAHRTSZEIT"].first().to_numpy()
        self.order = np.argsort(first, kind="stable")      # trips of a batch run at similar times: few snapshots

    def batches(self, shuffle: bool, rng: np.random.Generator | None = None):
        for batch in super().batches(shuffle, rng):
            rows = batch[-1]
            yield (*batch[:-2], torch.from_numpy(self.snap[rows]), torch.from_numpy(self.codes[rows]), batch[-2], rows)


class N1(gru.R1):
    def __init__(self, vocab: gru.Vocab, n_num: int, adjacency: torch.Tensor):
        super().__init__(vocab, n_num)
        self.adjacency = adjacency
        self.conv1 = nn.Linear(NODE_FEATURES, GRAPH_HIDDEN)
        self.conv2 = nn.Linear(GRAPH_HIDDEN, GRAPH_HIDDEN)
        width = gru.HIDDEN + n_num + sum(gru.EMBED.values()) + 2 * GRAPH_HIDDEN
        self.head = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 1 + len(gru.QUANTILES)))
        self.nodes = None

    def propagate(self, x: torch.Tensor) -> torch.Tensor:
        """x: (snapshots, stations, features) -> (snapshots, stations, hidden)."""
        def conv(h, layer):
            h = layer(h)
            s, n, f = h.shape
            mixed = torch.sparse.mm(self.adjacency, h.permute(1, 0, 2).reshape(n, s * f))
            return mixed.reshape(n, s, f).permute(1, 0, 2)
        return conv(torch.relu(conv(x, self.conv1)), self.conv2)

    def forward(self, seq, slot, pos, num, cat, snap, codes):
        states, _ = self.gru(seq)
        h = states[slot, pos]
        e = [emb(cat[:, i]) for i, emb in enumerate(self.embed)]
        used, index = torch.unique(snap.clamp(min=0), return_inverse=True)
        z = self.propagate(self.nodes[used])
        parts = []
        for j in range(2):
            c = codes[:, j]
            g = z[index, c.clamp(min=0)]
            parts.append(g * ((c >= 0) & (snap >= 0)).unsqueeze(1).float())
        return self.head(torch.cat([h, num, *e, *parts], dim=1))


def with_nodes(model: N1, data: Data) -> N1:
    model.nodes = data.nodes
    return model


def run_batches(model, data, fn):
    with_nodes(model, data)
    for seq, slot, pos, num, cat, snap, codes, y, rows in data.batches(shuffle=False):
        fn(model(seq, slot, pos, num, cat, snap, codes), y, rows)


def predict(model: N1, data: Data) -> np.ndarray:
    model.eval()
    out = np.zeros((len(data.pairs), 1 + len(gru.QUANTILES)), dtype=np.float32)
    with torch.no_grad():
        run_batches(model, data, lambda o, y, rows: out.__setitem__(rows, o.numpy()))
    return out * gru.SCALE + data.pairs["dep_delay_k"].to_numpy()[:, None]


def mean_loss(model: N1, data: Data) -> float:
    model.eval()
    acc = [0.0, 0]
    def add_loss(o, y, rows):
        acc[0] += float(gru.loss_fn(o, y)) * len(y)
        acc[1] += len(y)
    with torch.no_grad():
        run_batches(model, data, add_loss)
    return acc[0] / acc[1]


def train(train_data: Data, valid_data: Data, adjacency: torch.Tensor, seed: int = 0, max_epochs: int = gru.MAX_EPOCHS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = N1(train_data.vocab, train_data.num.shape[1], adjacency)
    opt = torch.optim.Adam(model.parameters(), lr=gru.LR)
    history, best, best_state, waited = [], np.inf, None, 0
    for epoch in range(max_epochs):
        start = time.perf_counter()
        model.train()
        with_nodes(model, train_data)
        for seq, slot, pos, num, cat, snap, codes, y, _ in train_data.batches(shuffle=True, rng=rng):
            opt.zero_grad()
            loss = gru.loss_fn(model(seq, slot, pos, num, cat, snap, codes), y)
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
            if waited >= gru.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, history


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
    train_stops, valid_stops, _, _ = load_sets(fold, {})
    graph = Graph(pd.concat([train_stops, valid_stops], ignore_index=True))  # planned timetable only
    train_data = Data(train_stops, graph)
    valid_data = Data(valid_stops, graph, train_data.vocab)
    prepared = time.perf_counter()
    print("pairs", len(train_data.pairs), len(valid_data.pairs), "snapshots", len(train_data.times), "prepared in",
          round(prepared - start, 1), "s", flush=True)
    model, history = train(train_data, valid_data, normalized_adjacency(graph))
    pred = predict(model, valid_data)
    result = {"mode": "timing", "train_weeks": [w.date().isoformat() for w in fold.train_weeks],
              "scored_week": fold.validation_weeks[0].date().isoformat(), "threads": args.threads,
              "stations": len(graph.stations), "parameters": int(sum(p.numel() for p in model.parameters())),
              "pairs": [len(train_data.pairs), len(valid_data.pairs)], "prepare_seconds": round(prepared - start, 1),
              "history": history, "scores": {h: {k.replace("R1", "N1"): v for k, v in s.items()} for h, s in gru.scores(pred, valid_data.pairs).items()},
              "seconds": round(time.perf_counter() - start, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / f"{args.month}_timing.json"
    target.with_name(target.name + ".part").write_text(json.dumps(result, indent=1), encoding="utf-8")
    target.with_name(target.name + ".part").replace(target)
    print(json.dumps(result["scores"], indent=1), "\nseconds", result["seconds"])


if __name__ == "__main__":
    main()
