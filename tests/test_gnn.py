"""N1: snapshots never read past the forecast instant; the graph layers and the forward pass."""

import numpy as np
import pandas as pd
import torch

from tests.test_neighbors import network
from trains.gnn import SNAPSHOT, N1, Data, normalized_adjacency, predict, snapshots, train
from trains.neighbors import Arrivals, Graph, instants


def test_snapshot_of_each_pair_is_at_or_before_its_forecast_instant():
    s = network()
    d = Data(s, Graph(s))
    t = instants(pd.Series(pd.to_datetime(["2026-06-10 08:00"])), pd.Series([0.0]))[0]  # t leaves A at 08:00
    first = d.pairs.index[(d.pairs["FAHRT_BEZEICHNER"] == "t") & (d.pairs["origin_seq"] == 0)][0]
    snap = d.times[d.snap[first]]
    assert snap <= t < snap + SNAPSHOT


def test_node_inputs_ignore_arrivals_after_the_snapshot():
    s = network(other_delays=(0, 240, 0), other_start="2026-06-10 07:45")  # o reaches B at 07:59
    g = Graph(s)
    a = Arrivals(s, g)
    b = g.code(pd.Series(["B"]))[0]
    at = lambda hhmm: instants(pd.Series(pd.to_datetime([f"2026-06-10 {hhmm}"])), pd.Series([0.0]))  # noqa: E731
    before, after = snapshots(a, len(g.stations), at("07:55"))[0, b], snapshots(a, len(g.stations), at("08:00"))[0, b]
    assert before[3] == 0 and after[3] == 1 and after[0] == 4.0   # 240 s = 4 min, seen only from 08:00


def test_adjacency_is_symmetric_with_self_loops():
    a = normalized_adjacency(Graph(network())).to_dense()
    assert torch.allclose(a, a.T) and (torch.diagonal(a) > 0).all()


def test_forward_and_training_run():
    s = network()
    g = Graph(s)
    d = Data(s, g)
    model, history = train(d, d, normalized_adjacency(g), max_epochs=2)
    pred = predict(model, d)
    assert pred.shape == (len(d.pairs), 4) and np.isfinite(pred).all() and len(history) >= 1


def test_later_snapshots_never_change_a_forecast():
    s = network()
    g = Graph(s)
    d = Data(s, g)
    model = N1(d.vocab, d.num.shape[1], normalized_adjacency(g))
    torch.manual_seed(0)
    base = predict(model, d)
    assert len(d.times) > 1
    cut = int(np.median(d.snap))
    d.nodes = d.nodes.clone()
    d.nodes[cut + 1:] += 100.0          # the network state after snapshot `cut`
    changed = predict(model, d)
    early = d.snap <= cut
    assert np.allclose(base[early], changed[early], atol=1e-5)
    assert not np.allclose(base[~early], changed[~early], atol=1e-5)
