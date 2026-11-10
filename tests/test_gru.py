"""R1: the state at k never reads later stops; offsets come back as delays."""

import numpy as np
import torch

from tests.test_baselines import line_trip, prepared
from trains.gru import R1, SCALE, Data, predict, train


def data(delays_t=(0, 60, 120, 180, 240, 300), delays_u=(0, 30, 60, 90, 120, 150)):
    s, _ = prepared(line_trip("t", list(delays_t)) + line_trip("u", list(delays_u), start="2026-06-10 09:00"))
    return Data(s)


def test_forecast_at_k_does_not_change_with_later_delays():
    torch.manual_seed(0)
    a = data()
    model = R1(a.vocab, a.num.shape[1])
    b = Data(prepared(line_trip("t", [0, 60, 120, 900, 1800, 2400]) + line_trip("u", [0, 30, 60, 90, 120, 150],
                                                                               start="2026-06-10 09:00"))[0], a.vocab)
    pa, pb = predict(model, a), predict(model, b)
    known = (a.pairs["FAHRT_BEZEICHNER"] == "u") | (a.pairs["origin_seq"] <= 2)
    assert (a.pairs[["FAHRT_BEZEICHNER", "origin_seq", "h"]].values == b.pairs[["FAHRT_BEZEICHNER", "origin_seq", "h"]].values).all()
    assert np.allclose(pa[known.to_numpy()], pb[known.to_numpy()], atol=1e-4)
    assert not np.allclose(pa[~known.to_numpy()], pb[~known.to_numpy()], atol=1e-4)


def test_step_inputs_hold_only_what_is_known_at_each_stop():
    d = data()
    t0 = d.x[d.starts[0]: d.starts[0] + d.lengths[0]]
    assert t0[0, 1] == 0 and t0[0, 3] == 1          # origin: no arrival, a departure
    assert t0[-1, 3] == 0                           # terminus: no departure
    assert t0[2, 0] == 2.0 and t0[2, 2] == 2.0      # 120 s at stop 2, in minutes


def test_prediction_adds_back_the_departure_delay():
    d = data()
    model = R1(d.vocab, d.num.shape[1])
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    pred = predict(model, d)
    assert np.allclose(pred, d.pairs["dep_delay_k"].to_numpy()[:, None])
    assert np.allclose(d.offset * SCALE, d.pairs["y"] - d.pairs["dep_delay_k"])


def test_training_runs_and_keeps_the_best_epoch():
    d = data()
    model, history = train(d, d, max_epochs=3)
    assert 1 <= len(history) <= 3 and all(np.isfinite(h["valid_loss"]) for h in history)
