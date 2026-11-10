"""Recent delays around a station, known at the forecast instant (study notes, amendment of 10 November 2026).

Shared by "G1 + neighbours" and N1. The graph comes from the timetable: two consecutive planned
stops of one trip form an edge (undirected). For the station k and the target station, and for
their direct neighbours pooled together: mean arrival delay, number of arrivals and share of
arrivals 3 min late or more, over the REAL arrivals whose actual time falls in the 30 minutes
before the forecast instant (the actual departure from k). An arrival at the forecast instant
itself or later is never used.

Instants are in UTC: planned local time converted (a time in the repeated or missing hour of a
clock change gives no instant), plus the delay. Arrivals are taken from the stops passed in, so
the first 30 minutes of a set (training, validation, test) see fewer arrivals; nothing leaks.
"""

import numpy as np
import pandas as pd

from trains.delays import TRIP, _to_utc

WINDOW = 30 * 60
LATE = 180
SIDES = {"k": "stop_k", "target": "target_stop"}
STATS = ("mean", "n", "late_share")
COLUMNS = [f"{side}_{scope}_{s}" for side in SIDES for scope in ("own", "nb") for s in STATS]
_SPAN = 10 ** 10  # seconds; larger than any UTC instant in seconds


def instants(planned: pd.Series, delay: pd.Series) -> np.ndarray:
    """Actual instant in UTC seconds (float, NaN when unknown)."""
    utc, _ = _to_utc(planned)
    seconds = (utc - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return (seconds + delay).to_numpy(dtype=float)


class Graph:
    """Stations as integer codes, and the neighbours of each code in CSR form."""

    def __init__(self, stops: pd.DataFrame):
        nxt = stops.groupby([stops[c] for c in TRIP], sort=False)["BPUIC"].shift(-1)
        edges = pd.DataFrame({"a": stops["BPUIC"], "b": nxt}).dropna()
        edges = edges[edges["a"] != edges["b"]]
        self.stations = pd.Index(pd.concat([stops["BPUIC"], edges["b"]]).dropna().unique()).sort_values()
        a, b = self.stations.get_indexer(edges["a"]), self.stations.get_indexer(edges["b"])
        both = np.unique(np.concatenate([np.column_stack([a, b]), np.column_stack([b, a])]), axis=0)
        self.indptr = np.searchsorted(both[:, 0], np.arange(len(self.stations) + 1))
        self.indices = both[:, 1]

    def code(self, station: pd.Series) -> np.ndarray:
        return self.stations.get_indexer(station)

    def neighbours(self, code: int) -> np.ndarray:
        return self.indices[self.indptr[code]: self.indptr[code + 1]]


class Arrivals:
    """REAL arrivals sorted by station and instant, with running sums for window queries."""

    def __init__(self, stops: pd.DataFrame, graph: Graph):
        t = instants(stops["ANKUNFTSZEIT"], stops["arr_delay_s"])
        code = graph.code(stops["BPUIC"])
        ok = ~np.isnan(t) & (code >= 0)
        order = np.lexsort((t[ok], code[ok]))
        self.keys = (code[ok].astype(np.int64) * _SPAN + t[ok].astype(np.int64))[order]
        delay = stops["arr_delay_s"].to_numpy(dtype=float)[ok][order]
        self.sum = np.concatenate([[0.0], np.cumsum(delay)])
        self.late = np.concatenate([[0], np.cumsum(delay >= LATE)])

    def window(self, code: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Count, delay sum and late count of arrivals at `code` with instant in [t - WINDOW, t)."""
        base = code.astype(np.int64) * _SPAN
        # instants are whole seconds: an arrival at t - 1 s is in, at t is out
        lo = np.searchsorted(self.keys, base + np.ceil(t - WINDOW).astype(np.int64), side="left")
        hi = np.searchsorted(self.keys, base + np.ceil(t).astype(np.int64), side="left")
        return hi - lo, self.sum[hi] - self.sum[lo], self.late[hi] - self.late[lo]


def _stats(n, total, late) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"mean": np.where(n > 0, total / n, np.nan), "n": n.astype(float), "late_share": np.where(n > 0, late / n, np.nan)}


def station_state(arrivals: Arrivals, graph: Graph, code: np.ndarray, t: np.ndarray) -> dict:
    """Own and pooled-neighbour statistics for each (station code, instant); NaN where unknown."""
    valid = (code >= 0) & ~np.isnan(t)
    c, tt = np.where(valid, code, 0), np.where(valid, t, 0.0)
    own = _stats(*arrivals.window(c, tt))
    degree = graph.indptr[c + 1] - graph.indptr[c]
    rows = np.repeat(np.arange(len(c)), degree)
    starts = np.repeat(graph.indptr[c], degree)
    offsets = np.arange(len(rows)) - np.repeat(np.cumsum(degree) - degree, degree)
    nb_codes = graph.indices[starts + offsets]
    n, total, late = arrivals.window(nb_codes, tt[rows])
    pooled = [np.bincount(rows, weights=v, minlength=len(c)) for v in (n, total, late)]
    nb = _stats(*pooled)
    out = {}
    for scope, values in (("own", own), ("nb", nb)):
        for s in STATS:
            out[f"{scope}_{s}"] = np.where(valid, values[s], np.nan)
    return out


def forecast_instant(stops: pd.DataFrame) -> pd.DataFrame:
    """Actual departure instant (UTC seconds) of each stop, keyed like the origins of the pairs."""
    return pd.DataFrame({**{c: stops[c] for c in TRIP}, "origin_seq": stops["stop_seq"],
                         "t_forecast": instants(stops["ABFAHRTSZEIT"], stops["dep_delay_s"])})


def add(pairs: pd.DataFrame, stops: pd.DataFrame, graph: Graph, arrivals: Arrivals | None = None) -> pd.DataFrame:
    """The pairs with the 12 neighbour columns; `stops` are the stops the pairs come from."""
    arrivals = arrivals or Arrivals(stops, graph)
    out = pairs.merge(forecast_instant(stops), on=[*TRIP, "origin_seq"], how="left", validate="many_to_one")
    t = out["t_forecast"].to_numpy(dtype=float)
    for side, column in SIDES.items():
        for name, values in station_state(arrivals, graph, graph.code(out[column]), t).items():
            out[f"{side}_{name}"] = values
    return out.drop(columns="t_forecast")
