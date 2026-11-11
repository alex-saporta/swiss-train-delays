# Swiss train delays

A study, not a product. Two questions:

1. Given a train's delay at the stops it has already served, how well can its delay at the next
   stops be forecast, compared with the rule "the current delay stays as it is"?
2. Where do delays start, and how do they spread through the Swiss rail network?

Data: actual arrival and departure times of every train in Switzerland, published daily by
**opentransportdata.swiss** ("Ist-Daten"). Only times with status `REAL` (measured) are used as truth.
The raw data are not republished here; the scripts download them.

Results: see [the report](report.md) *(in progress)*.

## Install

Requires [uv](https://docs.astral.sh/uv/) and, for one month of the archive (January 2025, Deflate64
compression), [7-Zip](https://www.7-zip.org/) on the `PATH`.

```
uv sync
```

## Reproduce

Each command resumes after an interruption; finished steps are skipped.

| Step | Command |
|---|---|
| Download and filter one month (about 1.3 GB, kept as parquet in `data/`) | `uv run python -m trains.ingest 2025-03` |
| Coordinates of the stations | `uv run python -m trains.stations 2025-03` |
| Pilot month (development only): baselines, Markov chain, LightGBM | `uv run python -m trains.baselines 2026-06`, `... trains.markov 2026-06`, `... trains.gbm 2026-06` |
| Pilot timing of the GRU and the graph network | `uv run python -m trains.gru 2026-06 --time`, `... trains.gnn 2026-06 --time` |
| The evaluation grid (12 test weeks, November 2024 to October 2025) | `uv run python -m trains.grid` |
| Tests of the hypotheses | `uv run python -m trains.analysis` |
| Scores by delay band | `uv run python -m trains.strata grid` |
| Propagation, one month | `uv run python -m trains.propagation 2025-03` |
| H3 and H4 over the grid period | `uv run python -m trains.h34 2024-11 2025-10` |
| Figures of one month / of the grid period | `uv run python -m trains.figures 2026-06`, `... trains.figures grid` |
| Unit tests (leakage guards, delay computation, intervals) | `uv run pytest` |

## Models

| Code | Model |
|---|---|
| P0 | Persistence: departure delay at the current stop |
| P0-arr | Persistence from the arrival delay at the current stop |
| P2 | Persistence plus the median offset of the segment (line, direction, stop, target) |
| P1 | Historical mean / median per line, direction, stop and hour |
| M1 | Markov chain on 8 delay states, stop to stop |
| G1 | LightGBM (mean, median, 10 % and 90 % quantiles) on trip features |
| G1 + neighbours | G1 plus recent delays at the current and target stations and their neighbours |
| R1 | Small GRU over the stops already served, one model for every horizon |
| N1 | R1 plus graph convolutions over the station network, written from scratch in PyTorch |

Nothing known after the forecast instant (the actual departure from the current stop) enters a
model; tests check this for every input.

## Licence

Code under the MIT licence. Data: opentransportdata.swiss, free use with attribution; the data
themselves are not redistributed.
