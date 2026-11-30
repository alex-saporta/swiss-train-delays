# Swiss train delays

A train has already served some stops, and its delay there is known. How well can its delay at the next stops be forecast, compared with the rule "the current delay stays as it is"? And where do delays start in the Swiss rail network?

This repository holds a small, reproducible study. It uses the actual arrival and departure times of every train stop in Switzerland, from November 2024 to October 2025. The forecast is made at the actual departure from a stop *k*, for the arrival 1, 3 and 5 planned stops later and at the terminus. Nine models are compared on the same 12 test weeks:

| Code | Model |
|---|---|
| P0 / P0-arr | Persistence of the departure / arrival delay at *k* |
| P2 | Persistence plus the median training offset of the segment (line, direction, stop *k*, target) |
| P1 | Historical mean and median per line, direction, target stop and hour |
| M1 | Markov chain on 8 delay states, one matrix per line, direction and segment |
| G1 | LightGBM, mean and quantiles 0.1, 0.5, 0.9, one model per horizon, predicting the change from the departure delay at *k* |
| G1 + nb | G1 plus 12 columns on the last 30 minutes at the stations *k* and target and their neighbours |
| R1 | GRU (64 units) over the stops already served, one model for every horizon, same 4 outputs |
| N1 | R1 plus the 12 neighbour columns and two graph convolution layers over all stations, on 5-minute snapshots |

"Persistence" is the best of P0, P0-arr and P2 at each horizon; it is P2 at every horizon. P2 matters: planned times are rounded to the minute and include running margins, so the plain persistence P0 overstates the delay at the next stop by about half a minute.

## Main results

Six hypotheses, their thresholds and tests were frozen on 10 November 2026, after a pilot on a separate month (June 2026), and before the evaluation. Comparisons use weekly MAE differences over the 12 test weeks, a two-sided paired *t*-test, and the Holm correction over the 28 comparisons of H1, H2 and H6. A model "clearly" beats another if its MAE is at least 5 % lower and the test is significant.

- **LightGBM beats persistence by 16 to 19 % at every horizon**, in all 12 weeks, including one stop ahead, where the frozen hypothesis expected no model to beat it.
- **The GRU and the graph network never beat LightGBM.** They are worse than persistence at one stop ahead, and beat it only from 3 or 5 stops ahead.
- **Recent delays at neighbouring stations help little:** 0.6 to 1.6 % for LightGBM, under the 5 % threshold. On disrupted lines they help more (up to 4.6 %, described without a test).
- **About half of the terminus delay is already there at the origin** (48.7 %, against a threshold of 50 %).
- **Delay is added in many places:** the 5 % of stations that add the most produce 45 % of it, while carrying 22 % of train passages.
- **The 80 % intervals of LightGBM cover a little less than 80 %** (77 to 79 % off-peak), and much less on disrupted lines (69 to 76 %). A conformal margin set separately for disrupted lines brings both to 80 % (exploratory).

MAE in seconds of the median forecast, pooled over the 12 test weeks (3.1 to 3.3 million forecasts per week):

| Horizon | P0 | P2 (persistence) | M1 | G1 | G1 + nb | R1 | N1 |
|---|---|---|---|---|---|---|---|
| 1 stop | 46.7 | 12.3 | 30.0 | 10.3 | **10.3** | 17.0 | 15.4 |
| 3 stops | 58.7 | 32.0 | 39.7 | 26.2 | **25.9** | 31.8 | 30.3 |
| 5 stops | 65.5 | 41.8 | 44.9 | 33.9 | **33.3** | 39.2 | 37.5 |
| terminus | 90.1 | 46.6 | 50.1 | 38.2 | **37.7** | 43.1 | 41.6 |

Change in MAE against the reference. A star marks a clear win. In brackets: the number of test weeks, out of 12, where the model is better.

| Comparison | 1 stop | 3 stops | 5 stops | terminus |
|---|---|---|---|---|
| G1 vs persistence | −16.2 %* (12) | −18.1 %* (12) | −19.0 %* (12) | −18.0 %* (12) |
| R1 vs persistence | +38.0 % (0) | −0.8 %, n.s. (10) | −6.1 %* (11) | −7.5 %* (11) |
| N1 vs persistence | +25.1 % (0) | −5.6 %* (12) | −10.3 %* (12) | −10.7 %* (12) |
| R1 vs G1 | +64.8 % (0) | +21.2 % (0) | +15.9 % (0) | +12.8 % (0) |
| N1 vs G1 + nb | +50.3 % (0) | +16.8 % (0) | +12.5 % (0) | +10.3 % (0) |
| G1 + nb vs G1 | −0.6 % (12) | −1.2 % (12) | −1.6 % (12) | −1.2 % (12) |
| N1 vs R1 | −9.3 %* (12) | −4.8 % (12) | −4.5 % (12) | −3.4 % (12) |

All differences except "R1 vs persistence at 3 stops" are significant after Holm (largest adjusted *p* = 0.022). Some weekly differences involving R1 are not normal (Shapiro–Wilk *p* < 0.01); the sign test, 12/12 or 0/12 in those cases, gives the same conclusion.

By delay at the forecast stop, LightGBM is the best model in every band, and its gain is largest for trains already late: at the terminus, MAE 71 s against 124 s for persistence when the train is 5 to 10 min late at *k*, against 35 s and 40 s when it is on time.

## Hypotheses and verdicts

| Hypothesis | Rule (summary) | Verdict |
|---|---|---|
| H1. Nothing clearly beats persistence one stop ahead; LightGBM and the GRU do at 5 stops and at the terminus | G1, R1, N1 vs persistence | **refuted**: LightGBM clearly beats it at one stop; the second half holds |
| H2. The GRU does not beat LightGBM | R1 never clearly beats G1 | **holds** |
| H3. Most of the terminus delay is already there at the origin | On trips at least 3 min late at the terminus, origin delays sum to at least 50 % of terminus delays | **refuted**, narrowly: 48.7 % (11 of 12 months below 50 %) |
| H4. A few stations produce most added delay | The top 5 % of stations add more than 50 % of the delay (steps of 60 s or more) | **refuted**: 45 % |
| H5. The 80 % intervals cover 78 to 82 % off-peak, less at peak and in disruption | Coverage off-peak; paired *t*-test on weekly differences, Holm over 2 | **refuted**: in range at one stop only; not lower at peak (*p* = 0.27 to 0.72); lower in disruption by 2 to 8 points (*p* < 10⁻⁵) |
| H6. The graph network does not beat "LightGBM + neighbours"; the neighbour information clearly improves both | N1 vs G1 + nb; G1 + nb vs G1; N1 vs R1 | **refuted**: the first part holds, but the neighbours clearly improve the GRU only at one stop, and LightGBM nowhere |

A line is "in disruption" if, in the 60 minutes before the forecast, its `REAL` arrivals were at least 3 min late on average, with 5 arrivals or more. Peak: Monday to Friday, departure from *k* in [6 h, 9 h) or [16 h, 19 h).

The pilot month had been seen before the thresholds of H3 and H4 were fixed; they follow the original wording of the hypotheses. On the day of the freeze, before any result, the grid was reduced to fit the time available (2 training weeks instead of 8), then the epoch limit of the neural networks was raised from 10 to 20.

### Where delay starts (H3, H4)

![Share of the terminus delay present at the origin, by month](figures/grid-h3-by-month.png)

The share is stable, from 45.9 % (February) to 50.5 % (July). For 34 % of these 240,676 trips, at least half of the final delay is present at the origin.

Delay added at a station is the departure delay at the origin, for the origin, plus the change in delay from one departure to the next (to the arrival, at the terminus), for the station reached. Counting dwell and running time apart would credit stops with delay that the next running time absorbs, an artefact of timetables rounded to the minute.

![Where delay is added](figures/grid-station-map.png)

| Station | Hours added | Seconds per passage |
|---|---|---|
| Zürich HB | 3,140 | 14 |
| Zürich Hardbrücke | 2,897 | 40 |
| Basel SBB | 2,239 | 30 |
| Bern | 1,997 | 12 |
| Olten | 1,645 | 20 |
| Lausanne | 1,396 | 20 |
| Schaffhausen | 1,388 | 24 |
| Genève | 1,368 | 25 |
| Luzern | 1,258 | 15 |
| Zürich Wiedikon | 1,235 | 53 |

The large hubs add the most in total, but little per train. Per passage, the highest values among stations with at least 20,000 passages are small stations (Seon Nord 98 s, Au SG 84 s, St. Katharinental 74 s). These figures say where delay **appears** in the data, not what causes it: at border stations such as St. Margrethen, delay built abroad first shows at the first Swiss stop. 27 % of the added delay is already present at the origin.

## Exploratory runs

Decided after the results above were seen, so they are leads, not confirmations, and change no verdict. Same 12 test weeks and test, Holm over their own 20 comparisons.

- **The segment offset of P2 as an input** (each training week coded from the other training weeks only). It helps the GRU at one stop (14.0 s against 17.0 s, −18 %, 12/12 weeks), but the GRU stays 11 to 34 % behind LightGBM, and behind persistence at one stop. LightGBM gains nothing (−0.3 to +1.2 %): it already finds the offset from the stop categories. Why the GRU stays behind is not known.
- **A linear model** on the same numeric features plus the segment offset does about as well as persistence (+3.6 % at one stop, −0.4 to −3.2 % further). LightGBM beats it by 17 to 18 % at every horizon: its gain comes from interactions between features.
- **Conformal correction of the LightGBM intervals**, with a margin set on the validation week (coverage described, not tested):

| Horizon | Raw, off-peak / disruption | One margin | One margin per group |
|---|---|---|---|
| 1 stop | 78.5 / 76.4 % | 80.9 / 78.0 % | 80.8 / 80.8 % |
| 3 stops | 77.4 / 71.2 % | 80.8 / 73.6 % | 80.7 / 80.4 % |
| 5 stops | 77.4 / 69.4 % | 81.0 / 71.7 % | 80.8 / 79.7 % |
| terminus | 77.8 / 71.7 % | 81.1 / 74.0 % | 81.0 / 80.0 % |

With one margin per group, off-peak intervals widen by 0 to 5 s, and intervals in disruption by 2 to 36 s.

## Limitations

- **Short training window.** Two training weeks per fold, and LightGBM tree counts fixed from the pilot month. The neural networks had at most 20 epochs; early stopping ended training before that in 10 of 12 folds for the GRU and 11 of 12 for the graph network. Going from 10 to 20 epochs lowered the GRU's MAE by only 2 to 3 %. With more training weeks, the learned models would probably gain more over persistence; this is assumed, not measured.
- **One setting per model.** No model was tuned on the grid; the GRU and the graph network are small. H2 and H6 compare these networks, not the model families.
- **Truth.** Only `REAL` (measured) times count, as inputs and as truth. Stops without a measured time and cancelled stops are left out, so the results do not cover cancellations. Horizons count planned stops, cancelled or not, because the archive does not say when a cancellation became known.
- **Swiss stops only.** The archive holds only Swiss stops; for an international train, the "terminus" is the last Swiss station.
- **Where delay appears is not its cause.**
- **One year.** The 12 test weeks are one per month over a single year.

## Install and test

    uv sync
    uv run pytest

Python 3.12, managed with [uv](https://docs.astral.sh/uv/). Everything runs on a CPU. One month of the archive (January 2025) uses Deflate64 compression and needs [7-Zip](https://www.7-zip.org/) on the `PATH`.

The tests cover the leakage guards (every input is checked by changing what happens after the forecast instant), the delay computation (midnight, clock changes, rounded seconds) and the interval coverage.

## Reproduce

Each command resumes after an interruption; finished steps are skipped.

Download and filter one month (about 1.3 GB compressed, kept as daily parquet files in `data/`, raw files deleted). A month took 4 to 16 minutes:

    uv run python -m trains.ingest 2025-03

The evaluation needs September 2024 to October 2025. Coordinates of the stations, for the map:

    uv run python -m trains.stations 2025-03

Run the frozen grid (12 test weeks), then the tests of the hypotheses and the scores by delay band. The grid took 22 hours of computation on an 8-core laptop (graph network 8.1 h, LightGBM 6.5 h, LightGBM + neighbours 5.8 h, GRU 1.3 h, the rest 0.3 h); the analysis takes about 4 minutes:

    uv run python -m trains.grid
    uv run python -m trains.analysis
    uv run python -m trains.strata grid

Where delays start (H3 and H4), from one propagation summary per month (1 to 2 minutes each):

    uv run python -m trains.propagation 2025-03
    uv run python -m trains.h34 2024-11 2025-10

Exploratory runs (8.1 hours), then their analysis:

    uv run python -m trains.explore
    uv run python -m trains.explore --analyse

Figures, to `figures/`:

    uv run python -m trains.figures grid

The pilot month (development only) has its own commands: `trains.baselines`, `trains.markov` and `trains.gbm` with `2026-06`, `trains.gru 2026-06 --time`, `trains.gnn 2026-06 --time` and `trains.figures 2026-06`.

## Repository layout

| Module | Role |
|---|---|
| `trains/ingest.py` | Download a monthly archive and keep the train stops, one parquet file per day |
| `trains/delays.py` | Delay at each stop, in seconds, in UTC; `REAL` times only |
| `trains/stations.py` | Coordinates of each stop on its operating day |
| `trains/split.py` | Training, validation and test weeks, with the purge at each boundary |
| `trains/baselines.py` | P0, P0-arr, P1 and P2 |
| `trains/markov.py` | M1 |
| `trains/gbm.py` | G1 and G1 + nb |
| `trains/neighbors.py` | Recent delays around a station, known at the forecast instant |
| `trains/gru.py`, `trains/gnn.py` | R1 and N1, in PyTorch, written for this study |
| `trains/grid.py` | The frozen grid |
| `trains/analysis.py` | Tests of the hypotheses H1, H2, H5 and H6 |
| `trains/strata.py` | Scores by band of the delay at the forecast stop |
| `trains/propagation.py`, `trains/h34.py` | Where delays start and are added (H3, H4) |
| `trains/explore.py` | Exploratory runs |
| `trains/figures.py` | Figures |

## Data

Actual times ("Ist-Daten") of every stop of public transport in Switzerland, published daily by **opentransportdata.swiss**, free to use with attribution. Planned times are given to the minute, actual times to the second. The data are downloaded at run time and not stored or republished here.

## Licence

Code under the MIT licence (see `LICENSE`). Data: opentransportdata.swiss.
