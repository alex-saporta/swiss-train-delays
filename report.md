# Forecasting and tracing train delays in Switzerland

*Draft, 11 November 2026.*

**In short.** Over 12 test weeks, LightGBM forecasts the delay at the next stops 16 to 19 % better
than persistence (MAE), at every horizon. A GRU and a graph network beat persistence only from
3 to 5 stops ahead, and never beat LightGBM. Recent delays at neighbouring stations help a little,
mostly on disrupted lines. Half of the terminus delay is already present at the origin (48.7 %).
Delay is added in many places: the 5 % of stations that add the most produce 45 % of it.

## 1. Questions

1. A train has already served some stops, and its delay there is known. How well can its delay at the
   next stops be forecast, compared with the rule "the current delay stays as it is"?
2. Where do delays start, and how do they spread through the network?

## 2. Data

Actual times of every train stop in Switzerland, from the daily "Ist-Daten" files of
**opentransportdata.swiss**. Planned times are given to the minute and actual times to the second.
A delay is the actual minus the planned time, in seconds, computed in UTC so that it is right across
clock changes. Only actual times with status `REAL` (measured) are used, as inputs and as truth;
forecast (`PROGNOSE`), estimated and unknown times are counted, never used as measurements. A cancelled
stop never counts as a delay of zero.

Period: September 2024 to October 2025 for the evaluation (14 months, 834 MB of filtered parquet), and
June 2026 as a development month, excluded from the evaluation.

Checks made on real months, not only in unit tests:
- On the autumn clock change (26 October 2025), 1.1 % of that day's arrivals fall in the repeated hour
  and get no delay; they are counted. No false delay of ±1 hour appears around the change. The
  32 trips running through the repeated hour have planned times that go backwards and are left out.
- Two archives were irregular: November 2024 holds a stray macOS resource file, and four days of
  January 2025 use Deflate64 compression. Both are handled.

## 3. Protocol

- **Forecast instant:** the actual departure from stop *k*. Targets: the `REAL` arrival delay 1, 3 and
  5 planned stops later, and at the terminus. Horizons count planned stops, including those later
  cancelled, because the archive does not say when a cancellation became known.
- **No information after the forecast instant.** Every input is checked by a unit test that changes
  what happens later (delays, arrivals elsewhere in the network) and verifies that the forecast does
  not move.
- **Validation in time.** Weeks run Monday to Sunday by operating day. A trip is never split, and at
  each boundary trips that overlap in time are purged. Each fold trains on two weeks, validates on the
  next week and tests on the week after.
- **Test weeks:** the second complete week of each month, November 2024 to October 2025 (12 weeks),
  fixed before any result.
- **Frozen before the evaluation:** hypotheses, thresholds and tests were written down on
  10 November 2026, at the end of the pilot. The grid was then reduced the same day, before any of its
  results were seen, to fit the time available (training window of 2 weeks instead of 8). A second
  amendment, also written before any comparison was seen, raised the epoch limit of the neural
  networks from 10 to 20 and ran every model on all 12 test weeks. The pilot month had been seen before the
  thresholds of H3 and H4 were fixed; the thresholds follow the original wording of the hypotheses.
- **Comparisons:** weekly MAE differences, two-sided paired t-test, Holm correction over the 28
  comparisons of H1, H2 and H6. A model "clearly beats" another if its pooled MAE is at least 5 % lower
  and the test is significant. The sign test is reported beside it.

## 4. Models

| Code | Model |
|---|---|
| P0 / P0-arr | Persistence of the departure / arrival delay at *k* |
| P2 | Persistence plus the median training offset of the segment (line, direction, stop *k*, target) |
| P1 | Historical mean and median per line, direction, target stop and hour |
| M1 | Markov chain on 8 delay states, one matrix per line, direction and segment |
| G1 | LightGBM, mean (L2) and quantiles 0.1, 0.5, 0.9, one model per horizon, predicting the offset from the departure delay at *k* |
| G1 + nb | G1 plus 12 columns on the last 30 minutes at the stations *k* and target and their neighbours |
| R1 | GRU (64 units) over the stops already served, one model for every horizon, same 4 outputs |
| N1 | R1 plus the 12 neighbour columns plus two graph convolution layers over all stations, on 5-minute snapshots |

"Persistence" in H1 is the best of P0, P0-arr and P2 for each horizon. P2 matters: planned times are
rounded to the minute and include running margins, so the plain persistence overstates the delay at
the next stop by about half a minute on average.

## 5. Results

### 5.1 Forecasts (H1, H2, H5, H6)

12 test weeks, 3.1 to 3.3 million (forecast, target) pairs per week. MAE in seconds of the median
forecast, pooled over the 12 weeks. Persistence is P2 at every horizon.

| Horizon | P0 | P2 (persistence) | M1 | G1 | G1 + nb | R1 | N1 |
|---|---|---|---|---|---|---|---|
| 1 stop | 46.7 | 12.3 | 30.0 | 10.3 | **10.3** | 17.0 | 15.4 |
| 3 stops | 58.7 | 32.0 | 39.7 | 26.2 | **25.9** | 31.8 | 30.3 |
| 5 stops | 65.5 | 41.8 | 44.9 | 33.9 | **33.3** | 39.2 | 37.5 |
| terminus | 90.1 | 46.6 | 50.1 | 38.2 | **37.7** | 43.1 | 41.6 |

Change in MAE against the reference. A star marks a model that "clearly" beats its reference (at
least 5 % lower and significant after Holm over 28 comparisons). In brackets: the number of test
weeks, out of 12, where the model is better.

| Comparison | 1 stop | 3 stops | 5 stops | terminus |
|---|---|---|---|---|
| G1 vs persistence | −16.2 %* (12) | −18.1 %* (12) | −19.0 %* (12) | −18.0 %* (12) |
| R1 vs persistence | +38.0 % (0) | −0.8 %, n.s. (10) | −6.1 %* (11) | −7.5 %* (11) |
| N1 vs persistence | +25.1 % (0) | −5.6 %* (12) | −10.3 %* (12) | −10.7 %* (12) |
| R1 vs G1 | +64.8 % (0) | +21.2 % (0) | +15.9 % (0) | +12.8 % (0) |
| N1 vs G1 + nb | +50.3 % (0) | +16.8 % (0) | +12.5 % (0) | +10.3 % (0) |
| G1 + nb vs G1 | −0.6 % (12) | −1.2 % (12) | −1.6 % (12) | −1.2 % (12) |
| N1 vs R1 | −9.3 %* (12) | −4.8 % (12) | −4.5 % (12) | −3.4 % (12) |

All differences except "R1 vs persistence at 3 stops" are significant after Holm (largest adjusted
p = 0.022). The small gains of "G1 + nb" over G1 are significant because they hold in every week,
but stay under the 5 % threshold. The weekly differences are not normal for some comparisons that
involve R1 (Shapiro–Wilk p < 0.01); the sign test, 12/12 or 0/12 in those cases, gives the same
conclusion.

- **H1 is refuted.** Its first half is false: at one stop ahead LightGBM clearly beats persistence,
  by 16 %. Its second half holds: at 5 stops and at the terminus, both LightGBM and the GRU clearly
  beat it. The GRU and the graph network are worse than persistence at one stop.
- **H2 holds.** The GRU never beats LightGBM; it is worse at every horizon, in every week.
- **H6 is refuted.** N1 does not beat "LightGBM + neighbours", as expected. But the neighbour
  features do not clearly improve either model: they lower the MAE of LightGBM by 0.6 to 1.6 %, and the
  graph network beats the GRU by more than 5 % only at one stop. On the pairs in perturbation, described without a test,
  the neighbours help more: "G1 + nb" is 1.0 %, 2.6 %, 4.6 % and 3.2 % better than G1 (1, 3, 5 stops,
  terminus), against about 1 % overall.

**Intervals (H5).** Coverage of the LightGBM 80 % interval (q10 to q90), pooled over 12 weeks:

| Horizon | Off-peak | Peak | Perturbation |
|---|---|---|---|
| 1 stop | 78.5 % | 78.4 % | 76.4 % |
| 3 stops | 77.4 % | 77.5 % | 71.2 % |
| 5 stops | 77.4 % | 77.1 % | 69.4 % |
| terminus | 77.8 % | 77.5 % | 71.7 % |

Off-peak coverage falls in [78 %, 82 %] only at one stop; it is slightly too low further ahead.
Coverage is not lower at peak (paired t-test on 12 weeks, p = 0.27 to 0.72). It is lower in
perturbation, by 2 to 8 points (Holm-adjusted p < 10⁻⁵ at every horizon). **H5 is refuted**: the peak
hours are not harder to cover, while disrupted lines are.

**By current delay.** LightGBM is the best model in every band of the delay at the forecast stop.
Its gain over persistence is largest for trains already late: at the terminus, MAE 71 s against
124 s for trains 5 to 10 min late at the forecast stop, against 35 s and 40 s for trains on time.

**Compute.** The grid took 22.0 hours of computation on a laptop CPU (8 threads, no GPU): LightGBM
6.5 h, "LightGBM + nb" 5.8 h, graph network 8.1 h, GRU 1.3 h, Markov chain and baselines 0.3 h. The
analysis takes 4 minutes.

### 5.2 Delay already present at departure (H3)

Over November 2024 to October 2025, on the 240,676 trips whose `REAL` terminus arrival is at least
3 minutes late, **48.7 %** of the terminus delay is already there when the train leaves its origin
(sum of origin departure delays over sum of terminus delays). H3 set the threshold at 50 %: **H3 is
refuted, narrowly.** The share is stable, from 45.9 % (February) to 50.5 % (July, the only month above
50 %). For 34 % of these trips, at least half of the final delay is present at the origin.

![H3 by month](figures/grid-h3-by-month.png)

### 5.3 Where delay is added (H4)

Delay added at a station is the departure delay at the origin, for the origin, plus the change in
delay from one departure to the next (to the arrival, at the terminus), for the station reached; only
steps of 60 seconds or more count. Counting dwell and running time separately would credit stops with
delay that the next running time absorbs (an artefact of minute-rounded timetables), so the
departure-to-departure step is used.

The 5 % of stations that add the most (122 of 2,431) produce **45 %** of the added delay, against
a threshold of 50 %: **H4 is refuted.** These stations carry 22 % of train passages, so added delay
is about twice as concentrated as traffic. 27 % of the added delay is already present at the origin.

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

The large hubs add the most in total but little per train. Per passage, the highest values among
stations with at least 20,000 passages are small stations (Seon Nord 98 s, Au SG 84 s,
St. Katharinental 74 s). These figures say where delay **appears** in the data, not what causes it:
at border stations such as St. Margrethen, delay built abroad first shows at the first Swiss stop.
That small stations with high values per passage are single-track crossing points is a guess, not
checked here.

### 5.4 Exploratory runs, chosen after the results above

These runs were decided after the grid results were seen (amendment of 11 November 2026). They are
leads, not confirmations, and change no verdict above. Same 12 test weeks and test, Holm over their
own 20 comparisons.

- **Segment offset as an input** (`seg_offset`: the median training offset of the segment, the P2
  value; each training week is coded from the other training weeks only).
  - It helps the GRU at one stop: MAE 14.0 s against 17.0 s (−18 %, 12/12 weeks). Further ahead the
    gain is 2 to 5 %. The GRU stays 11 to 34 % behind LightGBM with the same input, and still worse
    than persistence at one stop (14.0 s against 12.3 s).
  - It does not help LightGBM (−0.3 to +1.2 %), which already finds the offset from the stop
    categories: the feature becomes its most used, without changing the error.
  - So the GRU's gap is not only a missing segment offset (measured); why it remains is not known.
- **A linear model** on the same numeric features plus the segment offset does about as well as
  persistence (+3.6 % at one stop, −0.4 to −3.2 % further ahead). LightGBM beats it by 17 to 18 % at
  every horizon. The gain of LightGBM thus comes from interactions between features, not from the
  features alone.
- **Conformal correction of the LightGBM intervals** (margin set on the validation week, from
  q10/q90 trained on the training weeks; coverage described, not tested):

| Horizon | Raw, off-peak / perturbation | One margin | One margin per perturbation flag |
|---|---|---|---|
| 1 stop | 78.5 / 76.4 % | 80.9 / 78.0 % | 80.8 / 80.8 % |
| 3 stops | 77.4 / 71.2 % | 80.8 / 73.6 % | 80.7 / 80.4 % |
| 5 stops | 77.4 / 69.4 % | 81.0 / 71.7 % | 80.8 / 79.7 % |
| terminus | 77.8 / 71.7 % | 81.1 / 74.0 % | 81.0 / 80.0 % |

  A separate margin for pairs in perturbation brings coverage to 80 % in both groups. Off-peak the
  intervals widen by 0 to 5 s; in perturbation by 2 to 36 s (mean width 54 to 225 s).

Compute: 8.1 hours for the 12 folds (LightGBM + segment offset 5.8 h, conformal margins 1 h, GRU
1 h, linear model 0.2 h), analysis 6 minutes.

## 6. Limits

- **Reduced grid.** Two training weeks per fold, and LightGBM tree counts taken from the pilot month.
  The neural networks had at most 20 epochs. Early stopping ended training before that limit in
  10 of 12 folds for the GRU and in 11 of 12 for the graph network. Going from 10 to 20 epochs
  lowered the GRU's MAE by only 2 to 3 % (7 weeks with both runs), far from the 13 to 65 % gap to
  LightGBM. With more training weeks, the learned models would probably gain more over persistence;
  that is assumed, not measured.
- **One hyperparameter setting per model.** No model was tuned on the grid. The GRU and the graph
  network are small and were not searched over, so H2 and H6 compare these particular networks, not
  the model families.
- **Truth.** Only `REAL` times count. Stops without a measured time, and cancelled stops, are left
  out; results do not cover cancellations.
- **Where delay appears is not its cause.** Station figures say where a delay first shows in the data.
- **One year, one country.** The 12 test weeks are one per month over a single year; an effect that
  changes from year to year would not be seen.

## 7. Reproduce

See the [README](README.md): one command installs, one command per step and per figure.

Data: opentransportdata.swiss.
