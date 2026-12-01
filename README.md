# Swiss train delays

A train has already served some stops, and its delay there is known. How well can its delay at the next stops be forecast, compared with the rule "the current delay stays as it is"? And where do delays start in the Swiss rail network?

Data: actual times of every train stop in Switzerland from **opentransportdata.swiss**, November 2024 to October 2025. Only measured (`REAL`) times are used. The forecast is made at the actual departure from a stop, for the arrival 1, 3 and 5 stops later and at the terminus.

## Results

Hypotheses and tests were frozen before the evaluation. All forecast comparisons use 12 test weeks (one per month), a paired *t*-test on weekly MAE differences, and the Holm correction over 28 comparisons. "Clearly better" means at least 5 % lower MAE and significant.

- **LightGBM beats persistence clearly at every horizon, by 16 to 19 %**, in all 12 weeks, including one stop ahead.
- **A GRU and a graph network never beat LightGBM.** They are worse than persistence one stop ahead.
- **Recent delays at neighbouring stations help little** (under 2 % for LightGBM), a bit more on disrupted lines.
- **About half of the terminus delay is already there at the origin** (48.7 %).
- **Delay is added in many places:** the 5 % of stations that add the most produce 45 % of it.
- **The 80 % intervals of LightGBM cover 77 to 79 %**, and only 69 to 76 % on disrupted lines.

MAE in seconds, pooled over the 12 test weeks:

| Horizon | Persistence | Markov chain | LightGBM | LightGBM + neighbours | GRU | Graph network |
|---|---|---|---|---|---|---|
| 1 stop | 12.3 | 30.0 | 10.3 | **10.3** | 17.0 | 15.4 |
| 3 stops | 32.0 | 39.7 | 26.2 | **25.9** | 31.8 | 30.3 |
| 5 stops | 41.8 | 44.9 | 33.9 | **33.3** | 39.2 | 37.5 |
| terminus | 46.6 | 50.1 | 38.2 | **37.7** | 43.1 | 41.6 |

Persistence is the current delay plus the usual change over the segment, learned on the training weeks; the plain "current delay" rule does much worse (46.7 s one stop ahead), because timetables are rounded to the minute.

| Hypothesis | Verdict |
|---|---|
| H1. Nothing clearly beats persistence one stop ahead; LightGBM and the GRU do at 5 stops and at the terminus | **refuted**: LightGBM clearly beats it one stop ahead |
| H2. The GRU does not beat LightGBM | **holds** |
| H3. At least 50 % of the terminus delay is already there at the origin (trips 3 min late or more) | **refuted**, narrowly: 48.7 % |
| H4. The top 5 % of stations add more than 50 % of the delay | **refuted**: 45 %, for 22 % of train passages |
| H5. The 80 % intervals cover 78 to 82 % off-peak, less at peak and on disrupted lines | **refuted**: not lower at peak; lower on disrupted lines |
| H6. Neighbour information clearly improves both LightGBM and the GRU; the graph network does not beat LightGBM with neighbours | **refuted**: only the GRU, one stop ahead |

![Where delay is added](figures/grid-station-map.png)

The large hubs add the most delay in total (Zürich HB 3,140 h over the year, Zürich Hardbrücke 2,897 h, Basel SBB 2,239 h), but little per train. These figures say where delay appears in the data, not what causes it.

**Exploratory runs**, chosen after these results and so only leads: giving the GRU the usual segment change as an input closes part of its gap (−18 % one stop ahead) but not all of it; a linear model does about as well as persistence, so LightGBM's gain comes from interactions between features; a conformal margin set separately for disrupted lines brings interval coverage to 80 %.

## Limitations

- Two training weeks per fold, and one setting per model, not tuned on the grid. With more data, the learned models would probably gain more (assumed, not measured).
- Cancelled stops and stops without a measured time are left out.
- Swiss stops only; for an international train, the terminus is the last Swiss station.
- One year of data.

## Install and reproduce

    uv sync
    uv run pytest

Python 3.12 with [uv](https://docs.astral.sh/uv/), CPU only; [7-Zip](https://www.7-zip.org/) is needed for one month of the archive. Each command resumes after an interruption.

    uv run python -m trains.ingest 2025-03                 # one month, 4 to 16 min; the study needs 2024-09 to 2025-10
    uv run python -m trains.grid                           # the 12 test weeks, 22 h on an 8-core laptop
    uv run python -m trains.analysis                       # tests of H1, H2, H5, H6, 4 min
    uv run python -m trains.propagation 2025-03            # per month, 1 to 2 min
    uv run python -m trains.h34 2024-11 2025-10            # H3 and H4
    uv run python -m trains.explore                        # exploratory runs, 8 h; then --analyse
    uv run python -m trains.stations 2025-03               # station coordinates, for the map
    uv run python -m trains.figures grid

## Licence

Code under the MIT licence. Data: opentransportdata.swiss, not stored or republished here.
