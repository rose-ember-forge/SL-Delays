# Why is my SL bus late?

**A year of Stockholm public transport (October 2025 to September 2026): 168 million departures from 8.8 million trips, rebuilt from SL's archived real-time feed.**

Two out of three bus departures leave on time, against 96% on the metro, and buses fall further behind with every stop until the last stretch of the route.
A LightGBM model that learns from a year of history makes SL's own live delay predictions **25% more accurate** (mean error 67 s instead of 89 s, 95% interval 23% to 26%), on 3.4 million real questions from February to September 2026.
SL's predictions are consistently too optimistic: on average they expect the vehicle **75 seconds earlier** than it arrives.

![Model comparison on the test months](reports/figures/model_comparison.png)

## Key findings

1. **Buses are the weak link.** 67% of bus departures are on time (between 1 minute early and 3 minutes late), 24% are 3 to 10 minutes late and 3% more than 10 minutes. The metro manages 96%, trams and light rail 90%, commuter trains 87%. Ferries are least punctual at 56%.
2. **Buses leave the terminus on time; the delay comes on the road.** At the first stop 90% of buses are on time. The mean delay then grows from 1.5 minutes to 2.6 minutes by three quarters of the way along the route, before slack built into the timetable wins some of it back on the last stretch.
3. **Weekday afternoons are the worst time to catch a bus.** At 16:00 on Tuesdays to Thursdays only about 55% of bus departures are on time, against almost 80% at 05:00. Saturday middays are worse than weekday middays.
4. **On the worst dozen short stretches, buses lose 1.5 to 4 minutes in the rush hour.** Sotingeplan to Spånga station (line 179) loses almost four minutes on a kilometre. Some stretches are slow all day, which points at the timetable; others, such as Kungsträdgården to T-Centralen, lose two minutes in the rush hour and almost nothing off-peak, which points at traffic. [Full list below](#where-buses-lose-time).
5. **Snow on the ground hurts buses; rain does not.** Each 10 cm of lying snow lowers the share of buses on time by about 6 percentage points (95% interval 4.6 to 7.2), holding weekday and month fixed. The metro, mostly underground, is unaffected. Rain makes no measurable difference. The snowy fortnight from 3 to 15 January 2026 holds all of the year's worst bus days, with only about half of departures on time.
6. **History beats the live feed.** A model that never sees SL's prediction, only the vehicle's delay, the timetable and the bus in front, is already 11% more accurate than SL. Given SL's prediction as well, it is 25% more accurate, and it wins in every month, for every mode and at every distance ahead. About three quarters of that gain comes from correcting SL's optimism; the rest from knowing which routes and situations SL gets wrong.
7. **It also raises the alarm when it should.** As a yes/no question ("will my bus be more than 3 minutes late at my stop?"), SL's predictions catch only half of the late arrivals. The corrected predictions catch 72%, and 83% of their warnings are right.

![Where buses lose time in the rush hour](reports/figures/hotspots_map.png)

<details>
<summary><b>More charts</b></summary>

![Punctuality by mode](reports/figures/punctuality_by_mode.png)
![Bus punctuality by weekday and hour](reports/figures/heatmap_weekday_hour.png)
![Delay along the route](reports/figures/delay_along_route.png)
![Daily bus punctuality and snow](reports/figures/daily_punctuality.png)
![Weather effects](reports/figures/weather_effects.png)
![Least and most punctual bus lines](reports/figures/bus_lines.png)
![Error by stops ahead](reports/figures/mae_by_horizon.png)
![Feature importance](reports/figures/feature_importance.png)

</details>

## Where buses lose time

Stretches between two consecutive stops, under 1.2 km and used by at least 2,000 trips in the year, ranked by how much further behind schedule buses fall on them on weekdays 07:00 to 09:00 and 16:00 to 18:00. Time spent standing at stops is left out, so this is time lost on the road. The numbers match the map.

| # | From | To | Lines | Rush hour (s) | Off-peak (s) | Trips |
|---:|---|---|---|---:|---:|---:|
| 1 | Sotingeplan | Spånga station | 179 | 228 | 155 | 7,133 |
| 2 | Glasbruksgatan | Ersta sjukhus | 423, 449 | 162 | 147 | 5,022 |
| 3 | Barkarby station | Barkarby skola | 518, 541 | 155 | 129 | 33,018 |
| 4 | Alvik | Alviksvägen | 124 | 144 | 130 | 9,162 |
| 5 | Brommaplan | Riksbyvägen | 176, 176X, 177, 177E | 135 | 59 | 34,579 |
| 6 | Kista centrum | Norgegatan | 612 | 133 | 117 | 5,809 |
| 7 | Slussen | Londonviadukten | 474 | 122 | 116 | 29,591 |
| 8 | Kungsträdgården | T-Centralen | 191, 192, 194, 195, 65 | 122 | 6 | 2,037 |
| 9 | Liljeholmen | Trekanten | 152 | 120 | 108 | 3,732 |
| 10 | Södra Långgatan | Solna stadshus | 508, 67 | 111 | 32 | 2,209 |
| 11 | Helgestavägen | Bäckahagens skola | 161 | 106 | 113 | 3,338 |
| 12 | Liljeholmen | Sjövikstorget | 134 | 98 | 95 | 27,323 |

A stretch that loses time at all hours most likely has too little time in the timetable. One that loses much more in the rush hour than off-peak is held up by traffic, and is where a bus lane or signal priority would help most.

## Predicting delays: can history improve SL's live predictions?

SL's real-time feed predicts, for every running vehicle, when it will reach each stop still ahead. Journey planners and the countdown signs at stops show those predictions.

**The question.** A vehicle is between two stops: it has left stop *k* and not yet left stop *k+1*. How late will it be at a stop *j* further along, up to 30 stops ahead?

**Live questions.** On every fifth day I kept SL's predictions from the archived feed: every five minutes, for a fifth of the running trips, the last stop left, the delay there, and SL's predicted delay at every stop ahead. Later in the year the actual delay at each of those stops is known. That gives 3.4 million questions in the test months, answered by SL at the time, with the true answer.

**Models**, all scored on the same questions:

| Predictor | What it knows | Test MAE (s) | 95% CI | vs SL |
|---|---|---:|---:|---:|
| Timetable | Nothing: assumes the vehicle is on time | 169.3 | 162.7 to 176.9 | 91% worse |
| Persistence | The vehicle keeps the delay it had at the last stop | 100.1 | 97.9 to 102.7 | 13% worse |
| SL live prediction | SL's own system, with GPS positions | 88.8 | 86.3 to 91.8 | |
| SL, bias-corrected | SL's prediction plus its typical error for that many stops ahead | 72.3 | 70.1 to 74.8 | 19% better |
| History only (LightGBM) | The vehicle's delay and its trend, how overdue it is at the next stop, the timetable ahead, route, time of day, and the previous vehicle on the route | 78.9 | 75.9 to 83.0 | 11% better |
| **SL + history (LightGBM)** | **All of the above plus SL's prediction; it learns to correct SL's error** | **67.1** | **65.4 to 68.9** | **25% better** |

**Where the gain comes from.**

- **SL is too optimistic.** Its predictions are on average 75 s earlier than the vehicle arrives (median 46 s), from 40 s for the next two stops to 125 s at 21 to 30 stops ahead. SL appears to assume a late vehicle will catch up on the timetable faster than it does. Shifting SL's predictions by their typical error for that many stops ahead already makes them 19% more accurate, about 76% of the model's gain. The rest comes from knowing which routes, times and situations SL gets wrong, and the full model is significantly better than the simple fix (Diebold-Mariano p < 0.001).
- **The bus in front.** The delay the previous vehicle on the same route gained between the two stops is one of the strongest inputs. Leaving it out costs 8 s of accuracy in the history-only model on the validation month.
- **Weather adds nothing** once the model knows current delays (135.0 s without it against 136.0 s with it on the validation month), so the final models leave it out. Snow slows buses, but by the time a question is asked that is already in the vehicle's delay.

![Error by stops ahead](reports/figures/mae_by_horizon.png)

**Is the improvement real?** All in [`evaluation.py`](src/sldelays/evaluation.py):

- **Bootstrap confidence intervals** resample whole test days, since questions on the same day share traffic and weather. Test days are five days apart.
- **Diebold-Mariano tests** on daily mean absolute errors: SL + history is more accurate than SL on 85 of the 88 test days (p < 0.001), and the ranking in the table holds for every pair of predictors with p < 0.001.
- **Breakdown** by month, mode, hour and distance ahead: SL + history beats every other predictor in every one ([`mae_by_month.csv`](data/processed/mae_by_month.csv), [`mae_by_mode.csv`](data/processed/mae_by_mode.csv), [`mae_by_horizon.csv`](data/processed/mae_by_horizon.csv)).

| Late warning (more than 3 min late at the stop) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Persistence | 76% | 56% | 0.64 |
| History only | 86% | 61% | 0.71 |
| SL live prediction | 96% | 50% | 0.65 |
| SL, bias-corrected | 86% | 68% | 0.76 |
| SL + history | 83% | 72% | 0.77 |

### The setup: no peeking

- **Walk-forward.** For each test month from February to September 2026, both models are retrained on everything before the month starts. The history-only model learns from a 4% sample of all observed trips since October 2025; the correction model from the live questions of the earlier days with SL predictions kept.
- **Validation, then test.** The feature set and settings were chosen on January 2026 (trained on October to December) and fixed before the test months were run. The validation table is in [`validation.csv`](data/processed/validation.csv).
- **Only what was known at the time.** Every feature is computed from stops the vehicle had already left and vehicles that had already passed. [`tests/test_features.py`](tests/test_features.py) adds 1,000 seconds to the trip's later stops, and adds a vehicle that passes only after the question is asked, and checks that no feature moves.
- **Training questions mimic live ones.** In the observed questions the moment is drawn at random between leaving stop *k* and leaving stop *k+1*, as in the live feed.

## How the data was built

SL publishes a GTFS-Realtime feed of every running vehicle about every 14 seconds. Trafiklab's [KoDa](https://www.trafiklab.se/api/our-apis/koda/) archive keeps every snapshot since 2020: about 250 files an hour, 300 MB a day once unpacked.

```
KoDa TripUpdates (7z, hourly) ─┐                                             ┌─► aggregates.sql ─► charts, dashboard
                               ├─► parse.py ──► one record per trip and stop ─┤
KoDa GTFS timetables (weekly) ─┘   ingest.py    stop_events.sql (DuckDB)      └─► features.py ─► model.py ─► evaluation.py
Open-Meteo weather ────────────────────────────────────────────────────────────► drivers.py
```

1. **Download** ([`koda.py`](src/sldelays/koda.py), [`ingest.py`](src/sldelays/ingest.py)). TripUpdates for every hour from 04:00 to midnight on every day KoDa has (339 of 365; some days and hours are missing from the archive), with at most three downloads at a time as Trafiklab asks, and the timetable once a week.
2. **From snapshots to stop events** ([`parse.py`](src/sldelays/parse.py)). Each snapshot lists, for every trip, the stops of roughly the last ten minutes with the time the vehicle actually left, and predictions for the stops ahead. A stop is recorded from the last snapshot in which it still appears with a time in the past, the most settled record of when the vehicle left. Stops a trip never reached are not recorded, so predictions never pose as observations.
3. **SQL** ([`sql/stop_events.sql`](sql/stop_events.sql), [`sql/aggregates.sql`](sql/aggregates.sql)). DuckDB joins the stop events to the timetables (routes, modes, stop names and positions), derives the scheduled time and the delay a passenger feels (departure, or arrival at the last stop), drops demand-responsive and rail-replacement buses, and builds every summary.
4. **Weather** ([`drivers.py`](src/sldelays/drivers.py)). A regression of daily punctuality on weather from [Open-Meteo](https://open-meteo.com/), with weekday and month fixed effects and robust (HC3) standard errors.
5. **Model** ([`features.py`](src/sldelays/features.py), [`model.py`](src/sldelays/model.py), [`evaluation.py`](src/sldelays/evaluation.py)) as described above.
6. **Analysis** in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb), which reads only the small processed files.

## Streamlit dashboard

A map of every stretch coloured by time lost (switch between rush hour, off-peak and weekends), punctuality by weekday and hour for each mode, every line, the weather effects and the model results.

```bash
streamlit run app/streamlit_app.py
```

## Limitations

- **What the feed says happened.** Delays are SL's own records of when vehicles left stops. Arrival at the last stop is often logged late, when the driver signs off, so the hotspot ranking leaves last stops out.
- **Cancellations are under-reported.** Under 0.2% of trips are flagged as cancelled in the feed, far fewer than travellers experience, so this project does not analyse them.
- **Gaps in the archive.** KoDa is missing 26 days and some hours of others; days with under 18 of the 20 hours are left out of the daily analysis.
- **One snowy spell.** Most of the snow-depth effect comes from the first half of January 2026, so its size is indicative.
- **The comparison is not entirely fair to SL.** SL's system works from the vehicle's GPS position between stops; the models only know the last stop left. On the other hand the models see a year of history, which a real-time system could also use.
- **On-time window.** SL reports punctuality at selected timing points with its own windows; this project uses every stop and a window of 1 minute early to 3 minutes late, so the numbers are not directly comparable with SL's published figures.

## Run it yourself

Requires Python 3.11 or newer and a free Trafiklab account.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The processed summaries are in the repo, so the dashboard, notebook and charts work straight away. To rebuild everything, add a KoDa API key from [Trafiklab](https://www.trafiklab.se/) to a `.env` file (`KODA_API_KEY=...`), then run the steps below. The download is about 35 GB over several hours, but each day is reduced to a small Parquet file and the raw archives are deleted as it goes.

```bash
export PYTHONPATH=src                     # Windows PowerShell: $env:PYTHONPATH="src"
python -m sldelays.ingest --static-only   # weekly timetables
python -m sldelays.ingest --skip-static   # real-time data, weather
python -m sldelays.build                  # DuckDB stop events and summaries
python -m sldelays.drivers                # weather regression
python -m sldelays.model --validation     # feature choices on January 2026
python -m sldelays.model                  # monthly test, February to September 2026
python -m sldelays.evaluation             # scores, confidence intervals, significance
python -m sldelays.figures                # redraw the charts
pytest
```

## Project structure

```
├── app/streamlit_app.py      interactive dashboard
├── data/processed/           summaries, weather effects, model scores (small files only)
├── notebooks/analysis.ipynb  walkthrough of the analysis
├── reports/figures/          charts used in this README
├── sql/                      DuckDB queries: stop events and summaries
├── src/sldelays/             koda, ingest, parse, build, drivers, features, model, evaluation, figures
└── tests/                    parser, no-leakage, evaluation and dashboard tests
```

## Sammanfattning på svenska

Projektet bygger om ett helt år av SL:s realtidsdata (oktober 2025 till september 2026) från Trafiklabs arkiv KoDa: 168 miljoner avgångar från 8,8 miljoner turer. Två av tre bussavgångar går i tid (högst 1 minut tidig och 3 minuter sen), mot 96 % för tunnelbanan. Bussarna går i tid från ändhållplatsen men tappar tid längs vägen, mest på vardagseftermiddagar och på ett tiotal korta sträckor som kartan visar. Snö på marken sänker bussarnas punktlighet med cirka 6 procentenheter per 10 cm, medan regn inte märks. En LightGBM-modell som lär sig av ett års historik gör SL:s egna realtidsprognoser 25 % träffsäkrare (67 i stället för 89 sekunders medelfel), eftersom SL:s prognoser i genomsnitt räknar med att fordonet kommer 75 sekunder tidigare än det gör.

## Data and licence

Real-time and timetable data: SL via [Trafiklab](https://www.trafiklab.se/) (KoDa), CC0. Weather: [Open-Meteo](https://open-meteo.com/en/license), CC BY 4.0. Map tiles: Esri, HERE, Garmin, © OpenStreetMap contributors. Code: MIT licence.
