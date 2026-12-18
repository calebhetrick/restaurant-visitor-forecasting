# Restaurant Visitor Forecasting

**M.S. Data Analytics capstone (DATA 690), University of Maryland Global Campus**

Forecasting how many guests each of 829 Japanese restaurants will see each day, so managers can staff and prep with confidence. Built on the Kaggle *Recruit Restaurant Visitor Forecasting* data, enriched with daily weather from 1,663 Japan Meteorological Agency stations.

![Average visitors per restaurant over time](reports/figures/fig1_trend_per_restaurant.png)

## Results

Every model was scored against a realistic benchmark (each restaurant's same-weekday median) on leak-safe, chronological validation windows.

**Version 1 (2017 holdout block):**

| Model | RMSLE | MAE (guests) | Days within staffing tolerance* | Days under-forecast |
|---|---|---|---|---|
| Benchmark (same-weekday median) | 0.554 | 7.67 | 56.6% | 25.0% |
| **LightGBM** | **0.514** | **7.44** | 55.8% | 28.6% |
| Random forest | 0.517 | 7.56 | 55.1% | 30.4% |
| Neural network (MLP) | 0.517 | 7.45 | 55.5% | 28.5% |

\*Within 20% of actual guests or 5 guests, whichever is larger.

LightGBM cut RMSLE 7.3% versus the benchmark and became the champion.

**Version 2:** a "ladder" in which each change had to earn its place across four validation windows before being kept:

| Rung | Avg. window RMSLE | MAE | Within tolerance |
|---|---|---|---|
| Benchmark | 0.573 | 7.74 | 54.3% |
| R0: v1 features + weekly forecasts | 0.534 | 7.46 | 54.4% |
| R1: + rolling weekday features | 0.531 | 7.39 | 54.9% |
| **R2: + holiday-adjusted weekday** | **0.528** | **7.33** | **55.2%** |
| R3: + bookings known at forecast time | 0.528 | 7.33 | 55.3% |
| R4: + capped extreme days | 0.528 | 7.35 | 55.1% |
| R5: + busy-day correction | 0.531 | 7.23 | 55.4% |

R2 was the simplest rung at the best error, so it became the final model and produced the Kaggle submission.

## What the data showed

| | |
|---|---|
| ![](reports/figures/fig3_holiday_effect.png) | ![](reports/figures/fig5_weather_effect.png) |
| A weekday public holiday is nearly as busy as a weekend day. | Weather matters less than the calendar: heavy rain trims about 7% of guests. |

## Approach

1. **Data preparation** (`01_data_prep.ipynb`): clean seven Recruit files, combine reservations from two booking systems, and match every restaurant to its nearest weather station with a vectorized haversine distance.
2. **Visual analysis** (`02_visualizations.ipynb`): trends, genre-by-weekday patterns, holidays, reservations and weather.
3. **Modeling v1** (`03_modeling.ipynb`): leak-safe 39-day blocks in which history features use only data from before each block. Reservations count only if booked at least a week ahead, as they would be at forecast time. LightGBM, random forest and an MLP are tuned across three chronological windows, then scored once on a holdout. Includes SHAP, segment analysis, a reservation ablation and rainy vs. dry day checks.
4. **Modeling v2** (`04_modeling_v2.ipynb`): simulated weekly forecasts, the improvement ladder above, and final fits for Kaggle.

Metrics were chosen for the business problem: RMSLE (the competition metric), MAE in guests, and a staffing-accuracy band that separates costly under-forecasts (short-staffed) from over-forecasts (wasted labor and food).

## Repository layout

```
notebooks/        The four notebooks, in order
reports/          Model comparison table and figures
```

## Running it

1. Download the competition files from Kaggle's *Recruit Restaurant Visitor Forecasting* page into `data/raw/recruit/`, and the companion weather dataset into `data/raw/weather/`. The data isn't redistributed here.
2. `pip install pandas numpy matplotlib seaborn scikit-learn lightgbm shap`
3. Run the notebooks in order from the `notebooks/` folder.

## Author

Caleb Hetrick · M.S. Data Analytics (AI & Machine Learning), University of Maryland Global Campus. I manage a restaurant, which is why this problem mattered to me: a good forecast is the difference between a calm Friday and a short-staffed one.
