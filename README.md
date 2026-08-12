# NFL Game Predictor
This project aims to predict weekly NFL game outcomes (above the 50% coin-flip baseline) using comprehensive data from the 2012-2025 season and a machine learning pipeline.


## Table of Contents
1. [Overview](#overview)
2. [Highlights](#highlights)
3. [Data](#data)
4. [Processing](#processing)
5. [Feature Engineering](#feature-engineering)
6. [Modeling & Evaluation](#modeling--evaluation)
7. [Results](#results)
8. [Improvements](#improvements)
9. [Tech Stack](#tech-stack)
10. [Disclaimer](#disclaimer)


## Overview
NFL game outcomes are notoriously difficult to forecast; even sophisticated models rarely exceed the mid-to-high 50s in accuracy when restricted to pre-game information. This project investigates how much predictive signal exists in a team’s own recent offensive performance while enforcing strict anti-leakage practices and season-aware validation. The model is intentionally limited to lagged offensive statistics only (no opponent matching, no betting lines, no injuries). 


## Highlights
- End-to-end reproducible pipeline from raw weekly offensive team stats → lagged features → tuned Random Forest → honest season-held-out evaluation
- Explicit detection and removal of target leakage present in the source dataset’s pre-computed rolling / trend columns
- Group-aware cross-validation (`GroupKFold` + `LeaveOneGroupOut` by season) so no season ever leaks into its own evaluation
- Feature importance analysis revealing which recent offensive metrics matter most


## Data
Source: [NFL Stats 2012–2025](https://www.kaggle.com/datasets/philiphyde1/nfl-stats-1999-2022) (Philip Hyde), built on the [nflverse / nfl_data_py](https://github.com/nflverse/nfl_data_py) ecosystem.

File used: `weekly_team_stats_offense.csv` which contains per-team, per-game offensive box-score statistics plus a large set of derived rolling / trend / relative metrics for regular-season and postseason contests.


## Processing
1. Keep regular-season games only (`season_type == 'REG'`).
2. Construct binary target `won` from the change in cumulative win/loss/tie counters within each (team, season) group.
3. Drop the 26 tied games for a clean binary classification problem.
4. Sort by team → season → week so lag operations are chronological.
5. After filtering and dropping season openers (no history), the modeling set contains **6,849 team-game observations**.


## Feature Engineering

The source file ships with hundreds of pre-computed columns (`avg_`, `prev_4_avg_`, `trend_`, `z_score_`, `rel_to_avg_`, etc.). 

Careful inspection revealed that many of these windows **include the current game’s own statistics**, which would constitute target leakage.

Therefore, every feature used by the model is recomputed with an explicit lag:
- For each of ~58 raw offensive stats → `last3_<stat>` = mean of the previous 1–3 games (via `shift(1).rolling(3, min_periods=1)`)
- `last3_win_rate` = mean of the previous up-to-3 binary outcomes
- `entering_win_pct` = season win percentage entering the current week

Season openers are dropped because no prior information exists. All features are strictly **pre-game**.


## Modeling & Evaluation
**Model:** `RandomForestClassifier` (scikit-learn)

**Hyper-parameter search** (`GridSearchCV`):
- `n_estimators`: 100 / 200 / 300
- `max_depth`: 4 / 8 / 12 / None
- `min_samples_leaf`: 1 / 5 / 20
- `class_weight`: balanced / None
- Cross-validation: 5-fold `GroupKFold` on `season` (prevents any season from appearing in both train and validation folds)

**Final unbiased estimate:**  
Final evaluation uses `LeaveOneGroupOut` (one season held out at a time) via `cross_val_predict` for out-of-fold probabilities, accuracy, ROC-AUC, and full classification report.

This protocol yields an honest assessment of how the model would have performed on each historical season using only information available up to that point.


## Results
The model produced a **~57% out-of-fold accuracy** and **~0.60 ROC-AUC score** which is modest but definitely real signal above our 50% coin-flip baseline.

These metrics are in line with how difficult game-to-game NFL win predictions are from box-score trends alone.

<img width="836" height="400" alt="Screenshot 2026-08-07 at 12 11 03 PM" src="https://github.com/user-attachments/assets/80668ee9-6cef-40a5-a618-886a76131e60" />

Top features shown below:
<img width="900" height="800" alt="Figure_1" src="https://github.com/user-attachments/assets/8bfe8594-f8dd-40de-bdfb-ad9f0b8598d9" />


## Improvements
- Additional data sources: defensive stats, rest days, travel distance, weather, injury reports, coaching changes, and betting market lines (the latter serving as a strong external baseline)
- Matchup context: pair each team-game with its opponent via game_id, then add opponent lagged features, relative strength differentials, and home/away indicators
- Richer models: gradient boosting (XGBoost / LightGBM / CatBoost), probability calibration, stacking ensembles, and simple neural nets on the engineered tabular features


## Tech Stack
| Category          | Tools                                      |
|-------------------|--------------------------------------------|
| Language          | Python 3                                   |
| Data              | pandas                                     |
| Modeling          | scikit-learn (`RandomForestClassifier`, `GridSearchCV`) |
| Validation        | `GroupKFold`, `LeaveOneGroupOut`, `cross_val_predict` |
| Visualization     | seaborn, matplotlib                        |


## Disclaimer
This project is provided strictly for educational, research, and entertainment purposes only.

It is not gambling advice, financial advice, sports betting advice, or any form of professional recommendation. The model outputs, predictions, accuracy metrics, and any related analysis are experimental results based on historical data and should not be used as the basis for any real-money wagering, betting decisions, or financial activity of any kind.

This project is not affiliated with, endorsed by, or associated with the National Football League (NFL), any NFL team, or any sportsbook or gambling operator.

