# NFL Game Predictor
This project aims to predict weekly NFL game outcomes (above the 50% coin-flip baseline) using comprehensive data from the 2012-2025 season and a machine learning pipeline.

## Table of Contents
1. Data Sources
2. Data Preparation
3. Features & Feature Engineering
4. Machine Learning Models
5. Results

## Data Sources
`yearly_team_stats_offense.csv`: downloaded from Kaggle [link](https://www.kaggle.com/datasets/philiphyde1/nfl-stats-1999-2022?select=yearly_team_stats_offense.csv)

## Data Preparation
Target variable 'won' is derived from the difference in the cumulative wins/losses/ties columns between consecutive games for each team & season. 

Ties (26 of 7326 games) are dropped for a clean binary target.

## Features & Feature Engineering
For every raw box-score stat (yards, TDs, third-down rate, snap %, etc.) and win rate / win%, I computed a 'last3_' feature.

The csv file already came with it's own 'avg_' / 'prev_4_avg_' / 'trend_' columns but when double checking I found that they fold the current game's own stats into the window, which would leak the outcome into its own predictors. So creating the 'last3_*' was needed to prevent leakage.

The shift(1) ensures every feature is strictly pre-game information (a team's last 3 games only). 

The first game of each team's season is dropped since there's no history yet.

## Machine Learning Models
I used the `RandomForestClassifier` tuned via `GridSearchCV` over 'n_estimators', 'max_depth', 'min_samples_leaf', 'class_weight', with `GroupKFold` on season so no season leaks across folds. 

Final evaluation uses `LeaveOneGroupOut` (season-held-out) via 'cross_val_predict' for an honest out-of-fold accuracy / ROC-AUC scores.

## Results
The model produced a ~57% out-of-fold accuracy and ~0.60 ROC-AUC scores which is modest but definitely real signal above our 50% coin-flip baseline.

These metrics are in line with how difficult game-to-game NFL win predictions are from box-score trends alone.

<img width="836" height="400" alt="Screenshot 2026-08-07 at 12 11 03 PM" src="https://github.com/user-attachments/assets/80668ee9-6cef-40a5-a618-886a76131e60" />

Top features shown below:
<img width="900" height="800" alt="Figure_1" src="https://github.com/user-attachments/assets/8bfe8594-f8dd-40de-bdfb-ad9f0b8598d9" />
