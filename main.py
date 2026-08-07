import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from __funcs import create_initial_offensive_df, offensive_stats_feature_engineering, plot_top_feature_importances

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [4, 8, 12, None],
    'min_samples_leaf': [1, 5, 20],
    'class_weight': ['balanced', None],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    scoring='accuracy',
    cv=GroupKFold(n_splits=5),
    n_jobs=-1,
)

# takes 2-3 minutes to run
if __name__ == '__main__':
    df = create_initial_offensive_df('data/weekly_team_stats_offense.csv')
    offense, offensive_features = offensive_stats_feature_engineering(df)

    X = df[offensive_features]
    y = df['won']
    groups = df['season']

    grid_search.fit(X, y, groups=groups)
    best_model = RandomForestClassifier(random_state=42, n_jobs=-1, **grid_search.best_params_)

    logo = LeaveOneGroupOut()
    win_prob = cross_val_predict(best_model, X, y, groups=groups, cv=logo, method='predict_proba')[:, 1]
    preds = (win_prob >= 0.5).astype(int)

    print("Out-of-fold accuracy:", accuracy_score(y, preds))
    print("Out-of-fold ROC-AUC:", roc_auc_score(y, win_prob))
    print(classification_report(y, preds))

    # Uncomment the lines below if want to see top features
    # final_model = best_model.fit(X, y)
    # importances = pd.Series(final_model.feature_importances_, index=offensive_features).sort_values(ascending=False)
    # plot_top_feature_importances(importances, top_n=20)
