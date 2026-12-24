import time
import pandas as pd
from scipy.stats import randint
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

# 1. Data & split (replace with your X, y)
X, y = make_classification(
    n_samples=2500, n_features=20, n_informative=12, n_redundant=4,
    weights=[0.85, 0.15], flip_y=0.02, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

rf = RandomForestClassifier(random_state=42, n_jobs=-1)

# 2. GridSearchCV (cv=5, scoring='f1')
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 2, 5],
}
t0 = time.perf_counter()
grid = GridSearchCV(rf, param_grid=param_grid, cv=5, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)
grid_time = time.perf_counter() - t0

# 3. RandomizedSearchCV (n_iter=20, wider range)
param_dist = {
    "n_estimators": randint(50, 400),
    "max_depth": [3, 5, 8, 12, 18, None],
    "min_samples_leaf": randint(1, 15),
}
t0 = time.perf_counter()
rand = RandomizedSearchCV(
    rf, param_distributions=param_dist, n_iter=20,
    cv=5, scoring="f1", random_state=42, n_jobs=-1
)
rand.fit(X_train, y_train)
rand_time = time.perf_counter() - t0

print(f"Grid search: best F1 {grid.best_score_:.4f} in {grid_time:.1f} s")
print(f"Randomized: best F1 {rand.best_score_:.4f} in {rand_time:.1f} s")
print("Grid best_params_:", grid.best_params_, "| best_score_:", round(grid.best_score_, 4))
print("Rand best_params_:", rand.best_params_, "| best_score_:", round(rand.best_score_, 4))

# 4. CV results as a DataFrame
cv_df = pd.DataFrame(rand.cv_results_).sort_values("rank_test_score")
cols = ["rank_test_score", "mean_test_score", "std_test_score", "params", "mean_fit_time"]
print("\nRandomizedSearchCV CV Results (Top 10):")
print(cv_df[cols].head(10).to_string(index=False))

# 5. Evaluate best Random Forest ONCE on the test set
best_rf = rand.best_estimator_ if rand.best_score_ >= grid.best_score_ else grid.best_estimator_
rf_test_pred = best_rf.predict(X_test)
print("\nBest Random Forest — Test Set Evaluation:")
print(classification_report(y_test, rf_test_pred, digits=4))


# ---- Why You Must Not Tune on the Test Set
# Tuning hyperparameters on the test set causes data leakage, letting the model memorize test quirks rather than learn general patterns.
# Your reported test score becomes optimistically biased, so it will not match real-world production performance.
# Without a clean holdout set, you lose an unbiased final check to compare models or verify whether tuning actually helped.

#  Bonus: Tune XGBoost with RandomizedSearchCV & compare
xgb = XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1)
xgb_dist = {
    "n_estimators": randint(50, 350),
    "max_depth": randint(2, 10),
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}
t0 = time.perf_counter()
xgb_search = RandomizedSearchCV(
    xgb, param_distributions=xgb_dist, n_iter=20,
    cv=5, scoring="f1", random_state=42, n_jobs=-1
)
xgb_search.fit(X_train, y_train)
xgb_time = time.perf_counter() - t0

xgb_test_pred = xgb_search.best_estimator_.predict(X_test)
comparison = pd.DataFrame([
    {
        "Model": "Random Forest (Best CV)",
        "CV_F1": round(max(grid.best_score_, rand.best_score_), 4),
        "Test_F1": round(f1_score(y_test, rf_test_pred), 4),
        "Search_Time_s": round(rand_time if rand.best_score_ >= grid.best_score_ else grid_time, 2),
    },
    {
        "Model": "XGBoost (Randomized)",
        "CV_F1": round(xgb_search.best_score_, 4),
        "Test_F1": round(f1_score(y_test, xgb_test_pred), 4),
        "Search_Time_s": round(xgb_time, 2),
    },
])
print("\nBonus Comparison:")
print(comparison.to_string(index=False))


