import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# 1. Load dataset and split (train -> train_sub + val, plus test)
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)

# 2. Compare learning rates with more trees for smaller rates
configs = [
    (0.3, 200),
    (0.1, 400),
    (0.03, 1000),
]

rows = []
models = {}

for lr, n_est in configs:
    model = XGBClassifier(
        n_estimators=n_est,
        learning_rate=lr,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    best_iter = model.best_iteration
    rows.append({
        "learning_rate": lr,
        "best_iteration": best_iter,
        "test_accuracy": round(acc, 4),
    })
    models[lr] = model
    print(f"lr={lr:<4} | best_iteration={best_iter:<3} | test_accuracy={acc:.4f}")

results_df = pd.DataFrame(rows)
print("\nSummary Table:")
print(results_df.to_string(index=False))

# 3. Print and plot feature importance (using lr=0.1 model)
best_model = models[0.1]
imp = (
    pd.Series(best_model.feature_importances_, index=feature_names)
    .sort_values(ascending=False)
)
print("\nTop 10 Feature Importances (lr=0.1):")
print(imp.head(10).to_string())

plt.figure(figsize=(8, 6))
imp.head(15).sort_values().plot(kind="barh")
plt.title("XGBoost Feature Importances (Top 15, lr=0.1)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("xgb_feature_importance.png", dpi=200)
plt.close()
print("\nSaved xgb_feature_importance.png")

#Gradient Boosting vs. Random Forest
# ---- Gradient boosting builds shallow trees sequentially, where each new tree fits the residual errors of the combined trees before it.
# Random forest grows deep trees independently in parallel on bootstrap samples and averages their votes.
# ---- Boosting lowers bias iteratively (and can overfit if unregularized or over-trained), whereas forests mainly cut variance through decorrelation.
# Consequently, boosting relies heavily on shrinkage (learning_rate) and early stopping, while forests scale mostly by adding more trees 
# (n_estimators).