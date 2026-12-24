from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, roc_curve, precision_recall_curve
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.impute")

# 1. Load data
data_path = Path(r"C:\Users\hp\machine_learning\Day5\Task1\hr_attrition.csv.csv")
df = pd.read_csv(data_path)

# Clean target
y_raw = df["Attrition"].astype(str).str.strip().map({"Yes": 1, "No": 0})
valid_mask = y_raw.notna()
df = df.loc[valid_mask].copy()
y = y_raw.loc[valid_mask].astype(int)

# Drop constant / ID columns if present
drop_cols = ["Attrition", "EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

# 2. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Simple feature engineering (safe numeric conversion)
sat_cols = [
    c for c in [
        "EnvironmentSatisfaction", "JobSatisfaction",
        "RelationshipSatisfaction", "WorkLifeBalance",
    ]
    if c in X_train.columns
]

for d in (X_train, X_test):
    if "YearsAtCompany" in d.columns and "MonthlyIncome" in d.columns:
        years = pd.to_numeric(d["YearsAtCompany"], errors="coerce").fillna(0)
        income = pd.to_numeric(d["MonthlyIncome"], errors="coerce").fillna(0)
        d["income_per_yr"] = income / (years + 1)
        d["tenure_group"] = pd.cut(
            years, bins=[-1, 2, 5, 10, 50], labels=["0-2", "3-5", "6-10", "10+"]
        ).astype(str)
    if sat_cols:
        d["sat_mean"] = d[sat_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    if "OverTime" in d.columns:
        d["overtime_flag"] = (d["OverTime"].astype(str).str.strip() == "Yes").astype(int)

# Separate numeric vs categorical safely (only columns with >=1 non-null in train)
num_cols = [
    c for c in X_train.select_dtypes(include=[np.number]).columns
    if X_train[c].notna().any()
]
cat_cols = [
    c for c in X_train.columns
    if c not in num_cols and X_train[c].notna().any()
]

# Force categorical columns to string so OneHotEncoder never chokes on mixed types
for c in cat_cols:
    X_train[c] = X_train[c].fillna("Missing").astype(str)
    X_test[c] = X_test[c].fillna("Missing").astype(str)

X_train = X_train[num_cols + cat_cols].copy()
X_test = X_test[num_cols + cat_cols].copy()

# 4. Preprocessor
prep = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# Handle imbalance for XGBoost
pos_count = int((y_train == 1).sum())
neg_count = int((y_train == 0).sum())
scale_pos_weight = neg_count / max(pos_count, 1)

# 5. Pipelines
lr_pipe = Pipeline([
    ("prep", prep),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
])
rf_pipe = Pipeline([
    ("prep", prep),
    ("model", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
])
xgb_pipe = Pipeline([
    ("prep", prep),
    ("model", XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )),
])

# Tune best 2 models with RandomizedSearchCV (roc_auc)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_search = RandomizedSearchCV(
    lr_pipe,
    param_distributions={"model__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]},
    n_iter=6, scoring="roc_auc", cv=cv, random_state=42, n_jobs=-1,
)
rf_search = RandomizedSearchCV(
    rf_pipe,
    param_distributions={
        "model__n_estimators": [150, 250],
        "model__max_depth": [5, 8, 12, None],
        "model__min_samples_leaf": [1, 2, 4],
    },
    n_iter=6, scoring="roc_auc", cv=cv, random_state=42, n_jobs=-1,
)

lr_search.fit(X_train, y_train)
rf_search.fit(X_train, y_train)
xgb_pipe.fit(X_train, y_train)

models = {
    "Logistic Regression (Tuned)": lr_search.best_estimator_,
    "Random Forest (Tuned)": rf_search.best_estimator_,
    "XGBoost": xgb_pipe,
}

# 6. Comparison table + single ROC chart
out_dir = Path(r"C:\Users\hp\machine_learning\Day5\Task3")
out_dir.mkdir(parents=True, exist_ok=True)

rows = []
plt.figure(figsize=(7, 5))

for name, pipe in models.items():
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y_test, probs)
    f1 = f1_score(y_test, preds)
    rows.append({"Model": name, "ROC-AUC": round(auc, 4), "F1@0.5": round(f1, 4)})
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} ({auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Comparison (All 3 Models)")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "roc_comparison.png", dpi=150)
plt.close()

comp_df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
comp_df.to_csv(out_dir / "model_comparison.csv", index=False)
print("\n--- Model Comparison ---")
print(comp_df.to_string(index=False))

# 7. Threshold for ~75% recall on best model
best_name = comp_df.iloc[0]["Model"]
best_model = models[best_name]
best_probs = best_model.predict_proba(X_test)[:, 1]

prec, rec, thr = precision_recall_curve(y_test, best_probs)
idx = np.where(rec[:-1] >= 0.75)[0]
best_thr = float(thr[idx[-1]]) if len(idx) else 0.5
thr_preds = (best_probs >= best_thr).astype(int)
actual_recall = float((thr_preds[y_test == 1] == 1).mean())

print(f"\nBest Model: {best_name}")
print(f"Threshold: {best_thr:.3f} | Recall: {actual_recall:.3f}")

# 8. Feature importance of best model
feat_names = best_model.named_steps["prep"].get_feature_names_out()
clf = best_model.named_steps["model"]
imp = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])

top10 = pd.Series(imp, index=feat_names).sort_values(ascending=False).head(10)
print("\n--- Top 5 Features ---")
print(top10.head(5).to_string())

plt.figure(figsize=(8, 4.5))
top10.iloc[::-1].plot(kind="barh")
plt.title(f"Top 10 Feature Importances - {best_name}")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(out_dir / "feature_importance.png", dpi=150)
plt.close()

# Save final test predictions for Task 2 report
pred_df = pd.DataFrame({
    "actual": y_test.values,
    "prob_churn": best_probs,
    "pred_at_threshold": thr_preds,
})
pred_df.to_csv(out_dir / "final_predictions.csv", index=False)
print("\nSaved in:", out_dir.resolve())


# ---- Visualise feature importances of the best model and explain the top 5 in business terms
# Tuned Logistic Regression gave the best result (0.8398 ROC-AUC, 0.5574 F1), better than Random Forest (0.7835) and XGBoost (0.7803). With a 0.466 threshold, it catches 76.6% of employees who might leave.
# Top 5 Reasons Employees Leave:
# Low Environment Satisfaction: Unhappy with the workplace or team culture.
# Low Job Involvement: Not feeling connected or interested in the work.
# Junior Job Level: Early-career staff looking for better pay or growth.
# Overtime: Too many extra hours causing stress and burnout.
# Frequent Travel: Traveling often hurts work-life balance.


