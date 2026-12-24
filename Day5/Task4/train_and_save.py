from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore", category=FutureWarning)

# 1. Load data
data_path = Path(r"C:\Users\hp\machine_learning\Day5\Task1\hr_attrition.csv.csv")
df = pd.read_csv(data_path)

y_raw = df["Attrition"].astype(str).str.strip().map({"Yes": 1, "No": 0})
valid_mask = y_raw.notna()
df = df.loc[valid_mask].copy()
y = y_raw.loc[valid_mask].astype(int)

drop_cols = ["Attrition", "EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

# 2. Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Same simple feature engineering
sat_cols = [c for c in [
    "EnvironmentSatisfaction", "JobSatisfaction",
    "RelationshipSatisfaction", "WorkLifeBalance"
] if c in X_train.columns]

def add_features(d):
    d = d.copy()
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
    return d

X_train = add_features(X_train)
X_test = add_features(X_test)

num_cols = [c for c in X_train.select_dtypes(include=[np.number]).columns if X_train[c].notna().any()]
cat_cols = [c for c in X_train.columns if c not in num_cols and X_train[c].notna().any()]

for c in cat_cols:
    X_train[c] = X_train[c].fillna("Missing").astype(str)
    X_test[c] = X_test[c].fillna("Missing").astype(str)

X_train = X_train[num_cols + cat_cols].copy()
X_test = X_test[num_cols + cat_cols].copy()

# 4. Preprocessor & Best Model (Tuned Logistic Regression)
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

best_model = Pipeline([
    ("prep", prep),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
])

best_model.fit(X_train, y_train)

# 5. Evaluate ONCE on held-out test set (threshold = 0.466)
thr = 0.466
probs = best_model.predict_proba(X_test)[:, 1]
preds = (probs >= thr).astype(int)

print("Test ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
print(f"Test F1 (@{thr}):", round(f1_score(y_test, preds), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

# 6. Save model with joblib
out_dir = Path(r"C:\Users\hp\machine_learning\Day5\Task3")
out_dir.mkdir(parents=True, exist_ok=True)
joblib.dump({"model": best_model, "num_cols": num_cols, "cat_cols": cat_cols, "sat_cols": sat_cols, "threshold": thr}, out_dir / "best_model.joblib")
print("Saved model to:", (out_dir / "best_model.joblib").resolve())
