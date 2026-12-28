from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RANDOM_STATE = 42
OUT_DIR = Path("Assessment/Task2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

X_arr, y = make_classification(
    n_samples=1500, n_features=6, n_informative=4, weights=[0.75, 0.25], random_state=RANDOM_STATE
)
rng = np.random.default_rng(RANDOM_STATE)

df = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(6)])
df["income"] = np.exp(rng.normal(10.5, 0.6, len(df)))
df["loan_amount"] = np.exp(rng.normal(9.6, 0.5, len(df)))
df["credit_grade"] = rng.choice(["A", "B", "C", "D"], len(df))
df["region"] = rng.choice(["North", "South", "East", "West"], len(df))
df["app_date"] = pd.date_range("2025-01-01", periods=len(df), freq="h")

dt = pd.to_datetime(df["app_date"])
df["app_month"] = dt.dt.month
df["app_day_of_week"] = dt.dt.day_of_week
df["income_to_loan"] = df["income"] / (df["loan_amount"].abs() + 1e-5)
df["log_income"] = np.log1p(df["income"].clip(lower=0))
df = df.drop(columns=["app_date"])

for col in ["f0", "income", "credit_grade", "region"]:
    df.loc[rng.choice(df.index, 25, replace=False), col] = np.nan

X_train, X_new, y_train, _ = train_test_split(df, y, test_size=3, random_state=RANDOM_STATE, stratify=y)

num_cols = ["f0", "f1", "f2", "f3", "f4", "f5", "income", "loan_amount", "app_month", "app_day_of_week", "income_to_loan", "log_income"]
ord_cols = ["credit_grade"]
nom_cols = ["region"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

knn_pipe = Pipeline([
    ("imp", KNNImputer(n_neighbors=5)),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
])
print(f"KNNImputer numeric CV accuracy: {cross_val_score(knn_pipe, X_train[num_cols], y_train, cv=cv).mean():.4f}")

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
    ("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OrdinalEncoder(categories=[["A", "B", "C", "D"]]))]), ord_cols),
    ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore"))]), nom_cols),
])

pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))])
print(f"Pipeline CV accuracy: {cross_val_score(pipe, X_train, y_train, cv=cv).mean():.2f}")

pipe.fit(X_train, y_train)
model_path = OUT_DIR / "task2_pipeline.joblib"
joblib.dump(pipe, model_path)

loaded = joblib.load(model_path)
print("Predictions for 3 new rows:", loaded.predict(X_new).tolist())
  