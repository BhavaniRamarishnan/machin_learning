from pathlib import Path
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
OUT_DIR = Path("Assessment/Task3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Dataset (uses Task 2 fallback structure if no CSV is present)
X_arr, y = make_classification(
    n_samples=1500,
    n_features=6,
    n_informative=4,
    weights=[0.75, 0.25],
    random_state=RANDOM_STATE,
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
df["app_dow"] = dt.dt.dayofweek
df["income_to_loan"] = df["income"] / (df["loan_amount"].abs() + 1e-5)
df["log_income"] = np.log1p(df["income"].clip(lower=0))
df = df.drop(columns=["app_date"])

for col in ["f0", "income", "credit_grade", "region"]:
    df.loc[rng.choice(df.index, 25, replace=False), col] = np.nan

target_loan = df["loan_amount"].copy()
X = df.drop(columns=["loan_amount"])

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
ord_cols = ["credit_grade"]
nom_cols = ["region"]


def make_preprocessor():
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "ord",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("enc", OrdinalEncoder(categories=[["A", "B", "C", "D"]])),
                    ]
                ),
                ord_cols,
            ),
            (
                "nom",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("enc", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                nom_cols,
            ),
        ]
    )


# 2. Four Classifiers inside Pipelines
lr_pipe = Pipeline([
    ("prep", make_preprocessor()),
    ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
])
dt_pipe = Pipeline([
    ("prep", make_preprocessor()),
    ("clf", DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE)),
])
rf_pipe = Pipeline([
    ("prep", make_preprocessor()),
    ("clf", RandomForestClassifier(n_estimators=200, oob_score=True, random_state=RANDOM_STATE)),
])

results = []
for name, pipe in [
    ("LogisticRegression", lr_pipe),
    ("DecisionTreeClassifier", dt_pipe),
    ("RandomForestClassifier", rf_pipe),
]:
    pipe.fit(X_train, y_train)
    val_acc = accuracy_score(y_val, pipe.predict(X_val))
    results.append((name, round(val_acc, 4)))
    if name == "RandomForestClassifier":
        print(f"RandomForest OOB score: {pipe.named_steps['clf'].oob_score_:.4f}")

# XGBoost with early stopping on validation set
prep_xgb = make_preprocessor()
X_train_xgb = prep_xgb.fit_transform(X_train)
X_val_xgb = prep_xgb.transform(X_val)

try:
    from xgboost import XGBClassifier

    xgb_model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss",
        early_stopping_rounds=15,
        random_state=RANDOM_STATE,
    )
    xgb_model.fit(X_train_xgb, y_train, eval_set=[(X_val_xgb, y_val)], verbose=False)
    xgb_acc = accuracy_score(y_val, xgb_model.predict(X_val_xgb))
    results.append(("XGBClassifier (early_stop)", round(xgb_acc, 4)))
    xgb_importances = xgb_model.feature_importances_
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier

    hgb = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    hgb.fit(X_train_xgb, y_train)
    xgb_acc = accuracy_score(y_val, hgb.predict(X_val_xgb))
    results.append(("HistGB (xgboost fallback)", round(xgb_acc, 4)))
    xgb_importances = None

print("\nModel | Validation score")
for model_name, score in results:
    print(f"{model_name} | {score:.4f}")

# 3. predict_proba vs predict for 5 rows (LogisticRegression)
probs = lr_pipe.predict_proba(X_val.iloc[:5])
preds = lr_pipe.predict(X_val.iloc[:5])
print("\nLogisticRegression (first 5 val rows):")
for i in range(5):
    print(f"Row {i}: proba={np.round(probs[i], 3).tolist()} -> pred={int(preds[i])}")

# 4. Top 5 features from RandomForest & XGBoost
feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
rf_imp = rf_pipe.named_steps["clf"].feature_importances_
top_rf = np.argsort(rf_imp)[::-1][:5]
print("\nTop 5 features (RandomForest):")
for idx in top_rf:
    print(f"  {feature_names[idx]}: {rf_imp[idx]:.4f}")

if xgb_importances is not None:
    xgb_names = prep_xgb.get_feature_names_out()
    top_xgb = np.argsort(xgb_importances)[::-1][:5]
    print("\nTop 5 features (XGBoost):")
    for idx in top_xgb:
        print(f"  {xgb_names[idx]}: {xgb_importances[idx]:.4f}")

# 5. LinearRegression, Ridge, Lasso for loan_amount
X_reg_train, X_reg_val, y_reg_train, y_reg_val = train_test_split(
    X, target_loan, test_size=0.2, random_state=RANDOM_STATE
)
reg_models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=10.0, random_state=RANDOM_STATE),
    "Lasso": Lasso(alpha=50.0, max_iter=5000, random_state=RANDOM_STATE),
}
print("\nRegression R2 & Coefficients:")
for name, reg in reg_models.items():
    reg_pipe = Pipeline([("prep", make_preprocessor()), ("reg", reg)])
    reg_pipe.fit(X_reg_train, y_reg_train)
    r2 = r2_score(y_reg_val, reg_pipe.predict(X_reg_val))
    coefs = reg_pipe.named_steps["reg"].coef_
    print(f"  {name}: R2={r2:.4f}, mean|coef|={np.mean(np.abs(coefs)):.2f}")
    if name == "Lasso":
        zero_count = int(np.sum(np.isclose(coefs, 0.0)))
        print(f"  Lasso zero coefficients count: {zero_count} / {len(coefs)}")

# 6. K-Means (k = 2 to 8) on 3 numeric columns + Elbow & Silhouette plot
cluster_cols = ["income", "loan_amount", "income_to_loan"]
cluster_data = StandardScaler().fit_transform(df[cluster_cols].fillna(df[cluster_cols].median()))

ks = list(range(2, 9))
inertias = []
sil_scores = []

for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(cluster_data)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(cluster_data, labels))

best_k = ks[int(np.argmax(sil_scores))]
print(f"\nK-Means silhouette scores (k=2..8): {[round(s, 3) for s in sil_scores]}")
print(f"Best k by silhouette: {best_k}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(ks, inertias, marker="o")
ax1.set_title("Elbow Curve (Inertia)")
ax1.set_xlabel("k")
ax1.set_ylabel("Inertia")

ax2.plot(ks, sil_scores, marker="s")
ax2.set_title("Silhouette Scores")
ax2.set_xlabel("k")
ax2.set_ylabel("Silhouette Score")

plt.tight_layout()
plot_path = OUT_DIR / "task3_kmeans_elbow_silhouette.png"
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"Saved plot to {plot_path}")
