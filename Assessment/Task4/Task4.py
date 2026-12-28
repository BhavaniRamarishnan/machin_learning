from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def load_data():
    out_dir = Path("Assessment/Task4")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fallback synthetic dataset matching Task 3 style (with slight class imbalance)
    X_clf, y_clf = make_classification(
        n_samples=1500,
        n_features=12,
        n_informative=7,
        n_redundant=2,
        weights=[0.82, 0.18],
        random_state=42,
    )
    clf_cols = [f"f{i}" for i in range(X_clf.shape[1])]
    df_clf = pd.DataFrame(X_clf, columns=clf_cols)
    df_clf["cat_seg"] = np.where(df_clf["f0"] > 0, "A", "B")

    X_reg, y_reg = make_regression(
        n_samples=1500,
        n_features=10,
        n_informative=6,
        noise=18.0,
        random_state=42,
    )
    reg_cols = [f"r{i}" for i in range(X_reg.shape[1])]
    df_reg = pd.DataFrame(X_reg, columns=reg_cols)
    df_reg["loan_amount"] = y_reg + 5000.0

    return out_dir, df_clf, clf_cols, df_reg, reg_cols


def build_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def main():
    out_dir, df_clf, num_cols, df_reg, reg_cols = load_data()
    cat_cols = ["cat_seg"]

    X = df_clf[num_cols + cat_cols]
    y = df_clf["f0"].gt(0).astype(int) if False else None
    # Recreate binary target cleanly with imbalance
    rng = np.random.default_rng(42)
    logits = 1.2 * df_clf["f0"] - 0.8 * df_clf["f1"] + 0.6 * df_clf["f2"] - 1.3
    probs_true = 1 / (1 + np.exp(-logits))
    y = (rng.random(len(df_clf)) < probs_true).astype(int)

    # 3-way split: train / val / test (60 / 20 / 20) so final test is touched only once
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )

    prep = build_preprocessor(num_cols, cat_cols)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            eval_metric="logloss",
            random_state=42,
        )

    print("=== Classification Metrics (Validation Set) ===")
    print("Model | Accuracy | Precision | Recall | F1 | ROC-AUC")
    fitted = {}
    roc_candidates = []

    for name, clf in models.items():
        pipe = Pipeline([("prep", prep), ("model", clf)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        y_pred = pipe.predict(X_val)
        y_prob = pipe.predict_proba(X_val)[:, 1]

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        auc = roc_auc_score(y_val, y_prob)

        print(f"{name} | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f}")
        print(f"Confusion Matrix ({name}):\n{confusion_matrix(y_val, y_pred)}\n")

        if name != "DecisionTree":
            roc_candidates.append((name, y_prob, auc))

    print(
        "Imbalance note: When classes are imbalanced, predicting the majority class "
        "can give high accuracy while missing minority positives (low recall/F1)."
    )

    # Plot ROC curves of 3 models in one chart with AUC
    plt.figure(figsize=(7, 5))
    for name, y_prob, auc in roc_candidates[:3]:
        fpr, tpr, _ = roc_curve(y_val, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (Validation Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = out_dir / "task4_roc_curves.png"
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"\nSaved ROC plot to {roc_path}")

    # Threshold tuning for >= 75% recall on best classifier
    best_clf_name = "XGBoost" if HAS_XGB else "RandomForest"
    best_probs_val = fitted[best_clf_name].predict_proba(X_val)[:, 1]
    prec_curve, rec_curve, thresholds = precision_recall_curve(y_val, best_probs_val)

    chosen_thresh = 0.5
    chosen_prec = precision_score(y_val, (best_probs_val >= 0.5).astype(int), zero_division=0)
    chosen_rec = recall_score(y_val, (best_probs_val >= 0.5).astype(int), zero_division=0)

    for p, r, t in zip(prec_curve[:-1], rec_curve[:-1], thresholds):
        if r >= 0.75:
            chosen_thresh = float(t)
            chosen_prec = float(p)
            chosen_rec = float(r)
            break

    print(
        f"\nThreshold tuning ({best_clf_name}): threshold={chosen_thresh:.4f}, "
        f"recall={chosen_rec:.4f}, precision={chosen_prec:.4f}"
    )

    # GridSearchCV on RandomForest (3 parameters)
    rf_pipe = Pipeline(
        [("prep", prep), ("model", RandomForestClassifier(random_state=42, n_jobs=-1))]
    )
    rf_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_split": [2, 5],
    }
    gs_rf = GridSearchCV(rf_pipe, rf_grid, cv=3, scoring="roc_auc", n_jobs=-1)
    gs_rf.fit(X_train_val, y_train_val)
    print(f"\nGridSearchCV RandomForest best score: {gs_rf.best_score_:.4f}")
    print(f"GridSearchCV RandomForest best params: {gs_rf.best_params_}")

    best_final_model = gs_rf.best_estimator_
    best_final_name = "RandomForest (GridSearchCV)"

    # RandomizedSearchCV on XGBoost (n_iter=15)
    if HAS_XGB:
        xgb_pipe = Pipeline(
            [
                ("prep", prep),
                ("model", XGBClassifier(eval_metric="logloss", random_state=42)),
            ]
        )
        xgb_dist = {
            "model__n_estimators": [100, 150, 200, 300],
            "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__subsample": [0.7, 0.85, 1.0],
        }
        rs_xgb = RandomizedSearchCV(
            xgb_pipe,
            param_distributions=xgb_dist,
            n_iter=15,
            cv=3,
            scoring="roc_auc",
            random_state=42,
            n_jobs=-1,
        )
        rs_xgb.fit(X_train_val, y_train_val)
        print(f"\nRandomizedSearchCV XGBoost best score: {rs_xgb.best_score_:.4f}")
        print(f"RandomizedSearchCV XGBoost best params: {rs_xgb.best_params_}")

        if rs_xgb.best_score_ > gs_rf.best_score_:
            best_final_model = rs_xgb.best_estimator_
            best_final_name = "XGBoost (RandomizedSearchCV)"

    # Regression metrics vs mean baseline
    X_r = df_reg[reg_cols]
    y_r = df_reg["loan_amount"]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X_r, y_r, test_size=0.2, random_state=42
    )

    mean_pred = np.full_like(yr_test, yr_train.mean(), dtype=float)
    base_mae = mean_absolute_error(yr_test, mean_pred)
    base_rmse = np.sqrt(mean_squared_error(yr_test, mean_pred))
    base_r2 = r2_score(yr_test, mean_pred)

    reg_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
        ]
    )
    reg_pipe.fit(Xr_train, yr_train)
    reg_pred = reg_pipe.predict(Xr_test)

    reg_mae = mean_absolute_error(yr_test, reg_pred)
    reg_rmse = np.sqrt(mean_squared_error(yr_test, reg_pred))
    reg_r2 = r2_score(yr_test, reg_pred)

    print("\n=== Regression vs Mean Baseline ===")
    print(f"Baseline (mean): MAE={base_mae:.2f} | RMSE={base_rmse:.2f} | R2={base_r2:.4f}")
    print(f"RF Regressor:    MAE={reg_mae:.2f} | RMSE={reg_rmse:.2f} | R2={reg_r2:.4f}")

    # Single final evaluation on test set
    test_probs = best_final_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= chosen_thresh).astype(int)
    test_auc = roc_auc_score(y_test, test_probs)
    test_f1 = f1_score(y_test, test_preds, zero_division=0)
    print(
        f"\nFinal Test Evaluation -> Best model: {best_final_name} | "
        f"ROC-AUC {test_auc:.4f} | F1 {test_f1:.4f} (at threshold {chosen_thresh:.4f})"
    )


if __name__ == "__main__":
    main()
