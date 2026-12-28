import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TARGET_COL = "default"  # Replace with your trainer's binary target column


def load_loan_data(csv_path: str = "loan_data.csv"):
    try:
        df = pd.read_csv(csv_path)
        y = df[TARGET_COL].astype(int)
        X = df.drop(columns=[TARGET_COL]).select_dtypes(include=[np.number]).copy()
        print(f"Loaded {csv_path} with {X.shape[0]} rows and {X.shape[1]} numeric features.")
        return X, y
    except FileNotFoundError:
        X_arr, y_arr = make_classification(
            n_samples=2500,
            n_features=12,
            n_informative=7,
            n_redundant=2,
            weights=[0.78, 0.22],
            flip_y=0.05,
            random_state=RANDOM_STATE,
        )
        cols = [f"feat_{i}" for i in range(X_arr.shape[1])]
        X = pd.DataFrame(X_arr, columns=cols)
        # Inject a few missing values so imputation is realistic
        rng = np.random.default_rng(RANDOM_STATE)
        mask = rng.random(X.shape) < 0.03
        X = X.mask(mask)
        y = pd.Series(y_arr, name=TARGET_COL)
        print("Using synthetic loan-default fallback dataset (replace with trainer CSV).")
        return X, y


def stratified_60_20_20_split(X: pd.DataFrame, y: pd.Series):
    # Step 1: Hold out 20% test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    # Step 2: Split remaining 80% into 60% train (0.75 of 0.80) and 20% val (0.25 of 0.80)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate_tree_depths(X_train, y_train, X_val, y_val):
    depths = [1, 3, 5, 10, None]
    train_scores, val_scores = [], []

    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, clf.predict(X_train))
        va_acc = accuracy_score(y_val, clf.predict(X_val))
        train_scores.append(tr_acc)
        val_scores.append(va_acc)
        print(f"Depth {str(d):4s}: train {tr_acc:.2f}  val {va_acc:.2f}")

    labels = [str(d) for d in depths]
    plt.figure(figsize=(7, 4))
    plt.plot(labels, train_scores, marker="o", label="Train Accuracy")
    plt.plot(labels, val_scores, marker="s", label="Validation Accuracy")
    plt.title("DecisionTreeClassifier Overfitting Curve")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.ylim(0.5, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("task1_overfitting.png", dpi=150)
    plt.close()
    print("Saved plot to task1_overfitting.png")


def run_cv_logistic_regression(X_train, y_train):
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"CV: {scores.mean():.2f} +/- {scores.std():.2f}")


def demonstrate_scaling_leakage(X: pd.DataFrame, y: pd.Series):
    X_num = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)

    # Leaky: fit scaler on full dataset before splitting
    X_scaled_leaky = StandardScaler().fit_transform(X_num)
    X_tr_l, X_va_l, y_tr_l, y_va_l = train_test_split(
        X_scaled_leaky, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    clf_leaky = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_l, y_tr_l)
    leaky_val_acc = accuracy_score(y_va_l, clf_leaky.predict(X_va_l))

    # Clean: split first, fit scaler only on training fold
    X_tr_c, X_va_c, y_tr_c, y_va_c = train_test_split(
        X_num, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_tr_c_s = scaler.fit_transform(X_tr_c)
    X_va_c_s = scaler.transform(X_va_c)
    clf_clean = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X_tr_c_s, y_tr_c)
    clean_val_acc = accuracy_score(y_va_c, clf_clean.predict(X_va_c_s))

    print(f"Leaky scaling val acc: {leaky_val_acc:.4f} | Clean scaling val acc: {clean_val_acc:.4f}")


if __name__ == "__main__":
    X, y = load_loan_data()
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_60_20_20_split(X, y)
    print(f"Sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)} (test held out)")

    # Impute once for the raw DecisionTree depth demo (production models use Pipeline)
    imp = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imp.fit_transform(X_train), columns=X.columns)
    X_val_imp = pd.DataFrame(imp.transform(X_val), columns=X.columns)

    evaluate_tree_depths(X_train_imp, y_train, X_val_imp, y_val)
    run_cv_logistic_regression(X_train, y_train)
    demonstrate_scaling_leakage(X, y)



# ---- Data Leakage Explanation
# Fitting StandardScaler on the full dataset before splitting leaks validation and test mean and variance into the training features. 
# Even if validation accuracy appears close to or slightly optimistic on one split, it is no longer an unbiased estimate of unseen performance. 
# Fitting the scaler only on the training set (or inside a pipeline/cross-validation fold) preserves evaluation integrity.
# Keep the held-out test set untouched until final reporting.

# ---- Problem Classification

# Spam detection: Supervised
# Customer segmentation: Unsupervised
# House price prediction: Supervised
# Anomaly detection: Unsupervised (typically; semi-supervised if trained only on normal data)

# ---- ML Workflow (7 Steps)

# Define the business objective, target variable, and evaluation metric.
# Inspect and audit the dataset (schema, missing values, duplicates, class balance).
# Split data early into train, validation, and test sets (stratified; test set locked aside).
# Preprocess and engineer features inside leakage-safe pipelines fit only on training data.
# Train baseline models and compare them using cross-validation or validation splits.
# Tune hyperparameters, evaluate stronger models, and inspect errors.
# Run one final evaluation on the held-out test set, document artifacts, and monitor drift.