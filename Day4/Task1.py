import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Create an imbalanced dataset
X, y = make_classification(
    n_samples=5000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    weights=[0.95, 0.05],
    flip_y=0.01,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Majority-class baseline model (always predicts class 0)
majority_clf = DummyClassifier(strategy="most_frequent")
majority_clf.fit(X_train, y_train)
y_pred_maj = majority_clf.predict(X_test)

print("=== Majority-Class Baseline ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred_maj):.2f}")
print(f"Precision: {precision_score(y_test, y_pred_maj, zero_division=0):.2f}")
print(f"Recall   : {recall_score(y_test, y_pred_maj, zero_division=0):.2f}")
print(f"F1       : {f1_score(y_test, y_pred_maj, zero_division=0):.2f}")

#  Standard LogisticRegression
lr_default = LogisticRegression(max_iter=1000, random_state=42)
lr_default.fit(X_train, y_train)
y_pred_lr = lr_default.predict(X_test)

print("\n=== LogisticRegression (default) ===")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr, digits=2, zero_division=0))

# LogisticRegression with class_weight='balanced'
lr_balanced = LogisticRegression(
    class_weight="balanced", max_iter=1000, random_state=42
)
lr_balanced.fit(X_train, y_train)
y_pred_bal = lr_balanced.predict(X_test)

print("=== LogisticRegression (class_weight='balanced') ===")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_bal))
print(classification_report(y_test, y_pred_bal, digits=2, zero_division=0))

# Side-by-side comparison on the minority (fraud = 1) class
print("=== Minority Class (1) Comparison ===")
for name, preds in [
    ("Majority", y_pred_maj),
    ("LogReg (default)", y_pred_lr),
    ("LogReg (balanced)", y_pred_bal),
]:
    print(
        f"{name:20s} | "
        f"Acc={accuracy_score(y_test, preds):.2f} | "
        f"Prec={precision_score(y_test, preds, zero_division=0):.2f} | "
        f"Rec={recall_score(y_test, preds, zero_division=0):.2f} | "
        f"F1={f1_score(y_test, preds, zero_division=0):.2f}"
    )


# TP, FP, FN, TN in the confusion matrix using a fraud example -----
# TP (True Positive): Actual fraud flagged as fraud. The bank blocks the transaction or alerts the user—good catch.

# FP (False Positive): Legitimate purchase flagged as fraud (false alarm). Customer friction, declined card, support calls.

# FN (False Negative): Actual fraud let through as legitimate. Direct financial loss and chargebacks—usually the costliest error in fraud.

# TN (True Negative): Legitimate purchase allowed through smoothly.