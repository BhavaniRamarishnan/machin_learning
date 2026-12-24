import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# 1. Imbalanced dataset (same 95/5 setup as Task - 1)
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

# 2. Models
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42,
    ),
}

# 3. Fit, predict probabilities, and plot ROC + PR curves
fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
model_probs = {}
summary_rows = []

for name, clf in models.items():
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    model_probs[name] = proba

    auc_val = roc_auc_score(y_test, proba)
    ap_val = average_precision_score(y_test, proba)
    default_f1 = f1_score(y_test, (proba >= 0.5).astype(int), zero_division=0)

    fpr, tpr, _ = roc_curve(y_test, proba)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, proba)

    ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_val:.3f})")
    ax_pr.plot(rec_curve, prec_curve, lw=2, label=f"{name} (AP={ap_val:.3f})")

    summary_rows.append((name, auc_val, default_f1, ap_val))

ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
ax_roc.set_title("ROC Curves (All Models)")
ax_roc.set_xlabel("False Positive Rate (FPR)")
ax_roc.set_ylabel("True Positive Rate (Recall)")
ax_roc.legend(loc="lower right")
ax_roc.grid(alpha=0.3)

baseline_pos = y_test.mean()
ax_pr.axhline(
    baseline_pos, color="k", linestyle="--", lw=1, label=f"No-Skill ({baseline_pos:.2f})"
)
ax_pr.set_title("Precision-Recall Curves")
ax_pr.set_xlabel("Recall")
ax_pr.set_ylabel("Precision")
ax_pr.legend(loc="lower left")
ax_pr.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("task2_roc_pr_curves.png", dpi=150)
#plt.show()

# 4. Submission Table: Model | AUC | F1
print("\n| Model | AUC | F1 |")
print("| :--- | :--- | :--- |")
for name, auc_val, default_f1, _ in summary_rows:
    print(f"| {name} | {auc_val:.3f} | {default_f1:.3f} |")


#  When to Use F1 vs. AUC :
# Use F1 when you need to evaluate hard class decisions at a specific operating threshold and balance false positives against false negatives.
# Use F1 on imbalanced datasets when predicting the minority positive class accurately matters more than true negatives.
# Use AUC when you want a threshold-free measure of how well a model ranks positives above negatives across all cutoffs.
# Use AUC during early model selection or calibration comparisons before fixing business costs or decision thresholds.

#  Which Curve Is Better for Imbalanced Data?
# The Precision-Recall (PR) curve is better for imbalanced data. Because ROC uses the False Positive Rate (which divides by all true negatives), 
# a huge negative class can keep FPR low and make ROC-AUC look overly optimistic; PR focuses strictly on precision and recall for the positive class.    


# Bonus Challenge: highest-precision threshold with recall >= min_recall
def best_threshold(y_true, proba, min_recall=0.80):
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    # precision_recall_curve returns len(thresholds) + 1 points for precision/recall
    precisions = precisions[:-1]
    recalls = recalls[:-1]

    valid_idx = np.where(recalls >= min_recall)[0]
    if len(valid_idx) == 0:
        fallback_idx = int(np.argmax(recalls))
        return float(thresholds[fallback_idx])

    best_idx = valid_idx[int(np.argmax(precisions[valid_idx]))]
    return float(thresholds[best_idx])


print("\n=== Bonus Challenge: Thresholds for >= 80% Recall ===")
for name, proba in model_probs.items():
    thr = best_threshold(y_test, proba, min_recall=0.80)
    preds_thr = (proba >= thr).astype(int)
    prec_thr = precision_score(y_test, preds_thr, zero_division=0)
    rec_thr = recall_score(y_test, preds_thr, zero_division=0)
    f1_thr = f1_score(y_test, preds_thr, zero_division=0)
    print(
        f"{name:20s} | thr={thr:.3f} -> Rec={rec_thr:.3f}, "
        f"Prec={prec_thr:.3f}, F1@thr={f1_thr:.3f}"
    )
