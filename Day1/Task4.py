import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ---  Binary Classification 

# Load data and split: 80% for training, 20% for testing n
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create and train the model
model = LogisticRegression(max_iter=5000, random_state=42)
model.fit(X_train, y_train)

# Check accuracy on test data
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# Compare probabilities vs final class label for the first 5 test rows
# Column 0 = probability of class 0, Column 1 = probability of class 1
probs_5 = model.predict_proba(X_test[:5])
print("\nFirst 5 row probabilities:\n", np.round(probs_5, 3))
print("First 5 predicted classes:", model.predict(X_test[:5]))

# Change threshold from 0.5 to 0.3 for class 1
# Lower threshold means more items get predicted as class 1
prob_class_1 = model.predict_proba(X_test)[:, 1]
pred_05 = (prob_class_1 >= 0.5).astype(int)
pred_03 = (prob_class_1 >= 0.3).astype(int)

print("Positive predictions at 0.5:", pred_05.sum())
print("Positive predictions at 0.3:", pred_03.sum())
print("Number of rows whose prediction changed:", (pred_05 != pred_03).sum())

# Multi-Class Classification (Iris) 

# Load iris data (3 flower species) and split 80/20
X_iris, y_iris = load_iris(return_X_y=True)
Xi_train, Xi_test, yi_train, yi_test = train_test_split(
    X_iris, y_iris, test_size=0.2, random_state=42, stratify=y_iris
)

# Train multi-class logistic regression
iris_model = LogisticRegression(max_iter=1000, random_state=42)
iris_model.fit(Xi_train, yi_train)

# Print probabilities for 3 test flowers (each row has 3 probabilities summing to 1)
print("\nProbabilities for 3 flowers (3 classes):\n", np.round(iris_model.predict_proba(Xi_test[:3]), 3))

# --- BONUS: Plot positive predictions for thresholds 0.1 to 0.9 ---

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
positive_counts = []

for t in thresholds:
    count = (prob_class_1 >= t).sum()
    positive_counts.append(count)

plt.plot(thresholds, positive_counts, marker="o")
plt.xlabel("Threshold")
plt.ylabel("Positive Predictions")
plt.title("Positive Predictions Across Thresholds")
plt.show()

# ---- why probabilities are more useful than only a class label
# Probabilities show model confidence and uncertainty (e.g., 0.52 vs. 0.99), whereas a class label only gives a hard decision.
# They let you tune decision thresholds (such as 0.3 instead of 0.5) to trade off false positives and false negatives based on problem cost.
# They allow ranking items by likelihood and feeding continuous scores into risk-based or downstream decisions.