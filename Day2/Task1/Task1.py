import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Load dataset and split
wine = load_wine()
X, y = wine.data, wine.target
feature_names = wine.feature_names
class_names = wine.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Compare criterion='gini' vs 'entropy'
for crit in ["gini", "entropy"]:
    clf = DecisionTreeClassifier(criterion=crit, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"{crit:7s} test accuracy: {acc:.4f}")

# 3. Tune max_depth and min_samples_leaf
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid={
        "max_depth": [2, 3, 4, 5, 6, None],
        "min_samples_leaf": [1, 2, 3, 5, 10],
    },
    cv=5,
    scoring="accuracy",
)
grid.fit(X_train, y_train)

best_clf = grid.best_estimator_
best_acc = accuracy_score(y_test, best_clf.predict(X_test))
print(f"\nBest params: {grid.best_params_}")
print(f"Best CV accuracy: {grid.best_score_:.4f}")
print(f"Best test accuracy: {best_acc:.4f}")

# 4. Top 5 most important features
top5 = (
    pd.DataFrame({
        "Feature": feature_names,
        "Importance": best_clf.feature_importances_,
    })
    .sort_values("Importance", ascending=False)
    .head(5)
    .reset_index(drop=True)
)
print("\nTop 5 Most Important Features:")
print(top5.to_string(index=False))

# 5. Plot tree (max_depth=3) and save image
plt.figure(figsize=(18, 9))
plot_tree(
    best_clf,
    max_depth=3,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
)
plt.tight_layout()
plt.savefig("wine_decision_tree.png", dpi=300)
plt.close()
print("\nSaved tree image to wine_decision_tree.png")

#Explain Gini impurity in 3 lines
# Gini impurity measures how often a randomly chosen sample from a node would be misclassified if labeled by that node's class distribution, computed as $1 - \sum_{i=1}^{C} p_i^2$.
# A value of 0 means the node is completely pure (all samples belong to one class), while higher values indicate greater class mixing.
# Decision trees select splits that maximize the drop in Gini impurity so downstream branches become cleaner.