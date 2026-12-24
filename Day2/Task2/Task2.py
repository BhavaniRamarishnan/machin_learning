import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.2, random_state=42, stratify=wine.target
)

# 1. Single tree vs Random Forest 
tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42).fit(X_train, y_train)

tree_acc = accuracy_score(y_test, tree.predict(X_test))
rf_acc = accuracy_score(y_test, rf.predict(X_test))
print(
    f"Single tree test accuracy: {tree_acc:.2f} | "
    f"Random forest: {rf_acc:.2f} | "
    f"OOB score: {rf.oob_score_:.2f}"
)

# 2. Test accuracy across n_estimators
n_values = [10, 50, 100, 300]
accs = [
    accuracy_score(
        y_test,
        RandomForestClassifier(n_estimators=n, random_state=42).fit(X_train, y_train).predict(X_test),
    )
    for n in n_values
]

plt.figure(figsize=(6, 4))
plt.plot(n_values, accs, marker="o")
plt.title("Random Forest Accuracy vs n_estimators")
plt.xlabel("n_estimators")
plt.ylabel("Test Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig("rf_n_estimators.png", dpi=200)
plt.close()

# 3. Feature importances bar chart
importances = pd.Series(rf.feature_importances_, index=wine.feature_names).sort_values()

plt.figure(figsize=(7, 5))
importances.plot(kind="barh")
plt.title("Random Forest Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("rf_feature_importances.png", dpi=200)
plt.close()

#Explain bootstrap aggregation (bagging) and why a forest overfits less than one tree
# Bootstrap aggregation (bagging) trains many trees independently on different bootstrap samples (random draws with replacement from the 
# training data) and combines their predictions by majority vote. Each tree also considers a random subset of features at splits, so the 
# trees make different errors. Averaging those uncorrelated predictions cancels out noise and variance that a single deep decision tree 
# would memorize on the training set.


#  Bonus: RandomForest vs ExtraTrees
et = ExtraTreesClassifier(n_estimators=200, random_state=42).fit(X_train, y_train)
et_acc = accuracy_score(y_test, et.predict(X_test))
print(f"ExtraTrees test accuracy: {et_acc:.2f} (vs Random Forest: {rf_acc:.2f})")