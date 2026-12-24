import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load dataset & check shape + class balance
data = load_breast_cancer()
X, y = data.data, data.target

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Class balance:\n", pd.Series(y).value_counts())

# 2. Split: 60% train / 20% validation / 20% test using train_test_split twice
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"\nSplits -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# 3. Train DecisionTreeClassifier for different max_depth values
depths = [1, 3, 5, 10, None]
records = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, clf.predict(X_train))
    val_acc = accuracy_score(y_val, clf.predict(X_val))

    records.append({
        "Depth": str(d),
        "Train accuracy": round(train_acc, 4),
        "Validation accuracy": round(val_acc, 4),
    })

# 4. Table
df_results = pd.DataFrame(records)
print("\nDepth | Train accuracy | Validation accuracy")
print(df_results.to_string(index=False))

# 5. Plot depth vs accuracy
x_labels = df_results["Depth"].tolist()
plt.figure(figsize=(8, 5))
plt.plot(x_labels, df_results["Train accuracy"], marker="o", label="Train Accuracy")
plt.plot(x_labels, df_results["Validation accuracy"], marker="o", label="Validation Accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Depth vs Accuracy (Overfitting Experiment)")
plt.legend()
plt.grid(True)


plt.tight_layout()
plt.show()

# 6. Why a separate test set is needed
test_set_reason = """
1. Validation set is used repeatedly to choose the best model depth, so it influences model selection.
2. Because of this selection process, validation accuracy can be slightly optimistic.
3. A completely untouched test set gives a fair, unbiased check of how the final model performs on unseen data.
"""
print(test_set_reason.strip())
