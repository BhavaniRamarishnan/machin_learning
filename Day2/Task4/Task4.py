import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, make_blobs
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

# 1. Synthetic blobs (300 points, 4 centers)
X, _ = make_blobs(n_samples=300, centers=4, random_state=7)

ks = list(range(2, 9))
inertias = []
sil_scores = []

for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertias.append(km.inertia_)
    score = silhouette_score(X, km.labels_)
    sil_scores.append(score)
    print(f"k={k} | inertia={km.inertia_:.1f} | silhouette={score:.4f}")

best_k = ks[int(np.argmax(sil_scores))]
print(f"\nBest k by silhouette: {best_k} (score: {max(sil_scores):.4f})")

# Elbow & Silhouette plots
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(ks, inertias, marker="o")
axes[0].set_title("Elbow Method (Inertia)")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Inertia")

axes[1].plot(ks, sil_scores, marker="o")
axes[1].set_title("Silhouette Score vs k")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig("kmeans_elbow_silhouette.png", dpi=200)
plt.close()

# Final clusters with centroids
km_best = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
plt.figure(figsize=(6, 5))
plt.scatter(X[:, 0], X[:, 1], c=km_best.labels_, cmap="tab10", s=30, alpha=0.85)
plt.scatter(
    km_best.cluster_centers_[:, 0],
    km_best.cluster_centers_[:, 1],
    c="black",
    marker="X",
    s=180,
    label="Centroids",
)
plt.title(f"K-Means Clusters (k={best_k})")
plt.legend()
plt.tight_layout()
plt.savefig("kmeans_clusters.png", dpi=200)
plt.close()

# 2. Mall Customers style segmentation (Annual Income, Spending Score)
rng = np.random.default_rng(42)
centers = np.array([
    [25, 80],  # low income, high spend
    [25, 20],  # low income, low spend
    [55, 50],  # average income, average spend
    [85, 82],  # high income, high spend
    [85, 18],  # high income, low spend
])
mall_X = np.vstack([rng.normal(loc=c, scale=[7, 7], size=(40, 2)) for c in centers])
mall_df = pd.DataFrame(mall_X, columns=["Annual_Income", "Spending_Score"])

mall_km = KMeans(n_clusters=5, n_init=10, random_state=42).fit(mall_df)
mall_df["Cluster"] = mall_km.labels_

print("\nMall Segment Averages:")
print(mall_df.groupby("Cluster")[["Annual_Income", "Spending_Score"]].mean().round(1))


# One-Line Mall Customer Segment Descriptions
# Match each cluster ID to the averages printed by mall_df.groupby("Cluster") after running:

# High income, high spend: Affluent buyers who purchase frequently and are prime targets for VIP loyalty offers.

# High income, low spend: High-earners who spend cautiously and respond best to value-driven or targeted promos.

# Average income, average spend: Core mainstream shoppers with steady, moderate purchasing habits.

# Low income, high spend: Budget-conscious impulse buyers drawn to discounts, flash sales, and installment options.

# Low income, low spend: Conservative shoppers with minimal discretionary spending.



# Bonus: GridSearchCV for XGBClassifier on Breast Cancer
bc = load_breast_cancer()
grid = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
    param_grid={"max_depth": [2, 3, 4, 5], "n_estimators": [50, 100, 200]},
    cv=5,
    scoring="accuracy",
)
grid.fit(bc.data, bc.target)
print("\nBonus XGB GridSearchCV best params:", grid.best_params_)
print(f"Bonus XGB GridSearchCV best CV accuracy: {grid.best_score_:.4f}")