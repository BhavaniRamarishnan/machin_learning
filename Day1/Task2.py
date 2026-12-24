import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Generate a synthetic binary classification dataset
X, y = make_classification(
    n_samples=500,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    random_state=42,
)

# LEAKY APPROACH: Scaling the entire dataset BEFORE cross-validation 
scaler_leaky = StandardScaler()
X_scaled_leaky = scaler_leaky.fit_transform(X)

leaky_scores = cross_val_score(
    LogisticRegression(max_iter=1000, random_state=42),
    X_scaled_leaky,
    y,
    cv=5,
)
print(
    f"[Leaky]   CV scores: {np.round(leaky_scores, 2)} "
    f"mean {leaky_scores.mean():.2f} std {leaky_scores.std():.2f}"
)

# CORRECT APPROACH: Fit StandardScaler ONLY on each training fold via Pipeline
clean_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)

clean_scores = cross_val_score(clean_pipeline, X, y, cv=5)
print(
    f"[Clean]   CV scores: {np.round(clean_scores, 2)} "
    f"mean {clean_scores.mean():.2f} std {clean_scores.std():.2f}"
)

# ---- Supervised vs Unsupervised 
# Spam detection: Supervised — Uses labeled emails or messages (spam vs. not spam) to train the classifier.
# Customer segmentation: Unsupervised — Finds groups or clusters of similar customers from unlabeled behavioral or demographic features.
# House price prediction: Supervised — Learns from past property records with known target prices to predict continuous price values.
# Anomaly detection: Unsupervised (can be Supervised/Semi-supervised) — Usually models normal behavior on unlabeled data and flags outliers; if labeled anomaly examples are available, it can be trained as supervised or semi-supervised.

# ----Machine Learning Workflow (In Own Words)
# Collect: Gather relevant raw data from sources like databases, files, APIs, or logs that match the real-world problem.
# Clean: Handle missing values, remove duplicates, fix formatting issues, and filter out corrupted records so the model learns clean patterns.
# Split: Divide the dataset into training and testing/validation sets (or folds) before fitting scalers or models to prevent data leakage.
# Train: Fit a model on the training data so it learns relationships between input features and target outputs (or patterns in the data).
# Evaluate: Test the trained model on unseen data using appropriate metrics to check accuracy, generalization, and potential overfitting or leakage.
# Improve: Refine performance through feature engineering, testing alternative algorithms, tuning hyperparameters, and inspecting prediction errors.
# Deploy: Put the final model and preprocessing steps into production, track real-world predictions and data drift, and retrain when needed.