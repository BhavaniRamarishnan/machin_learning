import matplotlib.pyplot as plt
import numpy as np
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load california_housing dataset and split 80/20
data = fetch_california_housing()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Models (Baseline that predicts the mean + LinearRegression + RandomForestRegressor)
models = {
    "Baseline (Mean)": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
}

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append((name, mae, rmse, r2))

# 3. Print Submission Table: Model | MAE | RMSE | R2
print("\n| Model | MAE | RMSE | R2 |")
print("| :--- | :--- | :--- | :--- |")
for name, mae, rmse, r2 in results:
    print(f"| {name} | {mae:.4f} | {rmse:.4f} | {r2:.4f} |")

# 4. Plot Predicted vs Actual values and Residuals (for Linear Regression & Random Forest)
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

plot_models = ["Linear Regression", "Random Forest"]
for idx, name in enumerate(plot_models):
    y_pred = predictions[name]
    residuals = y_test - y_pred

    # Predicted vs Actual
    ax_pred = axes[idx, 0]
    ax_pred.scatter(y_test, y_pred, alpha=0.3, s=10)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax_pred.plot([min_val, max_val], [min_val, max_val], "r--", lw=1.5)
    ax_pred.set_title(f"{name}: Predicted vs Actual")
    ax_pred.set_xlabel("Actual Values")
    ax_pred.set_ylabel("Predicted Values")
    ax_pred.grid(alpha=0.3)

    # Residuals Plot
    ax_res = axes[idx, 1]
    ax_res.scatter(y_pred, residuals, alpha=0.3, s=10)
    ax_res.axhline(0, color="r", linestyle="--", lw=1.5)
    ax_res.set_title(f"{name}: Residuals")
    ax_res.set_xlabel("Predicted Values")
    ax_res.set_ylabel("Residuals (Actual - Predicted)")
    ax_res.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("task1_regression_plots.png", dpi=150)
# plt.show()
print("\nSaved plot as task1_regression_plots.png")


# ---- Predicted vs. Actual & Residuals
# Predicted vs. Actual: Points hugging the red diagonal mean accurate predictions; spread away from the line shows error magnitude.
# Residuals (Actual - Predicted): Points scattered evenly around 0 with no clear curve or funnel indicate unbiased errors without missing non-linear structure.

# ---- MAE vs. RMSE & R-squared = 0.6
# MAE averages absolute errors equally, so it is less sensitive to occasional large outliers.
# RMSE squares errors before taking the square root, penalizing big misses more heavily than MAE (so RMSE >= MAE).
# An R-squared of 0.6 means the model explains 60% of the variance in the target compared to predicting the mean.
# The remaining 40% of variance comes from noise, unmeasured features, or relationships the model did not capture.
