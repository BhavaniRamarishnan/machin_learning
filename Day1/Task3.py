import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Load the diabetes dataset and split 80/20
diabetes = load_diabetes(as_frame=True)
X = diabetes.data
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Train LinearRegression and print the 5 largest coefficients (by magnitude)
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

coef_df = pd.DataFrame({
    "feature": X.columns,
    "LinearRegression": lin_reg.coef_,
})

top_5 = coef_df.reindex(
    coef_df["LinearRegression"].abs().sort_values(ascending=False).index
).head(5)

print("Top 5 LinearRegression coefficients (by absolute value):")
for _, row in top_5.iterrows():
    print(f"  {row['feature']}: {row['LinearRegression']:.4f}")

# 3. Train Ridge(alpha=1.0) and Lasso(alpha=0.1)
ridge_reg = Ridge(alpha=1.0)
ridge_reg.fit(X_train, y_train)

lasso_reg = Lasso(alpha=0.1)
lasso_reg.fit(X_train, y_train)

coef_df["Ridge(alpha=1.0)"] = ridge_reg.coef_
coef_df["Lasso(alpha=0.1)"] = lasso_reg.coef_
print("\nCoefficient comparison across models:")
print(coef_df.round(4).to_string(index=False))

# 4. Evaluate test RMSE and count Lasso coefficients equal to zero
models = {
    "LinearRegression": lin_reg,
    "Ridge(alpha=1.0)": ridge_reg,
    "Lasso(alpha=0.1)": lasso_reg,
}

results = []
for name, model in models.items():
    preds = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, preds)
    zero_count = int(np.sum(model.coef_ == 0))
    results.append({
        "Model": name,
        "Test RMSE": round(rmse, 4),
        "Number of zero coefficients": zero_count,
    })

results_df = pd.DataFrame(results)
print("\nSummary Table:")
print(results_df.to_string(index=False))

# ---- Why Lasso Sets Coefficients to Zero (and Count)
# L1 penalty creates sharp corners along axes and applies a constant pull toward zero, shrinking weak/redundant features to exact 0 (feature selection).
# LinearRegression and Ridge(alpha=1.0) have 0 zero coefficients; Lasso(alpha=0.1) sets weak features to 0 (check your script output for exact count).

# ---- Interpreting a Coefficient
# Shows expected change in target for a 1-unit feature increase, holding other features constant.
# + increases the predicted target; - decreases it.
# Larger magnitude means stronger linear effect (especially on pre-scaled load_diabetes features).