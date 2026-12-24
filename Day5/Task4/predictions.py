from pathlib import Path
import joblib
import pandas as pd

base_dir = Path(r"C:\Users\hp\machine_learning\Day5\Task3")
bundle = joblib.load(base_dir / "best_model.joblib")

model = bundle["model"]
num_cols = bundle["num_cols"]
cat_cols = bundle["cat_cols"]
sat_cols = bundle["sat_cols"]
thr = bundle["threshold"]

# Example: replace with any new CSV path
new_csv_path = Path(r"C:\Users\hp\machine_learning\Day5\Task1\hr_attrition.csv.csv")
df = pd.read_csv(new_csv_path)

# Apply same feature engineering
if "YearsAtCompany" in df.columns and "MonthlyIncome" in df.columns:
    years = pd.to_numeric(df["YearsAtCompany"], errors="coerce").fillna(0)
    income = pd.to_numeric(df["MonthlyIncome"], errors="coerce").fillna(0)
    df["income_per_yr"] = income / (years + 1)
    df["tenure_group"] = pd.cut(
        years, bins=[-1, 2, 5, 10, 50], labels=["0-2", "3-5", "6-10", "10+"]
    ).astype(str)
if sat_cols:
    df["sat_mean"] = df[sat_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
if "OverTime" in df.columns:
    df["overtime_flag"] = (df["OverTime"].astype(str).str.strip() == "Yes").astype(int)

for c in cat_cols:
    df[c] = df[c].fillna("Missing").astype(str)

X_new = df[num_cols + cat_cols].copy()
probs = model.predict_proba(X_new)[:, 1]
preds = (probs >= thr).astype(int)

out_df = df.copy()
out_df["attrition_probability"] = probs.round(4)
out_df["predicted_attrition"] = preds

out_path = base_dir / "predictions.csv"
out_df.to_csv(out_path, index=False)
print("Saved predictions to:", out_path.resolve())
