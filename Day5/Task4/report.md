# Employee Attrition Prediction — Final Report

## 1. Problem
Employee attrition increases hiring and training costs. The goal is to predict which employees are likely to leave so HR can take early retention action, aiming to catch ~75% of leavers.

## 2. Data
- Dataset: `hr_attrition.csv` (target: `Attrition` mapped to Yes=1, No=0).
- Split: 80/20 stratified train/test split to preserve class balance.
- Preprocessing: Dropped constant/ID columns, imputed missing values, scaled numeric features, and one-hot encoded categorical features.

## 3. Method
- Engineered features: `income_per_yr`, `tenure_group`, `sat_mean`, and `overtime_flag`.
- Models compared: Tuned Logistic Regression, Tuned Random Forest, and XGBoost (with `scale_pos_weight`).
- Tuned best models using `RandomizedSearchCV` (`scoring='roc_auc'`).
- Selected probability threshold of **0.466** to achieve ~75% recall.

## 4. Results
- **Best Model:** Tuned Logistic Regression (**ROC-AUC: 0.8398**).
- **Comparison:** Random Forest (Tuned): 0.7835 | XGBoost: 0.7803.
- **At threshold 0.466:** Catches **76.6%** of employees likely to leave.
- **Confusion Matrix (Test Set):** *(paste output from Step 1 here)*

## 5. Limitations
- Model captures correlation, not causation.
- Lowering the threshold to 0.466 increases recall at the cost of some false positives.

## 6. Recommendations
Focus retention efforts on the top 5 risk drivers:
1. Improve **Environment Satisfaction** (workplace comfort and culture).
2. Increase **Job Involvement** (regular check-ins and engagement).
3. Support **Junior Job Levels** (growth paths, mentorship, and fair pay).
4. Reduce **Overtime** to prevent burnout.
5. Balance **Frequent Business Travel** to protect work-life balance.
