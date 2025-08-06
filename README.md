# House Price Prediction with XGBoost

This project uses machine learning to predict house prices based on structured data. The final model is built using XGBoost and evaluated primarily with **R² score** and **Mean Squared Error (MSE)**.

---

## Feature Engineering

- Added new features that showed higher correlation with the target variable.
- Transformed the target (`SalePrice`) using `log1p(y)` to reduce skewness and improve model performance.

---

## Dataset

The dataset used is from Kaggle’s competition: **House Prices – Advanced Regression Techniques**.  
It contains **79 explanatory variables** describing various aspects of residential homes in Ames, Iowa.

[Kaggle Dataset Link](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

---

## Technologies Used

- Python
- pandas, numpy, scikit-learn
- XGBoost
- seaborn, matplotlib
- Jupyter Notebook

---

## Modeling Approach

- Model: `XGBRegressor`
- Hyperparameter tuning: `GridSearchCV` with **5-fold cross-validation**
- Primary evaluation metric: **R² score**

---

## Best Results

- **R² score on test set:** `0.9312`
- **Best hyperparameters:**
  - `max_depth = 4`
  - `min_child_weight = 5`
  - `colsample_bytree = 0.4`
  - `subsample = 0.5`
  - `n_estimators = 3000`
  - `learning_rate = 0.016`
  - `reg_alpha = 0.0`
  - `reg_lambda = 0.5`

---

## How to Run

1. Clone this repository:
   ```bash
   git clone https://github.com/joannahuba/house-prices-prediction.git
