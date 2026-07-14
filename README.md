# Big Mart Sales Prediction

A machine learning project that predicts `Item_Outlet_Sales` for products sold across various BigMart outlets, using an **XGBoost Regressor**.

## 📌 Overview

This project uses the classic **Big Mart Sales dataset** (8,523 rows × 12 columns) to build a regression model that predicts how much revenue a given item will generate at a given outlet, based on item and outlet characteristics.

## 📂 Dataset

The dataset (`Train.csv`) contains the following columns:

| Column | Description |
|---|---|
| `Item_Identifier` | Unique product ID |
| `Item_Weight` | Weight of the product |
| `Item_Fat_Content` | Low Fat / Regular (with inconsistent labels cleaned up) |
| `Item_Visibility` | % of total display area allocated to the product |
| `Item_Type` | Category the product belongs to |
| `Item_MRP` | Maximum Retail Price of the product |
| `Outlet_Identifier` | Unique store ID |
| `Outlet_Establishment_Year` | Year the outlet was established |
| `Outlet_Size` | Small / Medium / High |
| `Outlet_Location_Type` | Tier 1 / Tier 2 / Tier 3 city |
| `Outlet_Type` | Grocery Store / Supermarket Type1-3 |
| `Item_Outlet_Sales` | **Target** — sales of the product at that outlet |

## 🛠️ Tech Stack

- **Python 3**
- `numpy`, `pandas` — data handling
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — preprocessing & evaluation
- `xgboost` — model (`XGBRegressor`)

## 🔍 Workflow

1. **Data Loading** — Read `Train.csv` into a pandas DataFrame.
2. **Exploratory Data Analysis (EDA)**
   - Shape, info, summary statistics
   - Missing value check
   - Distribution plots for numerical features (`Item_Weight`, `Item_Visibility`, `Item_MRP`, `Item_Outlet_Sales`)
   - Count plots for categorical features (`Outlet_Establishment_Year`, `Item_Fat_Content`, `Item_Type`, `Outlet_Size`)
3. **Missing Value Handling**
   - `Item_Weight` → filled with column **mean**
   - `Outlet_Size` → filled with **mode**, grouped by `Outlet_Type`
4. **Data Cleaning**
   - Standardized inconsistent `Item_Fat_Content` labels (`LF`, `low fat` → `Low Fat`; `reg` → `Regular`)
5. **Feature Encoding**
   - Applied `LabelEncoder` to all categorical columns:
     `Item_Identifier`, `Item_Fat_Content`, `Item_Type`, `Outlet_Identifier`, `Outlet_Size`, `Outlet_Location_Type`, `Outlet_Type`
6. **Train-Test Split**
   - 80% train / 20% test (`random_state=2`)
7. **Model Training**
   - `XGBRegressor()` (default hyperparameters)
8. **Evaluation**
   - Metric: **R² Score**

## 📊 Results

| Dataset | R² Score |
|---|---|
| Training set | **0.876** |
| Test set | **0.502** |

> ⚠️ The gap between training and test R² indicates the model is **overfitting**. See Improvements below.

## 🚀 How to Run

1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost
   ```
2. Update the dataset path in the notebook:
   ```python
   big_mart_data = pd.read_csv(r"path/to/Train.csv")
   ```
3. Run all cells in the notebook sequentially.

## 📈 Possible Improvements

- **Reduce overfitting**: tune XGBoost hyperparameters (`max_depth`, `n_estimators`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`/`reg_lambda`) via `GridSearchCV`/`RandomizedSearchCV` or use early stopping with a validation set.
- **Feature engineering**:
  - Create `Outlet_Age` from `Outlet_Establishment_Year` instead of using the raw year.
  - Avoid label-encoding `Item_Identifier` (high-cardinality ID with no ordinal meaning) — consider dropping it or target encoding.
  - Use one-hot encoding for low-cardinality nominal features instead of label encoding, since XGBoost/tree models can handle it but label encoding implies false ordinality for linear models.
  - Handle `Item_Visibility == 0` values (likely invalid/missing) via imputation.
- **Cross-validation** instead of a single train/test split for more robust performance estimates.
- **Try other models** (Random Forest, LightGBM, CatBoost) for comparison.
- Fix the `FutureWarning` from `fillna(..., inplace=True)` on a Series by using
  `df['Item_Weight'] = df['Item_Weight'].fillna(df['Item_Weight'].mean())`.

## 📁 Project Structure

```
├── Train.csv                  # Dataset (not included, add your own path)
└── big_mart_sales_prediction.ipynb   # Main notebook
```
