# House Price Prediction — USA Housing

Predict home prices with Linear Regression and understand how area income, house age, rooms, bedrooms, and population relate to price. This is more than a model-fitting exercise: it includes a baseline, cross-validation, error analysis, coefficient interpretation, a model comparison, and a small web app.

> **Dataset note:** this is the [USA Housing dataset on Kaggle](https://www.kaggle.com/datasets/gopalchettri/usa-housing) (5,000 rows, included here as `housing.csv`). It is a **synthetic** US dataset, so all prices are in **US dollars (USD)** — not rupees — and the results describe the generator rather than the real housing market. The `Address` column is random text and is dropped.

## Dataset

| Column | Meaning |
|---|---|
| `Avg. Area Income` | Average income in the area (USD) |
| `Avg. Area House Age` | Average age of houses in the area (years) |
| `Avg. Area Number of Rooms` | Average number of rooms |
| `Avg. Area Number of Bedrooms` | Average number of bedrooms |
| `Area Population` | Population of the area |
| `Price` | Target: house price (USD) |
| `Address` | Synthetic address text (dropped) |

A typical home in the test set costs about **$1.25 million** (median $1,247,193). Keep that in mind when reading the errors below.

## Install and run

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Run the analysis notebook:

```bash
jupyter notebook Project.ipynb
```

To execute it headlessly and regenerate all plots in `images/`:

```bash
jupyter nbconvert --to notebook --execute --inplace Project.ipynb
```

Run the web app:

```bash
streamlit run app.py
```

Then open `http://localhost:8501`. The dataset is already in the repo; if you download it yourself from [Kaggle](https://www.kaggle.com/datasets/gopalchettri/usa-housing), save it as `housing.csv` in the project root.

## Results, in order

All numbers below are on the held-out 20% test set unless noted. `Project.ipynb` reproduces every step in this order.

### 1. Baseline: always predict the training median

Before any model, predict the training median price (**$1,226,587**) for every home. This ignores the features and cannot rank houses, so its R² is about zero.

| Metric | Baseline (training median) | Linear Regression |
|---|---:|---:|
| MAE | $279,268 | **$80,831** |
| RMSE | $351,101 | **$100,419** |
| R² | ~0.00 | **0.918** |

The model cuts average error by about **71%** compared with the median baseline (roughly 3.5× smaller).

### 2. Cross-validation and RMSE

One split can be lucky, and MAE hides large misses, so we add RMSE and 5-fold cross-validation.

- Test MAE: **$80,831**, which is **6.48%** of the typical $1,247,193 price.
- Test RMSE: **$100,419**.
- Test R²: **0.918** — the model explains about 91.8% of the variance in price.
- 5-fold CV: RMSE **$101,404 ± $1,001**, MAE **$81,642 ± $1,038**, R² **0.918 ± 0.003**.

That 6.48% average error and R² of 0.918 are what support saying predictions are close — and the CV result matches the test split closely, so the test score is not a lucky split.

### 3. Error analysis

Residual = actual − predicted (positive means underprediction).

- Mean residual: **$698** (essentially zero); median **−$1,023**; standard deviation **$100,467**.
- Correlation between absolute error and actual price: **r = 0.01** — essentially no relationship.
- Most expensive quartile (actual price ≥ $1,471,437): MAE **$85,300**, RMSE **$106,071**.
- All other homes: MAE **$79,342**, RMSE **$98,463**.

Expensive homes have slightly larger errors (about 7.5% higher MAE), but the residuals are spread fairly evenly across predicted prices. There is no strong evidence that errors blow up at the top end.

![Residuals vs predicted price and absolute error vs actual price](images/residuals_vs_predicted.png)

### 4. Coefficient interpretation

Standardizing features on the cleaned training set makes coefficients comparable. Each value is the price change per **+1 standard deviation** of that feature, holding the others constant.

| Feature | Per +1 unit | Per +1 SD |
|---|---:|---:|
| Avg. Area Income | +$21.72 per $1 | **+$225,825** |
| Avg. Area House Age | +$165,312 per year | **+$159,994** |
| Area Population | +$15.15 per person | **+$146,642** |
| Avg. Area Number of Rooms | +$119,638 per room | **+$118,412** |
| Avg. Area Number of Bedrooms | +$2,559 per bedroom | **+$3,139** |

Income has the largest standardized effect, followed by house age, population, and rooms. Bedrooms are near zero and not practically meaningful (they are strongly correlated with rooms). Because the data is synthetic, these are associations in the generated data, not causal real-world effects.

![Standardized Linear Regression coefficients](images/coefficients.png)

### 5. Model comparison

Linear Regression is compared with Random Forest (200 trees) and XGBoost (300 trees, learning rate 0.05, max depth 4) on **identical splits**: the same 5 CV folds (with cleaning inside each fold) and the same test set.

| Model | CV RMSE (mean ± SD) | Test RMSE | Test MAE | Test R² |
|---|---:|---:|---:|---:|
| **Linear Regression** | **$101,404 ± $1,001** | **$100,419** | **$80,831** | **0.918** |
| XGBoost | $110,264 ± $1,022 | $108,729 | $86,136 | 0.904 |
| Random Forest | $123,209 ± $3,773 | $122,478 | $96,583 | 0.878 |

The simpler model wins. The dataset was generated with linear relationships, so tree ensembles add variance without improving the fit, and they cannot extrapolate linear trends beyond the training range.

![Model comparison on identical splits](images/model_comparison.png)

### 6. Small web app

`app.py` is a Streamlit app: enter the five features and get an estimated price in USD. It trains the same Linear Regression model on the same cleaned training split, so the app matches the evaluation above.

```bash
streamlit run app.py
```

The app is meant as a demo on synthetic data, not a valuation tool.

## Avoiding leakage

- The data is split **before** any cleaning: 80% train / 20% test with `random_state=42`.
- IQR limits (`Q1 − 1.5×IQR` to `Q3 + 1.5×IQR`) are calculated from the **training features only**, for every feature.
- **Training rows** outside the limits are removed: 97 of 4,000 rows (2.43%) are dropped, leaving 3,903 training rows.
- **The test set is not filtered, clipped, or used to fit the limits.** 14 test rows (1.40%) fall outside the training bounds and are kept, so test metrics reflect untouched held-out data.
- Cross-validation uses the same rule inside each fold: IQR bounds are recomputed on that fold's training part only, and validation folds are never cleaned.
- The `StandardScaler` used for coefficient interpretation is fit on the cleaned training data only.

## Plots

All plots are saved in `images/` by the notebook:

![Actual vs predicted prices](images/actual_vs_predicted.png)

![Correlation heatmap](images/correlation_heatmap.png)

![Price distribution](images/price_distribution.png)

![Training income before and after outlier removal](images/outlier_removal.png)

## Project files

```
Project.ipynb          analysis, plots, and results
app.py                 Streamlit price estimator
housing.csv            dataset (5,000 rows, USD)
requirements.txt       dependencies
images/                plots generated by the notebook
```

## Limitations and next steps

- The dataset is synthetic, with no real location information; use real transaction data before drawing market conclusions.
- Linear Regression fits this generator well, but real housing data may need nonlinear models and careful feature engineering.
- Next steps: validate on real data with genuine location features, check whether linear assumptions hold there, and treat the app as a demo only.
