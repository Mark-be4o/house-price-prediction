# House Price Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-regression-F7931E?logo=scikit-learn&logoColor=white)
![Notebooks](https://img.shields.io/badge/Jupyter-3_notebooks-F37626?logo=jupyter&logoColor=white)

Regression on two public housing datasets, from a simple linear baseline to regularised models (Ridge, Lasso), polynomial features, Support Vector Regression and tree ensembles (Bagging, AdaBoost).

## Highlights

- **Ames Housing:** Ridge and Lasso lift test R² from **0.846** (plain linear regression) to **0.893**, and Lasso reaches the lowest MAE (**15,971**).
- **Polynomial features hurt:** a degree-2 expansion drops R² to 0.756 and almost doubles MAE (29,525), consistent with overfitting on a feature set of several hundred one-hot columns.
- **Lasso as feature selection:** non-zero coefficients fall from 272 to 209 as regularisation increases, with no loss in accuracy.
- **Model comparison notebook:** SVR with three kernels, Bagging and AdaBoost, with tuning curves for `n_estimators` and `learning_rate`.

## Notebooks

| Notebook | Dataset | What it covers |
|---|---|---|
| `housing_prices_analysis.ipynb` | [Housing Prices](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) | Data overview, cleaning, EDA, linear regression baseline |
| `ames_housing_regression.ipynb` | [Ames Housing](https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset) | Cleaning, EDA, correlation analysis, Linear, Polynomial, Ridge and Lasso regression |
| `house_prices_svr_bagging_boosting.ipynb` | Any house-prices CSV | SVR (linear, polynomial, RBF), Bagging and AdaBoost with a final comparison |

## Results

All figures come from the saved notebook outputs (80/20 train/test split, `random_state=42`).

### Ames Housing (`SalePrice`)

| Model | R² | MAE |
|---|---|---|
| Linear Regression | 0.846 | 16,362 |
| Polynomial (degree 2) | 0.756 | 29,525 |
| Ridge (α = 100) | **0.893** | 16,524 |
| Lasso (α = 100) | 0.893 | **15,971** |

Ridge was tested at α = 0.1, 1, 10, 100 and Lasso at α = 0.01, 0.1, 1, 10, 100. In both cases R² keeps improving with stronger regularisation across the tested range, so the best value may lie beyond α = 100.

### Housing Prices (`price`)

| Model | R² | MAE |
|---|---|---|
| Linear Regression | 0.559 | 1,112,059 |

The SVR / Bagging / AdaBoost notebook has no saved outputs. Run it on your data to generate its comparison table.

## Project structure

```
house-price-prediction/
├── housing_prices_analysis.ipynb
├── ames_housing_regression.ipynb
├── house_prices_svr_bagging_boosting.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt
jupyter notebook
```

**Data.** The datasets are not included in the repo. The first two notebooks download them with `kagglehub`, which needs a free Kaggle account and API credentials. For the SVR / Bagging / AdaBoost notebook, set `CSV_PATH` in its first code cell. If the file is missing it falls back to scikit-learn's California Housing dataset, so check the `Source:` line it prints to see which data you are running on.

## Next steps

- Fit the scaler inside a `Pipeline` so it is learned on the training split only. The current notebooks scale before splitting, which leaks a small amount of test-set information.
- Tune Ridge and Lasso with cross-validation (`RidgeCV`, `LassoCV`) over a wider alpha range.
- Add gradient boosting (XGBoost, LightGBM) and log-transform the skewed target.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
