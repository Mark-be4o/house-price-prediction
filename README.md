# House Price Prediction

House price regression: linear, polynomial, Lasso, SVR, bagging and boosting on two housing datasets.

## What it does

Three notebooks: a housing prices analysis with a baseline model, a harder Ames Housing regression study (polynomial and Lasso), and a comparison of SVR, Bagging and AdaBoost regressors.

## Files

- `housing_prices_analysis.ipynb`
- `ames_housing_regression.ipynb`
- `house_prices_svr_bagging_boosting.ipynb`

## Tools

pandas, numpy, scikit-learn, Plotly, seaborn, matplotlib

## Dataset

[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) and [Ames Housing Dataset](https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset), both on Kaggle

The dataset is not included in this repo.

## Results

From the saved notebook outputs:

Ames Housing: Polynomial (degree 2) R2 0.756. Lasso (alpha 1.0) R2 0.847, MAE 16,352. Housing prices baseline: R2 0.559.

## How to run

1. Open the notebook in Google Colab or Jupyter.
2. Install dependencies: `pip install -r requirements.txt`.
3. Download the dataset from the link above (some notebooks fetch it with `kagglehub`, which asks for Kaggle credentials) and update the data path if needed.
4. Run all cells.

## Author

Mark Ayman
