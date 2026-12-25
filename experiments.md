# Experiments Log

Goal: lowest **MAE** (BHD) predicting monthly `rent`. Same `80/20` split (`random_state=42`) unless noted.

| # | Notebook | Model / Approach | Val MAE | Kaggle MAE | Takeaway |
|---|---|---|---|---|---|
| 1 | `linearregression.ipynb` | LinearRegression + StandardScaler | 132.55 | — | Baseline; raw linear model predicts some negatives. |
| 2 | `linearregression.ipynb` | LinearRegression + PowerTransformer | 135.92 | — | Unskewing features alone didn't help raw `rent`. |
| 3 | `linearregression.ipynb` | LinearRegression + PowerTransformer + `log1p(rent)` | 113.75 | — | Log target gave a huge drop (-18.80 MAE). |
| 4 | `linearregression.ipynb` | Ridge (`alpha=0.1`) + PowerTransformer + `log1p(rent)` | 113.67 | — | Light L2 regularization improved slightly. |
| 5 | `linearregression.ipynb` | Lasso (`alpha=0.001`) + PowerTransformer + `log1p(rent)` | 123.78 | — | Too much shrinkage on log scale. |
| 6 | `decessiontree.ipynb` | DecisionTreeRegressor | 132.39 | — | Overfit badly (train R² `1.0`, test R² `0.37`). |
| 7 | `decessiontree.ipynb` | BaggingRegressor (tuned, `max_depth=None`) | 108.60 | — | Bagging fixed overfitting (CV MAE `111.47`). |
| 8 | `randomforestreg.ipynb` | RandomForestRegressor (tuned, `max_depth=12`) | 113.56 | — | Better than single tree, behind tuned bagging. |
| 9 | `stacking_model.ipynb` | KNN (`k=9, distance`) + `log1p(rent)` | 112.11 | — | Decent alone, useful for diversity. |
| 10 | `stacking_model.ipynb` | XGBoost (`reg:absoluteerror`) + `log1p(rent)` | 96.37 | — | Biggest jump so far (-12+ MAE vs bagging). |
| 11 | `stacking_model.ipynb` | **Stack: XGBoost + KNN (Ridge meta)** + `log1p(rent)` | **95.90** | **93.93** | **Best so far.** Refit on full `X, y` for submission. |
| 12 | `kfold_cv_xgboost.ipynb` | 5-fold CV averaging (XGBoost, `log1p(rent)`) | 97.41 (OOF) | TBD | Folds: `96.20, 96.73, 101.30, 96.62, 96.21` (std `1.95`). |
| 13 | `catboost_stacking.ipynb` | Stack: CatBoost + XGBoost + KNN (Ridge meta) | TBD | TBD | Fixed `cat_features` tuple clone error; ready to score. |

## What worked best
1. **`log1p(rent)` / `expm1`** handled the heavy right skew in `rent`.
2. **Boosting with MAE loss (`XGBRegressor(objective='reg:absoluteerror')`)** outperformed linear models, bagging, and random forest.
3. **Stacking + refitting on 100% `X, y`** gave the best Kaggle score (**93.93**).
4. **5-fold CV** showed fold variation (`~96.2` to `101.3`), making OOF MAE a safer check than a single split.
