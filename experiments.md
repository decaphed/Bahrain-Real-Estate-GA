# Modeling Experiments Log

Goal: Predict monthly property `rent` (BHD) in Bahrain with the lowest **MAE** using scikit-learn `Pipeline` + linear regression models on an 80/20 split (`X_train, X_test, y_train, y_test` with `test_size=0.2`, `random_state=42`).

---

## Experiment History

| # | Preprocessing | Target (`y_train`) | Model & Regularization | Validation MAE (BHD) | Notes |
|---|---|---|---|---|---|
| 1 | `StandardScaler` + `OneHotEncoder(min_frequency=5)` | Raw `rent` | `LinearRegression` | **132.55** | Baseline pipeline. Raw `rent` is heavily right-skewed (skewness 13.25), so extreme rents pull linear predictions upward. |
| 2 | `PowerTransformer` + `OneHotEncoder(min_frequency=5)` | Raw `rent` | `LinearRegression` | **135.92** | Unskewing numeric inputs alone without transforming `rent` slightly increased MAE because the target itself is still skewed. |
| 3 | `PowerTransformer` + `OneHotEncoder(min_frequency=5)` | `np.log1p(y_train)` (`np.expm1` on pred) | `LinearRegression` | **113.75** | **Major improvement (-18.80 MAE vs baseline).** Log-transforming `rent` reduces the pull of extreme luxury/building rents and keeps predictions positive. |
| 4 | `PowerTransformer` + `OneHotEncoder(min_frequency=5)` | `np.log1p(y_train)` (`np.expm1` on pred) | `Ridge` (`alpha=0.1, 1.0, 5.0, 10.0`) | **113.67** (`alpha=0.1`) | **Best model.** Light L2 regularization (`alpha=0.1`) reduced overfitting on one-hot encoded categories and nudged MAE down to `113.67` (`alpha=1.0`: `113.70`, `5.0`: `113.80`, `10.0`: `114.01`). |
| 5 | `PowerTransformer` + `OneHotEncoder(min_frequency=5)` | `np.log1p(y_train)` (`np.expm1` on pred) | `Lasso(alpha=0.001)` | **123.78** | L1 regularization at `alpha=0.001` shrank too many coefficients on the log scale, increasing MAE compared to `Ridge`. |

---

## Summary of Key Gains
1. **Log-transforming `rent` (`np.log1p` / `np.expm1`):** Largest improvement (`132.55` → `113.75` MAE).
2. **`PowerTransformer` + `OneHotEncoder(min_frequency=5)` + `Ridge(alpha=0.1)`:** Achieved the lowest validation **MAE = 113.67 BHD**.
