# Bahrain Real Estate Rental Price Prediction

General Assembly Project 3 — predicting monthly residential rental prices (`rent` in BHD) in Bahrain from PropertyFinder listing data.

## Repository Structure

```text
├── data/
│   ├── train.csv                 # Raw training data (27,763 rows x 37 columns)
│   ├── test.csv                  # Raw test data (6,941 rows x 36 columns)
│   ├── train_clean.csv           # Cleaned & feature-engineered training data
│   ├── test_clean.csv            # Cleaned & feature-engineered test data
│   ├── sample_submission.csv     # Submission format reference
│   └── submission.csv            # Final test predictions
├── notebooks/
│   ├── EDA.ipynb                 # Exploratory data analysis & cleaning plan
│   ├── data_cleaninig.ipynb      # Data cleaning, train-only imputation & feature engineering
│   └── modeling.ipynb            # Scikit-learn pipelines & linear model experiments
├── experiments.md                # Chronological log of modeling experiments and MAE results
└── README.md                     # Project overview
```

## Workflow Summary

1. **EDA (`notebooks/EDA.ipynb`)**
   - Verified `train` (27,763 rows) and `test` (6,941 rows) share matching schemas and missingness patterns with 0 ID overlap.
   - Found `rent` ranges from 50 to 25,000 BHD (median 450, skewness 13.25), `bathrooms`/`bedrooms`/`area_sqm` correlate strongest with `log1p(rent)`, and `area_sqm <= 10` contains placeholder errors.
   - Identified 100%-empty and zero-variance columns to drop, plus strong signals in `amenities`, `title` keywords, and location columns.

2. **Data Cleaning (`notebooks/data_cleaninig.ipynb`)**
   - Extracted features before dropping raw text/dates: `has_geo_meta`, `title_*` keyword flags, `amenity_count` + top amenity flags, `listing_year`/`listing_month`, and `area_per_bedroom`.
   - Fixed invalid `area_sqm <= 10` values and imputed missing `bedrooms`, `bathrooms`, `latitude`, and `longitude` using **training-set medians only** to avoid data leakage.
   - Filled `plot_size_sqm` with `0` (not applicable to apartments), missing categoricals with `'unknown'`, missing `location` from `area`/`city`, and dropped empty/constant/raw columns (leaving 0 nulls in both tables).

3. **Modeling (`notebooks/modeling.ipynb`)**
   - Split cleaned training data 80/20 into `X_train, X_test, y_train, y_test` (`random_state=42`) and evaluated using **MAE** (`mean_absolute_error`).
   - Built scikit-learn `Pipeline` + `ColumnTransformer` comparing `StandardScaler` vs `PowerTransformer`, `OneHotEncoder(min_frequency=5)`, `np.log1p(y_train)` / `np.expm1`, and `LinearRegression`, `Ridge`, and `Lasso`.
   - Best validation **MAE = 113.67 BHD** using `PowerTransformer`, `OneHotEncoder(min_frequency=5)`, `Ridge(alpha=0.1)`, and `np.log1p`/`np.expm1` (see `experiments.md` for all runs).
