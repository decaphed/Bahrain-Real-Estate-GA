# Bahrain Real Estate Rental Price Prediction

General Assembly Project 3 — predicting monthly rental prices (`rent` in BHD) in Bahrain using PropertyFinder listings.

## Repo Structure

```text
├── data/
│   ├── data_raw/            # train.csv, test.csv, sample_submission.csv
│   ├── data_clean/          # train_clean.csv, test_clean.csv
│   └── data_submissions/    # Kaggle submission CSVs
├── notebooks/
│   ├── EDA.ipynb
│   ├── data_cleaninig.ipynb
│   ├── linearregression.ipynb
│   ├── decessiontree.ipynb
│   ├── randomforestreg.ipynb
│   ├── stacking_model.ipynb
│   ├── catboost_stacking.ipynb
│   └── kfold_cv_xgboost.ipynb
├── experiments.md           # Log of models and MAE scores
└── README.md                # Project overview
```

## Summary
- **Data:** `27,763` training rows and `6,941` test rows (`rent` median `450` BHD, heavily right-skewed).
- **Cleaning (`notebooks/data_cleaninig.ipynb`):** Dropped empty/constant/raw columns, fixed invalid `area_sqm <= 10`, filled missing values using train medians only, and added `has_geo_meta`, `title_*` flags, `amenity_count` + top amenity flags, `listing_year`/`listing_month`, and `area_per_bedroom`.
- **Best result so far:** `stacking_model.ipynb` (**XGBoost + KNN** stack on `log1p(rent)`) — **95.90** validation MAE / **93.93** Kaggle MAE.
- See [experiments.md](experiments.md) for all model scores.
