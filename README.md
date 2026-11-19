# Progree ML Task 2: Predictive Linear Regression Pipeline

A scikit-learn pipeline that predicts the median house value of California districts with Ridge regression. It covers mean imputation, feature scaling and categorical encoding, tunes the regularization strength with 5-fold cross-validation, and logs R² and RMSE.

**Intern:** Omar Hatem Mohamed Emam

**Program:** Progree Remote Machine Learning Internship, 5 November – 5 December 2026

## Results

| Model | CV RMSE (5-fold) | CV R² | Test RMSE | Test R² |
|---|---|---|---|---|
| Mean baseline | $115,699 | ≈ 0 | $114,165 | ≈ 0 |
| Linear regression (no penalty) | $69,241 | 0.642 | $67,330 | 0.652 |
| **Ridge, alpha = 25.1 (final model)** | **$69,236** | **0.642** | **$67,479** | **0.651** |

On the held-out test set (4,128 districts) the final Ridge model explains about 65% of the variance in house values, with an RMSE of $67,479 and an MAE of $49,810, and it cuts the error of a mean predictor by about 41%. Ridge and plain linear regression score almost the same because there are 16,512 training rows for only 13 features. Here the penalty mainly stabilizes the coefficients of four strongly correlated count columns.

![Predicted vs actual values and residuals on the test set](figures/05_predicted_vs_actual.png)

## Task requirements

| Requirement | Where it is done |
|---|---|
| Ingest a standard dataset into Python | California Housing, loaded into a pandas DataFrame and modelled with scikit-learn |
| Mean imputation | `SimpleImputer(strategy="mean")` fills the 207 missing `total_bedrooms` values |
| Feature scaling | `StandardScaler` on the 8 numeric columns |
| Categorical encoding | `OneHotEncoder` on `ocean_proximity` (5 categories) |
| Regularized linear model | `Ridge`, with alpha tuned by `GridSearchCV` (5-fold) |
| Log R² and RMSE | `results/train.log`, `results/metrics.json`, `results/model_comparison.csv` |

## Dataset

California Housing, 1990 U.S. census: 20,640 districts (census block groups), 9 features and the target `median_house_value` in US dollars. This is the version distributed with Aurélien Géron's *Hands-On Machine Learning*. Unlike the copy bundled with `sklearn.datasets.fetch_california_housing`, it keeps the text column `ocean_proximity` and has real missing values, which the imputation and encoding steps need. A copy is stored in `data/housing.csv`, and the code downloads it again if the file is missing.

Two points about the data:

- `total_bedrooms` is missing for 207 districts (1.0%).
- House values were capped at $500,001, and 965 districts (4.7%) sit at the cap.

![Median house value by location](figures/02_price_map.png)

## Pipeline

```mermaid
flowchart LR
    A["housing.csv<br/>20,640 districts"] --> B["Stratified split<br/>80% train / 20% test"]
    B --> C
    subgraph P["scikit-learn Pipeline, tuned with 5-fold GridSearchCV"]
        C{{"ColumnTransformer"}}
        C -- "8 numeric columns" --> D["SimpleImputer<br/>(mean)"] --> E["StandardScaler"]
        C -- "ocean_proximity" --> F["OneHotEncoder"]
        E --> G["Ridge"]
        F --> G
    end
    G --> H["Test set<br/>R², RMSE, MAE"]
```

Every preprocessing step is part of the pipeline, so it is fitted on training data only. During cross-validation the imputer and the scaler are refitted in each fold, which keeps the validation data out of training. The fitted pipeline is saved as a single object and accepts raw rows, missing values and text included, at prediction time.

## Choosing alpha

![Cross-validated error and coefficient paths across alpha values](figures/04_alpha_tuning.png)

Cross-validated RMSE is flat from alpha = 0.001 to about 60 and rises after that; alpha = 25.1 gave the lowest value. The right panel shows the coefficient paths. As alpha grows, Ridge pulls the four correlated count features (`total_rooms`, `total_bedrooms`, `population`, `households`; r = 0.86 to 0.98) toward zero and toward each other.

## What drives the predictions

![Ridge coefficients](figures/06_ridge_coefficients.png)

Median income has the largest effect: one standard deviation more income (about $19,000) adds about $73,600 to the predicted value, with the other features held fixed. Among the location categories, inland districts get the largest reduction.

## Limitations

- The capped target hides values above $500,001, and the model under-predicts many of the capped districts.
- Errors grow with price, and 11 of the 4,128 test districts receive a negative prediction because a linear model has no lower bound.
- A log-transformed target, ratio features such as rooms per household, or a tree-based model would be the next things to try.

## Repository structure

```
Progree-ML-Task2-Ridge-Regression/
├── Task2_Ridge_Regression.ipynb   # full walkthrough with outputs and figures
├── src/
│   └── train.py                   # command-line training script with logging
├── data/
│   └── housing.csv                # California Housing (Géron version)
├── figures/                       # PNG figures produced by the notebook
├── models/
│   └── ridge_pipeline.joblib      # fitted preprocessing + Ridge pipeline
├── results/
│   ├── metrics.json               # R², RMSE and MAE for CV, train and test
│   ├── model_comparison.csv       # baselines vs Ridge
│   └── train.log                  # log written by src/train.py
├── requirements.txt
└── README.md
```

## How to run

Clone or download the repository, then run from its root folder:

```bash
pip install -r requirements.txt

# tune, evaluate, log the metrics and save the model
python src/train.py

# or work through the notebook
jupyter notebook Task2_Ridge_Regression.ipynb
```

Results are reproducible with the fixed random seed (42). Tested with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3 and Matplotlib 3.11.2.

## Using the saved model

```python
import joblib
import pandas as pd

model = joblib.load("models/ridge_pipeline.joblib")
district = pd.DataFrame([{
    "longitude": -122.23, "latitude": 37.88, "housing_median_age": 41,
    "total_rooms": 880, "total_bedrooms": None, "population": 322,
    "households": 126, "median_income": 8.3252, "ocean_proximity": "NEAR BAY",
}])
print(model.predict(district))  # the missing total_bedrooms value is filled by the pipeline
```

The model file was saved with scikit-learn 1.9.1; load it with the same version.

## Acknowledgements

- Progree, for the internship tasks.
- Data: Pace, R. K. and Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291–297. The version with `ocean_proximity` comes from Aurélien Géron's [handson-ml2](https://github.com/ageron/handson-ml2) repository.
