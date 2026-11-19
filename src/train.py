"""Train the Task 2 Ridge regression pipeline on California Housing and log its metrics.

Run from the repository root:

    python src/train.py

The script loads data/housing.csv (downloading it on first use), splits it 80/20
stratified by income band, tunes the Ridge penalty with 5-fold cross-validation,
compares the tuned model with two baselines and writes:

    results/train.log             run log (also printed to the console)
    results/metrics.json          R², RMSE and MAE for cross-validation, training and test sets
    results/model_comparison.csv  mean baseline vs linear regression vs Ridge
    models/ridge_pipeline.joblib  fitted preprocessing + Ridge pipeline
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
TARGET = "median_house_value"
NUMERIC = ["longitude", "latitude", "housing_median_age", "total_rooms",
           "total_bedrooms", "population", "households", "median_income"]
CATEGORICAL = ["ocean_proximity"]
ALPHAS = np.logspace(-3, 4, 36)
SCORING = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}

log = logging.getLogger("train")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the Ridge regression pipeline.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "housing.csv", help="path to housing.csv")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results", help="where to write logs and metrics")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "ridge_pipeline.joblib")
    parser.add_argument("--test-size", type=float, default=0.2, help="share of rows held out for testing")
    parser.add_argument("--folds", type=int, default=5, help="number of cross-validation folds")
    parser.add_argument("--seed", type=int, default=42, help="random seed for the split and the folds")
    return parser.parse_args(argv)


def setup_logging(log_file: Path) -> None:
    """Send log records to the console and to results/train.log."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    log.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(log_file, mode="w", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def load_housing(path: Path) -> pd.DataFrame:
    """Read the local copy of the data; download and cache it on first use."""
    if path.exists():
        return pd.read_csv(path)
    df = pd.read_csv(DATA_URL)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Mean imputation + standard scaling for numeric columns, one-hot encoding for the text column."""
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="mean")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer(
        [("num", numeric_steps, NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        verbose_feature_names_out=False,
    )


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 1),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 1),
    }


def relative(path: Path) -> str:
    """Show paths relative to the repository root in the log."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv=None) -> dict:
    args = parse_args(argv)
    setup_logging(args.results_dir / "train.log")

    housing = load_housing(args.data)
    missing = housing.isna().sum()
    log.info(f"Loaded {len(housing):,} rows x {housing.shape[1]} columns from {relative(args.data)}")
    log.info("Missing values: " + ", ".join(f"{col}={n}" for col, n in missing[missing > 0].items()))

    X = housing.drop(columns=TARGET)
    y = housing[TARGET]
    income_band = pd.cut(housing["median_income"], bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf], labels=[1, 2, 3, 4, 5])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=income_band, random_state=args.seed
    )
    log.info(f"Split: {len(X_train):,} training / {len(X_test):,} test rows "
             f"(stratified by income band, seed {args.seed})")

    # Tune alpha; the imputer and scaler are refitted inside every fold
    cv = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    pipeline = Pipeline([("preprocess", build_preprocessor()), ("model", Ridge())])
    search = GridSearchCV(pipeline, {"model__alpha": ALPHAS}, scoring=SCORING, refit="rmse", cv=cv)
    search.fit(X_train, y_train)

    best = search.best_index_
    best_alpha = search.best_params_["model__alpha"]
    cv_summary = {
        "rmse_mean": -search.cv_results_["mean_test_rmse"][best],
        "rmse_sd": search.cv_results_["std_test_rmse"][best],
        "r2_mean": search.cv_results_["mean_test_r2"][best],
        "r2_sd": search.cv_results_["std_test_r2"][best],
    }
    log.info(f"Grid search: {len(ALPHAS)} alpha values from {ALPHAS[0]:g} to {ALPHAS[-1]:g}, {args.folds}-fold CV")
    log.info(f"Best alpha = {best_alpha:.2f} | CV RMSE = {cv_summary['rmse_mean']:,.0f} ± {cv_summary['rmse_sd']:,.0f} "
             f"| CV R2 = {cv_summary['r2_mean']:.4f} ± {cv_summary['r2_sd']:.4f}")

    # Same preprocessing, same folds, same test set for the two baselines
    candidates = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression (no penalty)": LinearRegression(),
        f"Ridge (alpha = {best_alpha:.1f})": Ridge(alpha=best_alpha),
    }
    rows = []
    for name, estimator in candidates.items():
        model = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING)
        test = regression_metrics(y_test, model.fit(X_train, y_train).predict(X_test))
        rows.append({
            "model": name,
            "cv_rmse_mean": round(float(-scores["test_rmse"].mean()), 1),
            "cv_rmse_sd": round(float(scores["test_rmse"].std()), 1),
            "cv_r2_mean": round(float(scores["test_r2"].mean()), 4),
            "cv_r2_sd": round(float(scores["test_r2"].std()), 4),
            "test_rmse": test["rmse"],
            "test_r2": test["r2"],
            "test_mae": test["mae"],
        })
        log.info(f"{name:<31} | CV RMSE {rows[-1]['cv_rmse_mean']:>9,.0f} | "
                 f"test RMSE {test['rmse']:>9,.0f} | test R2 {test['r2']:.4f}")

    final_model = search.best_estimator_  # refitted on the full training set with the best alpha
    metrics = {
        "task": "Progree ML Task 2: Ridge regression on California Housing",
        "target": TARGET,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "random_state": args.seed,
        "best_alpha": round(float(best_alpha), 4),
        f"cv_{args.folds}fold": {k: round(float(v), 1 if k.startswith("rmse") else 4) for k, v in cv_summary.items()},
        "train": regression_metrics(y_train, final_model.predict(X_train)),
        "test": regression_metrics(y_test, final_model.predict(X_test)),
        "scikit_learn_version": sklearn.__version__,
    }
    for split in ("train", "test"):
        m = metrics[split]
        log.info(f"Final Ridge, {split:<5} | R2 = {m['r2']:.4f} | RMSE = {m['rmse']:,.0f} | MAE = {m['mae']:,.0f}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(args.results_dir / "model_comparison.csv", index=False)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, args.model_path)
    log.info(f"Saved {relative(args.results_dir / 'metrics.json')}, "
             f"{relative(args.results_dir / 'model_comparison.csv')} and {relative(args.model_path)}")
    return metrics


if __name__ == "__main__":
    main()
