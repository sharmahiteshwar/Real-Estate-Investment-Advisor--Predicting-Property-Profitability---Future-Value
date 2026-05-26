from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from real_estate_advisor.config import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, RANDOM_STATE
from real_estate_advisor.features import add_training_targets


@dataclass(frozen=True)
class TrainingResult:
    bundle: dict
    metrics: dict[str, float]


def train_models(raw_df: pd.DataFrame) -> TrainingResult:
    data = add_training_targets(raw_df)
    X = data[FEATURES]
    y_value = data["Future_Value_5Y_Lakhs"]
    y_quality = data["Good_Investment"]

    X_train, X_test, y_value_train, y_value_test, y_quality_train, y_quality_test = train_test_split(
        X,
        y_value,
        y_quality,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_quality,
    )

    regressor, regression_board = _fit_regression_candidates(X_train, X_test, y_value_train, y_value_test)
    classifier, classification_board = _fit_classification_candidates(X_train, X_test, y_quality_train, y_quality_test)

    best_regression = regression_board[0]
    best_classification = classification_board[0]
    metrics = {
        "future_value_mae_lakhs": best_regression["mae_lakhs"],
        "future_value_rmse_lakhs": best_regression["rmse_lakhs"],
        "future_value_r2": best_regression["r2"],
        "investment_accuracy": best_classification["accuracy"],
        "investment_precision": best_classification["precision"],
        "investment_recall": best_classification["recall"],
        "investment_roc_auc": best_classification["roc_auc"],
    }

    bundle = {
        "regressor": regressor,
        "classifier": classifier,
        "features": FEATURES,
        "metrics": metrics,
        "leaderboard": {
            "regression": regression_board,
            "classification": classification_board,
        },
        "reference": _reference_data(data),
    }
    return TrainingResult(bundle=bundle, metrics=metrics)


def _fit_regression_candidates(X_train, X_test, y_train, y_test):
    candidates = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=70, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=70, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Hist Gradient Boosting Regressor": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.08, random_state=RANDOM_STATE
        ),
    }
    leaderboard = []
    best_model = None
    best_mae = float("inf")

    for name, estimator in candidates.items():
        model = Pipeline(steps=[("preprocess", _preprocessor()), ("model", clone(estimator))])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        row = {
            "model": name,
            "mae_lakhs": mae,
            "rmse_lakhs": float(np.sqrt(mean_squared_error(y_test, preds))),
            "r2": float(r2_score(y_test, preds)),
        }
        leaderboard.append(row)
        if mae < best_mae:
            best_mae = mae
            best_model = model

    return best_model, sorted(leaderboard, key=lambda item: item["mae_lakhs"])


def _fit_classification_candidates(X_train, X_test, y_train, y_test):
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=80, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Extra Trees Classifier": ExtraTreesClassifier(
            n_estimators=80, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Hist Gradient Boosting Classifier": HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.08, random_state=RANDOM_STATE
        ),
    }
    leaderboard = []
    best_model = None
    best_auc = -1.0

    for name, estimator in candidates.items():
        model = Pipeline(steps=[("preprocess", _preprocessor()), ("model", clone(estimator))])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        row = {
            "model": name,
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
        }
        leaderboard.append(row)
        if row["roc_auc"] > best_auc:
            best_auc = row["roc_auc"]
            best_model = model

    return best_model, sorted(leaderboard, key=lambda item: item["roc_auc"], reverse=True)


def _preprocessor() -> ColumnTransformer:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=20)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _reference_data(data: pd.DataFrame) -> dict:
    return {
        "states": sorted(data["State"].dropna().unique().tolist()),
        "cities_by_state": {
            state: sorted(group["City"].dropna().unique().tolist())
            for state, group in data.groupby("State", sort=True)
        },
        "localities_by_city": {
            city: sorted(group["Locality"].dropna().unique().tolist())[:150]
            for city, group in data.groupby("City", sort=True)
        },
        "property_types": sorted(data["Property_Type"].dropna().unique().tolist()),
        "furnished_statuses": sorted(data["Furnished_Status"].dropna().unique().tolist()),
        "transport_levels": sorted(data["Public_Transport_Accessibility"].dropna().unique().tolist()),
        "yes_no": ["Yes", "No"],
        "facings": sorted(data["Facing"].dropna().unique().tolist()),
        "owner_types": sorted(data["Owner_Type"].dropna().unique().tolist()),
        "availability_statuses": sorted(data["Availability_Status"].dropna().unique().tolist()),
        "amenities": sorted(
            {
                amenity.strip()
                for value in data["Amenities"].dropna().astype(str)
                for amenity in value.split(",")
                if amenity.strip()
            }
        ),
        "city_market": data.groupby(["State", "City"], sort=True)
        .agg(
            median_price_lakhs=("Price_in_Lakhs", "median"),
            median_ppsf=("Price_per_SqFt", "median"),
            median_roi_5y=("Expected_ROI_5Y_Pct", "median"),
            listings=("ID", "count"),
        )
        .reset_index()
        .to_dict(orient="records"),
    }
