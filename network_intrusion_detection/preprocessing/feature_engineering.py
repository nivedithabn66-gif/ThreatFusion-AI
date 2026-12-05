"""Feature extraction, correlation analysis, Random Forest importance, and feature selection."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

from src.config import CANDIDATE_PRIORITY_FEATURES, RANDOM_STATE

logger = logging.getLogger(__name__)


def get_available_priority_features(columns: List[str]) -> List[str]:
    """Return candidate priority features that actually exist in the dataset."""
    col_set = set(columns)
    return [f for f in CANDIDATE_PRIORITY_FEATURES if f in col_set]


def compute_high_correlation_pairs(
    X_train: pd.DataFrame,
    threshold: float = 0.95,
    max_rows_sample: int = 200_000,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, List[Tuple[str, str, float]]]:
    """Compute correlation matrix on a training-only sample and list highly correlated pairs."""
    if len(X_train) > max_rows_sample:
        sample_df = X_train.sample(n=max_rows_sample, random_state=random_state)
    else:
        sample_df = X_train

    num_df = sample_df.select_dtypes(include=[np.number])
    corr_matrix = num_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    high_pairs: List[Tuple[str, str, float]] = []
    for col in upper.columns:
        high_rows = upper.index[upper[col] >= threshold].tolist()
        for row in high_rows:
            high_pairs.append((row, col, round(float(upper.loc[row, col]), 4)))

    high_pairs.sort(key=lambda x: x[2], reverse=True)
    return corr_matrix, high_pairs


def compute_rf_feature_importance(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    max_rows_sample: int = 250_000,
    n_estimators: int = 100,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Fit a Random Forest on training data (or stratified training subsample) to rank features."""
    if len(X_train) > max_rows_sample:
        # Stratified subsample from training set only
        rng = np.random.default_rng(random_state)
        idx = []
        unique_classes, counts = np.unique(y_train, return_counts=True)
        for cls, cnt in zip(unique_classes, counts):
            cls_idx = np.where(y_train == cls)[0]
            take = max(1, int(round(max_rows_sample * (cnt / len(y_train)))))
            take = min(take, len(cls_idx))
            idx.append(rng.choice(cls_idx, size=take, replace=False))
        sel_idx = np.concatenate(idx)
        X_sub = X_train.iloc[sel_idx]
        y_sub = y_train[sel_idx]
    else:
        X_sub = X_train
        y_sub = y_train

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=20,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    rf.fit(X_sub, y_sub)

    imp_df = pd.DataFrame(
        {
            "feature": list(X_train.columns),
            "importance": rf.feature_importances_,
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp_df


def select_features(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    use_select_from_model: bool = True,
    threshold: str | float = "median",
    min_features: int = 20,
    max_features: int = 45,
    random_state: int = RANDOM_STATE,
) -> Tuple[List[str], pd.DataFrame]:
    """Select an ordered list of informative features using training data only.

    Returns:
        (selected_feature_names, importance_dataframe)
    """
    imp_df = compute_rf_feature_importance(X_train, y_train, random_state=random_state)

    if not use_select_from_model:
        selected = list(X_train.columns)
        return selected, imp_df

    # Use SelectFromModel with a lightweight RF on the stratified training subsample
    max_rows_sample = 200_000
    if len(X_train) > max_rows_sample:
        rng = np.random.default_rng(random_state)
        idx = []
        unique_classes, counts = np.unique(y_train, return_counts=True)
        for cls, cnt in zip(unique_classes, counts):
            cls_idx = np.where(y_train == cls)[0]
            take = max(1, int(round(max_rows_sample * (cnt / len(y_train)))))
            take = min(take, len(cls_idx))
            idx.append(rng.choice(cls_idx, size=take, replace=False))
        sel_idx = np.concatenate(idx)
        X_sub = X_train.iloc[sel_idx]
        y_sub = y_train[sel_idx]
    else:
        X_sub = X_train
        y_sub = y_train

    selector_rf = RandomForestClassifier(
        n_estimators=80,
        max_depth=18,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    selector = SelectFromModel(estimator=selector_rf, threshold=threshold)
    selector.fit(X_sub, y_sub)
    mask = selector.get_support()
    selected = [col for col, keep in zip(X_train.columns, mask) if keep]

    # Enforce min/max bounds using ranked importances if needed
    if len(selected) < min_features:
        selected = imp_df["feature"].head(min(min_features, len(imp_df))).tolist()
    elif len(selected) > max_features:
        selected = imp_df["feature"].head(max_features).tolist()

    # Preserve canonical column order from X_train
    selected_set = set(selected)
    ordered_selected = [c for c in X_train.columns if c in selected_set]
    logger.info("Selected %d features out of %d.", len(ordered_selected), X_train.shape[1])
    return ordered_selected, imp_df


def validate_feature_consistency(
    df: pd.DataFrame,
    expected_features: List[str],
) -> pd.DataFrame:
    """Validate that all expected features exist and return DataFrame in exact feature order."""
    missing = [f for f in expected_features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return df[expected_features].copy()
