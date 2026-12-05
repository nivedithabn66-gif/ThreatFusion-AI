"""Data cleaning, EDA diagnostics, and leakage-free Scikit-learn preprocessing pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import MULTICLASS_CONSOLIDATION_MAP, TARGET_COL

logger = logging.getLogger(__name__)

METADATA_COLS = {"source_file", "capture_day"}


@dataclass
class CleaningReport:
    """Tracks record and column counts across every cleaning stage."""

    initial_rows: int = 0
    initial_cols: int = 0
    inf_values_replaced: int = 0
    missing_rows_dropped: int = 0
    duplicate_rows_dropped: int = 0
    final_rows: int = 0
    constant_cols_removed: List[str] = field(default_factory=list)
    duplicate_cols_removed: List[str] = field(default_factory=list)
    invalid_negative_fixes: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_rows": int(self.initial_rows),
            "initial_cols": int(self.initial_cols),
            "inf_values_replaced": int(self.inf_values_replaced),
            "missing_rows_dropped": int(self.missing_rows_dropped),
            "duplicate_rows_dropped": int(self.duplicate_rows_dropped),
            "final_rows": int(self.final_rows),
            "rows_removed_total": int(self.initial_rows - self.final_rows),
            "pct_rows_retained": round(100.0 * self.final_rows / max(self.initial_rows, 1), 4),
            "constant_cols_removed": self.constant_cols_removed,
            "duplicate_cols_removed": self.duplicate_cols_removed,
            "invalid_negative_fixes": self.invalid_negative_fixes,
        }


def compute_eda_summary(df: pd.DataFrame, target_col: str = TARGET_COL) -> Dict[str, Any]:
    """Compute comprehensive EDA statistics on the raw/combined DataFrame."""
    feature_cols = [c for c in df.columns if c != target_col and c not in METADATA_COLS]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    missing_per_col = df[feature_cols].isna().sum()
    missing_cols = {k: int(v) for k, v in missing_per_col[missing_per_col > 0].items()}

    pos_inf_total = 0
    neg_inf_total = 0
    inf_cols: Dict[str, Dict[str, int]] = {}
    for c in num_cols:
        vals = df[c].to_numpy()
        p_inf = int(np.isposinf(vals).sum())
        n_inf = int(np.isneginf(vals).sum())
        if p_inf > 0 or n_inf > 0:
            inf_cols[c] = {"pos_inf": p_inf, "neg_inf": n_inf}
            pos_inf_total += p_inf
            neg_inf_total += n_inf

    dup_count = int(df.duplicated().sum())
    label_counts = {str(k): int(v) for k, v in df[target_col].value_counts().items()}
    benign_count = label_counts.get("BENIGN", 0)
    attack_count = int(len(df) - benign_count)

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_features": len(feature_cols),
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "total_missing_cells": int(missing_per_col.sum()),
        "columns_with_missing": missing_cols,
        "pos_inf_total": pos_inf_total,
        "neg_inf_total": neg_inf_total,
        "columns_with_inf": inf_cols,
        "duplicate_rows": dup_count,
        "unique_labels": list(label_counts.keys()),
        "label_distribution": label_counts,
        "benign_count": benign_count,
        "attack_count": attack_count,
        "benign_pct": round(100.0 * benign_count / max(len(df), 1), 2),
        "attack_pct": round(100.0 * attack_count / max(len(df), 1), 2),
    }


def clean_dataset_records(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    drop_duplicates: bool = True,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Perform row-level deterministic cleaning (inf -> NaN, drop NaN, drop duplicates).

    Note: This performs only row-level stateless cleaning so it does not leak distribution
    statistics across train/val/test splits.
    """
    report = CleaningReport(initial_rows=len(df), initial_cols=df.shape[1])
    cleaned = df.copy()

    # Coerce any non-numeric feature columns (excluding metadata/target) if they contain numeric strings
    feature_cols = [c for c in cleaned.columns if c != target_col and c not in METADATA_COLS]
    for col in feature_cols:
        if cleaned[col].dtype == object:
            coerced = pd.to_numeric(cleaned[col], errors="coerce")
            if coerced.notna().sum() >= 0.9 * cleaned[col].notna().sum():
                cleaned[col] = coerced.astype(np.float32)

    # Replace +/- inf with NaN
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(cleaned[c])]
    inf_count = 0
    for col in num_cols:
        vals = cleaned[col].to_numpy()
        mask = np.isinf(vals)
        cnt = int(mask.sum())
        if cnt > 0:
            inf_count += cnt
            cleaned[col] = cleaned[col].replace([np.inf, -np.inf], np.nan)
    report.inf_values_replaced = inf_count

    # Drop rows with missing values in features or target
    before_na = len(cleaned)
    cleaned = cleaned.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    report.missing_rows_dropped = before_na - len(cleaned)

    # Drop exact duplicate rows (excluding metadata columns if present)
    if drop_duplicates:
        before_dup = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=feature_cols + [target_col]).reset_index(drop=True)
        report.duplicate_rows_dropped = before_dup - len(cleaned)

    report.final_rows = len(cleaned)
    return cleaned, report


def identify_redundant_columns(X_train: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Identify constant (zero-variance) and exact-duplicate columns using TRAINING data only."""
    constant_cols: List[str] = []
    for col in X_train.columns:
        if X_train[col].nunique(dropna=False) <= 1:
            constant_cols.append(col)

    remaining = [c for c in X_train.columns if c not in constant_cols]
    duplicate_cols: List[str] = []
    seen_hashes: Dict[int, List[str]] = {}
    for col in remaining:
        # Hash column values on training set for fast exact-duplicate detection
        col_hash = int(pd.util.hash_pandas_object(X_train[col], index=False).sum())
        matched = False
        for candidate in seen_hashes.get(col_hash, []):
            if X_train[col].equals(X_train[candidate]):
                duplicate_cols.append(col)
                matched = True
                break
        if not matched:
            seen_hashes.setdefault(col_hash, []).append(col)

    return constant_cols, duplicate_cols


def map_binary_labels(y: pd.Series) -> np.ndarray:
    """Map raw labels to binary targets: 0 = BENIGN, 1 = ATTACK."""
    return np.where(y.astype(str).str.strip() == "BENIGN", 0, 1).astype(np.int64)


def map_multiclass_labels(
    y: pd.Series,
    consolidation_map: Optional[Dict[str, str]] = None,
) -> pd.Series:
    """Map raw CIC-IDS2017 labels to consolidated attack categories, preserving unmapped labels."""
    mapping = consolidation_map or MULTICLASS_CONSOLIDATION_MAP
    cleaned = y.astype(str).str.strip()
    return cleaned.map(lambda lbl: mapping.get(lbl, lbl))


def build_preprocessing_pipeline(
    numerical_features: List[str],
    categorical_features: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build an unfitted Scikit-learn ColumnTransformer for numerical & categorical features."""
    categorical_features = categorical_features or []

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    transformers = [("num", num_pipeline, numerical_features)]
    if categorical_features:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")
