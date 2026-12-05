"""End-to-end training pipeline for ThreatFusion AI Network Intrusion Detection System."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# Ensure module root is importable when executed as a script
MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from evaluation.evaluation import evaluate_binary_predictions, evaluate_multiclass_predictions
from evaluation.visualizations import (
    plot_classwise_performance,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_pr_curves,
    plot_roc_curves,
)
from preprocessing.data_cleaning import (
    METADATA_COLS,
    build_preprocessing_pipeline,
    clean_dataset_records,
    compute_eda_summary,
    identify_redundant_columns,
    map_binary_labels,
    map_multiclass_labels,
)
from preprocessing.data_loader import load_cicids2017_dataset
from preprocessing.feature_engineering import get_available_priority_features, select_features
from src.config import (
    BINARY_CLASS_NAMES,
    DEFAULT_RISK_THRESHOLDS,
    EVALUATION_METRICS_FILE,
    LABEL_MAPPING_FILE,
    MODEL_CONFIG_FILE,
    MODEL_VERSION_BINARY_RF,
    MODEL_VERSION_BINARY_XGB,
    MODEL_VERSION_MULTICLASS,
    MODELS_DIR,
    MULTICLASS_MODEL_FILE,
    PREPROCESSING_PIPELINE_FILE,
    RANDOM_FOREST_BINARY_FILE,
    RANDOM_STATE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SELECTED_FEATURES_FILE,
    TARGET_COL,
    TEST_SIZE,
    TRAIN_SIZE,
    VAL_SIZE,
    XGBOOST_BINARY_FILE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("nids.train")


def _get_positive_proba(model: Any, X: np.ndarray) -> np.ndarray:
    """Safely extract probability of the positive class (1 = ATTACK)."""
    probs = model.predict_proba(X)
    classes_list = list(getattr(model, "classes_", []))
    if 1 in classes_list:
        return probs[:, classes_list.index(1)]
    if probs.shape[1] == 2:
        return probs[:, 1]
    return np.zeros(len(X), dtype=np.float32)


def split_dataset_stratified(
    X: pd.DataFrame,
    y_bin: np.ndarray,
    y_mc: np.ndarray,
    train_size: float = TRAIN_SIZE,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform 70/15/15 stratified train/validation/test split before any learned preprocessing."""
    assert abs((train_size + val_size + test_size) - 1.0) < 1e-6

    # Stratify on multiclass target so rare attack categories appear in all splits
    X_train, X_temp, yb_train, yb_temp, ym_train, ym_temp = train_test_split(
        X,
        y_bin,
        y_mc,
        train_size=train_size,
        stratify=y_mc,
        random_state=random_state,
    )
    rel_test = test_size / (val_size + test_size)
    X_val, X_test, yb_val, yb_test, ym_val, ym_test = train_test_split(
        X_temp,
        yb_temp,
        ym_temp,
        test_size=rel_test,
        stratify=ym_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, yb_train, yb_val, yb_test, ym_train, ym_val, ym_test


def evaluate_capture_day_generalization(
    df_cleaned: pd.DataFrame,
    selected_features: List[str],
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Investigate capture-day-based splitting on binary intrusion detection to assess cross-day generalization."""
    if "capture_day" not in df_cleaned.columns:
        return {"status": "skipped", "reason": "capture_day metadata not available"}

    # Hold out Friday traffic (contains DDoS, PortScan, Bot, plus Benign) to test cross-day binary generalization
    train_mask = df_cleaned["capture_day"] != "Friday"
    test_mask = df_cleaned["capture_day"] == "Friday"

    if train_mask.sum() < 100 or test_mask.sum() < 100:
        return {"status": "skipped", "reason": "insufficient rows across capture days"}

    X_tr = df_cleaned.loc[train_mask, selected_features]
    y_tr = map_binary_labels(df_cleaned.loc[train_mask, TARGET_COL])
    X_te = df_cleaned.loc[test_mask, selected_features]
    y_te = map_binary_labels(df_cleaned.loc[test_mask, TARGET_COL])

    # Subsample training for fast diagnostic check
    if len(X_tr) > 300_000:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_tr), size=300_000, replace=False)
        X_tr = X_tr.iloc[idx]
        y_tr = y_tr[idx]

    pipe = build_preprocessing_pipeline(selected_features)
    X_tr_proc = pipe.fit_transform(X_tr).astype(np.float32)
    X_te_proc = pipe.transform(X_te).astype(np.float32)

    rf = RandomForestClassifier(
        n_estimators=50,
        max_depth=20,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    rf.fit(X_tr_proc, y_tr)
    y_pred = rf.predict(X_te_proc)
    y_prob = rf.predict_proba(X_te_proc)[:, 1]
    metrics = evaluate_binary_predictions(y_te, y_pred, y_prob)
    return {
        "status": "completed",
        "train_days": sorted(df_cleaned.loc[train_mask, "capture_day"].unique().tolist()),
        "test_days": ["Friday"],
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "metrics": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "macro_f1": metrics["macro_f1"],
            "fpr": metrics["fpr"],
            "fnr": metrics["fnr"],
        },
        "note": (
            "Cross-day binary evaluation highlights domain shift when unseen attack types "
            "(DDoS/PortScan/Bot) appear only on the held-out capture day."
        ),
    }


def train_and_evaluate_pipeline(
    raw_dir: Path | str = RAW_DATA_DIR,
    models_dir: Path | str = MODELS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    nrows_per_file: Optional[int] = None,
    use_select_from_model: bool = True,
    run_capture_day_check: bool = True,
) -> Dict[str, Any]:
    """Execute the complete NIDS training, validation, testing, and artifact saving pipeline."""
    t_start = time.time()
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    logger.info("Loading CIC-IDS2017 CSV files from %s ...", raw_dir)
    raw_df = load_cicids2017_dataset(
        raw_dir=raw_dir,
        nrows_per_file=nrows_per_file,
        include_source_metadata=True,
        optimize_memory=True,
    )
    eda_summary = compute_eda_summary(raw_df)
    with open(reports_path / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # 2. Deterministic row-level cleaning (no cross-sample leakage)
    logger.info("Cleaning dataset records (inf -> NaN, drop NaN, drop duplicates)...")
    cleaned_df, cleaning_report = clean_dataset_records(raw_df, drop_duplicates=True)
    del raw_df

    feature_cols = [c for c in cleaned_df.columns if c != TARGET_COL and c not in METADATA_COLS]
    X_all = cleaned_df[feature_cols]
    y_bin_all = map_binary_labels(cleaned_df[TARGET_COL])
    y_mc_str = map_multiclass_labels(cleaned_df[TARGET_COL])

    label_encoder = LabelEncoder()
    y_mc_all = label_encoder.fit_transform(y_mc_str)
    mc_class_names = list(label_encoder.classes_)
    logger.info("Multiclass classes (%d): %s", len(mc_class_names), mc_class_names)

    # 3. Stratified 70 / 15 / 15 split BEFORE any learned preprocessing
    logger.info("Splitting dataset (70%% train / 15%% val / 15%% test)...")
    (
        X_train,
        X_val,
        X_test,
        yb_train,
        yb_val,
        yb_test,
        ym_train,
        ym_val,
        ym_test,
    ) = split_dataset_stratified(X_all, y_bin_all, y_mc_all)
    logger.info("Split sizes -> Train: %d, Val: %d, Test: %d", len(X_train), len(X_val), len(X_test))

    # 4. Identify constant and duplicate columns on TRAINING set only
    const_cols, dup_cols = identify_redundant_columns(X_train)
    cols_to_drop = set(const_cols + dup_cols)
    cleaning_report.constant_cols_removed = const_cols
    cleaning_report.duplicate_cols_removed = dup_cols
    logger.info("Training-only column pruning: %d constant, %d duplicate.", len(const_cols), len(dup_cols))

    if cols_to_drop:
        keep_cols = [c for c in X_train.columns if c not in cols_to_drop]
        X_train = X_train[keep_cols]
        X_val = X_val[keep_cols]
        X_test = X_test[keep_cols]

    with open(reports_path / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report.to_dict(), f, indent=2)

    # 5. Feature selection on TRAINING set only
    logger.info("Running feature importance & selection on training set...")
    selected_features, imp_df = select_features(
        X_train,
        yb_train,
        use_select_from_model=use_select_from_model,
        min_features=min(25, X_train.shape[1]),
        max_features=min(45, X_train.shape[1]),
        random_state=RANDOM_STATE,
    )
    priority_present = get_available_priority_features(selected_features)
    logger.info("Selected %d features (%d priority traffic features included).", len(selected_features), len(priority_present))
    plot_feature_importance(imp_df, top_n=min(20, len(imp_df)), output_dir=reports_path)

    X_train_sel = X_train[selected_features]
    X_val_sel = X_val[selected_features]
    X_test_sel = X_test[selected_features]

    # 6. Fit Scikit-learn preprocessing pipeline on TRAINING set only
    logger.info("Fitting preprocessing pipeline (SimpleImputer + RobustScaler) on training data...")
    prep_pipeline = build_preprocessing_pipeline(numerical_features=selected_features)
    X_train_proc = prep_pipeline.fit_transform(X_train_sel).astype(np.float32)
    X_val_proc = prep_pipeline.transform(X_val_sel).astype(np.float32)
    X_test_proc = prep_pipeline.transform(X_test_sel).astype(np.float32)

    # 7. Capture-day cross-generalization investigation (diagnostic)
    capture_day_report = (
        evaluate_capture_day_generalization(cleaned_df, selected_features)
        if run_capture_day_check
        else {"status": "skipped"}
    )
    with open(reports_path / "capture_day_split_analysis.json", "w", encoding="utf-8") as f:
        json.dump(capture_day_report, f, indent=2)
    del cleaned_df

    # 8. Train Binary Classification Models
    n_neg = int((yb_train == 0).sum())
    n_pos = int((yb_train == 1).sum())
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    binary_models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    binary_results: Dict[str, Dict[str, Any]] = {}
    roc_data: Dict[str, Dict[str, np.ndarray]] = {}
    pr_data: Dict[str, Dict[str, np.ndarray]] = {}
    trained_binary_models: Dict[str, Any] = {}

    for name, model in binary_models.items():
        logger.info("Training Binary %s ...", name)
        t0 = time.time()
        model.fit(X_train_proc, yb_train)
        train_sec = round(time.time() - t0, 2)
        trained_binary_models[name] = model

        val_pred = model.predict(X_val_proc)
        val_prob = _get_positive_proba(model, X_val_proc)
        val_metrics = evaluate_binary_predictions(yb_val, val_pred, val_prob)

        test_pred = model.predict(X_test_proc)
        test_prob = _get_positive_proba(model, X_test_proc)
        test_metrics = evaluate_binary_predictions(yb_test, test_pred, test_prob)

        binary_results[name] = {
            "train_time_sec": train_sec,
            "validation": val_metrics,
            "test": test_metrics,
        }
        roc_data[name] = {"y_true": yb_test, "y_prob": test_prob}
        pr_data[name] = {"y_true": yb_test, "y_prob": test_prob}
        logger.info(
            "Binary %s -> Val Macro-F1: %.4f, Val Recall: %.4f, Val FPR: %.4f | Test Macro-F1: %.4f",
            name,
            val_metrics["macro_f1"],
            val_metrics["recall"],
            val_metrics["fpr"],
            test_metrics["macro_f1"],
        )

    # Select best binary model based on VALIDATION macro_f1 (tie-break by validation recall)
    best_binary_name = max(
        binary_results.keys(),
        key=lambda m: (
            binary_results[m]["validation"]["macro_f1"],
            binary_results[m]["validation"]["recall"],
        ),
    )
    logger.info("Best Binary Model (selected on validation): %s", best_binary_name)

    # 9. Train Multiclass Classification Models
    mc_sample_weights = compute_sample_weight(class_weight="balanced", y=ym_train)
    multiclass_models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=22,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    multiclass_results: Dict[str, Dict[str, Any]] = {}
    trained_mc_models: Dict[str, Any] = {}

    for name, model in multiclass_models.items():
        logger.info("Training Multiclass %s ...", name)
        t0 = time.time()
        if name == "XGBoost":
            model.fit(X_train_proc, ym_train, sample_weight=mc_sample_weights)
        else:
            model.fit(X_train_proc, ym_train)
        train_sec = round(time.time() - t0, 2)
        trained_mc_models[name] = model

        val_pred = model.predict(X_val_proc)
        val_metrics = evaluate_multiclass_predictions(ym_val, val_pred, mc_class_names)

        test_pred = model.predict(X_test_proc)
        test_metrics = evaluate_multiclass_predictions(ym_test, test_pred, mc_class_names)

        multiclass_results[name] = {
            "train_time_sec": train_sec,
            "validation": val_metrics,
            "test": test_metrics,
        }
        logger.info(
            "Multiclass %s -> Val Macro-F1: %.4f, Val Weighted-F1: %.4f | Test Macro-F1: %.4f",
            name,
            val_metrics["macro_f1"],
            val_metrics["weighted_f1"],
            test_metrics["macro_f1"],
        )

    best_mc_name = max(
        multiclass_results.keys(),
        key=lambda m: (
            multiclass_results[m]["validation"]["macro_f1"],
            multiclass_results[m]["validation"]["weighted_f1"],
        ),
    )
    logger.info("Best Multiclass Model (selected on validation): %s", best_mc_name)

    # 10. Generate evaluation visualizations
    best_bin_cm = np.array(binary_results[best_binary_name]["test"]["confusion_matrix"])
    plot_confusion_matrix(
        best_bin_cm,
        ["BENIGN", "ATTACK"],
        title=f"Binary Confusion Matrix - {best_binary_name} (Test Set)",
        output_dir=reports_path,
        filename="confusion_matrix_binary.png",
    )

    best_mc_cm = np.array(multiclass_results[best_mc_name]["test"]["confusion_matrix"])
    plot_confusion_matrix(
        best_mc_cm,
        mc_class_names,
        title=f"Multiclass Confusion Matrix - {best_mc_name} (Test Set)",
        output_dir=reports_path,
        filename="confusion_matrix_multiclass.png",
    )

    plot_roc_curves(roc_data, output_dir=reports_path, filename="roc_curve_binary.png")
    plot_pr_curves(pr_data, output_dir=reports_path, filename="pr_curve_binary.png")

    bin_comp_df = pd.DataFrame(
        [
            {
                "model": m,
                "accuracy": binary_results[m]["test"]["accuracy"],
                "precision": binary_results[m]["test"]["precision"],
                "recall": binary_results[m]["test"]["recall"],
                "macro_f1": binary_results[m]["test"]["macro_f1"],
                "weighted_f1": binary_results[m]["test"]["weighted_f1"],
            }
            for m in binary_results
        ]
    )
    plot_model_comparison(
        bin_comp_df,
        title="Binary Intrusion Detection Model Comparison (Test Set)",
        output_dir=reports_path,
        filename="model_comparison_binary.png",
    )

    mc_comp_df = pd.DataFrame(
        [
            {
                "model": m,
                "accuracy": multiclass_results[m]["test"]["accuracy"],
                "precision": multiclass_results[m]["test"]["precision_weighted"],
                "recall": multiclass_results[m]["test"]["recall_weighted"],
                "macro_f1": multiclass_results[m]["test"]["macro_f1"],
                "weighted_f1": multiclass_results[m]["test"]["weighted_f1"],
            }
            for m in multiclass_results
        ]
    )
    plot_model_comparison(
        mc_comp_df,
        title="Multiclass Attack Classification Model Comparison (Test Set)",
        output_dir=reports_path,
        filename="model_comparison_multiclass.png",
    )

    plot_classwise_performance(
        multiclass_results[best_mc_name]["test"]["classification_report"],
        mc_class_names,
        title=f"Class-wise Performance - {best_mc_name} (Test Set)",
        output_dir=reports_path,
        filename="classwise_performance.png",
    )

    # 11. Save models and metadata with Joblib
    joblib.dump(prep_pipeline, models_path / PREPROCESSING_PIPELINE_FILE.name)
    joblib.dump(trained_binary_models["Random Forest"], models_path / RANDOM_FOREST_BINARY_FILE.name)
    joblib.dump(trained_binary_models["XGBoost"], models_path / XGBOOST_BINARY_FILE.name)
    joblib.dump(trained_mc_models[best_mc_name], models_path / MULTICLASS_MODEL_FILE.name)
    joblib.dump(selected_features, models_path / SELECTED_FEATURES_FILE.name)

    label_mapping = {
        "binary_classes": BINARY_CLASS_NAMES,
        "multiclass_classes": mc_class_names,
        "multiclass_index_to_label": {i: lbl for i, lbl in enumerate(mc_class_names)},
    }
    joblib.dump(label_mapping, models_path / LABEL_MAPPING_FILE.name)

    model_config = {
        "best_binary_model": best_binary_name,
        "best_multiclass_model": best_mc_name,
        "model_versions": {
            "Random Forest": MODEL_VERSION_BINARY_RF,
            "XGBoost": MODEL_VERSION_BINARY_XGB,
            "Multiclass": MODEL_VERSION_MULTICLASS,
        },
        "risk_thresholds": DEFAULT_RISK_THRESHOLDS,
        "random_state": RANDOM_STATE,
        "n_selected_features": len(selected_features),
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
    }
    joblib.dump(model_config, models_path / MODEL_CONFIG_FILE.name)

    all_metrics = {
        "binary": binary_results,
        "multiclass": multiclass_results,
        "best_binary_model": best_binary_name,
        "best_multiclass_model": best_mc_name,
        "capture_day_generalization": capture_day_report,
        "total_pipeline_seconds": round(time.time() - t_start, 2),
    }
    joblib.dump(all_metrics, models_path / EVALUATION_METRICS_FILE.name)

    with open(reports_path / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    logger.info("Training pipeline completed in %.2f seconds.", time.time() - t_start)
    return all_metrics


if __name__ == "__main__":
    train_and_evaluate_pipeline()
