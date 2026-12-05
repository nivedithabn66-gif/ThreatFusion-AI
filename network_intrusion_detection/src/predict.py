"""Inference and risk scoring module for ThreatFusion AI Network Intrusion Detection System."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from preprocessing.data_loader import standardize_column_names
from src.config import (
    DEFAULT_RISK_THRESHOLDS,
    LABEL_MAPPING_FILE,
    MODEL_CONFIG_FILE,
    MODEL_VERSION_BINARY_RF,
    MODEL_VERSION_BINARY_XGB,
    MODELS_DIR,
    MULTICLASS_MODEL_FILE,
    PREPROCESSING_PIPELINE_FILE,
    RANDOM_FOREST_BINARY_FILE,
    SELECTED_FEATURES_FILE,
    XGBOOST_BINARY_FILE,
)

_ARTIFACT_CACHE: Dict[str, Dict[str, Any]] = {}


def load_artifacts(models_dir: Path | str = MODELS_DIR, force_reload: bool = False) -> Dict[str, Any]:
    """Load persisted NIDS models, pipeline, feature list, and metadata from trusted local directory."""
    m_dir = Path(models_dir).resolve()
    cache_key = str(m_dir)
    if not force_reload and cache_key in _ARTIFACT_CACHE:
        return _ARTIFACT_CACHE[cache_key]

    required_files = [
        PREPROCESSING_PIPELINE_FILE.name,
        RANDOM_FOREST_BINARY_FILE.name,
        XGBOOST_BINARY_FILE.name,
        MULTICLASS_MODEL_FILE.name,
        SELECTED_FEATURES_FILE.name,
        LABEL_MAPPING_FILE.name,
        MODEL_CONFIG_FILE.name,
    ]
    for fname in required_files:
        fpath = m_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required model artifact missing: {fpath}. Run src/train.py first.")

    artifacts = {
        "pipeline": joblib.load(m_dir / PREPROCESSING_PIPELINE_FILE.name),
        "rf_binary": joblib.load(m_dir / RANDOM_FOREST_BINARY_FILE.name),
        "xgb_binary": joblib.load(m_dir / XGBOOST_BINARY_FILE.name),
        "multiclass": joblib.load(m_dir / MULTICLASS_MODEL_FILE.name),
        "selected_features": joblib.load(m_dir / SELECTED_FEATURES_FILE.name),
        "label_mapping": joblib.load(m_dir / LABEL_MAPPING_FILE.name),
        "model_config": joblib.load(m_dir / MODEL_CONFIG_FILE.name),
    }
    _ARTIFACT_CACHE[cache_key] = artifacts
    return artifacts


def classify_risk_category(risk_score: float, thresholds: Optional[Dict[str, float]] = None) -> str:
    """Map a 0-100 risk score into LOW, MEDIUM, HIGH, or CRITICAL."""
    cfg = thresholds or DEFAULT_RISK_THRESHOLDS
    if risk_score < cfg["low_max"]:
        return "LOW"
    if risk_score < cfg["medium_max"]:
        return "MEDIUM"
    if risk_score < cfg["high_max"]:
        return "HIGH"
    return "CRITICAL"


def _normalize_input(input_data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]) -> Tuple[pd.DataFrame, bool]:
    """Validate and convert input_data into a standardized DataFrame. Returns (df, is_single)."""
    if input_data is None:
        raise ValueError("input_data cannot be None.")

    is_single = False
    if isinstance(input_data, dict):
        if not input_data:
            raise ValueError("input_data dictionary cannot be empty.")
        df = pd.DataFrame([input_data])
        is_single = True
    elif isinstance(input_data, list):
        if not input_data or not all(isinstance(item, dict) for item in input_data):
            raise ValueError("input_data list must be a non-empty list of dictionaries.")
        df = pd.DataFrame(input_data)
    elif isinstance(input_data, pd.DataFrame):
        if input_data.empty:
            raise ValueError("input_data DataFrame cannot be empty.")
        df = input_data.copy()
    else:
        raise TypeError(f"Unsupported input_data type: {type(input_data).__name__}. Expected dict, list[dict], or DataFrame.")

    df.columns = standardize_column_names(list(df.columns))
    return df, is_single


def _build_reasons(
    prediction_label: str,
    attack_type: str,
    attack_prob: float,
    risk_category: str,
    binary_model: Any,
    selected_features: List[str],
    raw_row: pd.Series,
    scaled_row: np.ndarray,
) -> List[str]:
    """Generate grounded, non-fabricated explanation strings from model output and feature values."""
    reasons: List[str] = []
    if prediction_label == "ATTACK":
        reasons.append(
            f"Traffic classified as malicious (estimated attack probability: {attack_prob:.2%}, risk: {risk_category})"
        )
        if attack_type != "BENIGN":
            reasons.append(f"Multiclass classifier identified pattern consistent with {attack_type}")
    else:
        reasons.append(
            f"Traffic classified as benign (estimated attack probability: {attack_prob:.2%}, risk: {risk_category})"
        )

    # Highlight top model-weighted features with notable scaled deviation from training median
    importances = getattr(binary_model, "feature_importances_", None)
    if importances is not None and len(importances) == len(selected_features):
        # Score = feature_importance * |robust_scaled_value|
        scores = np.abs(scaled_row) * np.asarray(importances, dtype=np.float64)
        top_idx = np.argsort(scores)[::-1][:2]
        for idx in top_idx:
            feat = selected_features[idx]
            val = raw_row[feat]
            if pd.notna(val) and np.isfinite(val):
                reasons.append(f"Key contributing feature '{feat}' observed at {float(val):.4g}")

    return reasons


def predict(
    input_data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
    models_dir: Path | str = MODELS_DIR,
    model_choice: Optional[str] = None,
    risk_thresholds: Optional[Dict[str, float]] = None,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Run NIDS inference on a single network flow dict or batch of flows.

    Args:
        input_data: Single flow feature dict, list of dicts, or DataFrame.
        models_dir: Directory containing saved Joblib artifacts.
        model_choice: Optional override ('rf' or 'xgb'). Defaults to best binary model from config.
        risk_thresholds: Optional dict overriding DEFAULT_RISK_THRESHOLDS.

    Returns:
        JSON-serializable dict (for single dict input) or list of dicts (for batch input).
    """
    df, is_single = _normalize_input(input_data)
    artifacts = load_artifacts(models_dir=models_dir)

    selected_features: List[str] = artifacts["selected_features"]
    missing_cols = [col for col in selected_features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns ({len(missing_cols)}): {missing_cols[:10]}")

    X_df = df[selected_features].copy()
    for col in selected_features:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)

    pipeline = artifacts["pipeline"]
    X_proc = pipeline.transform(X_df).astype(np.float32)

    config = artifacts["model_config"]
    thresholds = risk_thresholds or config.get("risk_thresholds", DEFAULT_RISK_THRESHOLDS)
    decision_threshold = float(thresholds.get("binary_decision_threshold", 0.50))

    # Select binary model
    if model_choice == "xgb" or (model_choice is None and config.get("best_binary_model") == "XGBoost"):
        bin_model = artifacts["xgb_binary"]
        model_version = MODEL_VERSION_BINARY_XGB
    else:
        bin_model = artifacts["rf_binary"]
        model_version = MODEL_VERSION_BINARY_RF

    # Locate positive class (1 = ATTACK) index safely
    classes_list = list(bin_model.classes_)
    pos_idx = classes_list.index(1) if 1 in classes_list else -1
    probs = bin_model.predict_proba(X_proc)
    attack_probs = probs[:, pos_idx]

    mc_model = artifacts["multiclass"]
    mc_preds = mc_model.predict(X_proc)
    mc_probs = mc_model.predict_proba(X_proc)
    idx_to_label = artifacts["label_mapping"]["multiclass_index_to_label"]

    results: List[Dict[str, Any]] = []
    for i in range(len(X_df)):
        atk_prob = float(attack_probs[i])
        is_attack = atk_prob >= decision_threshold
        pred_label = "ATTACK" if is_attack else "BENIGN"
        risk_score = round(atk_prob * 100.0, 2)
        risk_cat = classify_risk_category(risk_score, thresholds)

        mc_idx = int(mc_preds[i])
        mc_label = str(idx_to_label.get(mc_idx, "UNKNOWN"))
        attack_type = mc_label if is_attack else "BENIGN"
        confidence = round(float(max(atk_prob, 1.0 - atk_prob)), 4)
        # If multiclass confidence is relevant for attack_type, keep binary confidence as primary confidence
        _ = mc_probs[i]

        reasons = _build_reasons(
            prediction_label=pred_label,
            attack_type=attack_type,
            attack_prob=atk_prob,
            risk_category=risk_cat,
            binary_model=bin_model,
            selected_features=selected_features,
            raw_row=X_df.iloc[i],
            scaled_row=X_proc[i],
        )

        results.append(
            {
                "module": "network",
                "prediction": pred_label,
                "attack_type": attack_type,
                "attack_probability": round(atk_prob, 4),
                "risk_score": risk_score,
                "risk_category": risk_cat,
                "confidence": confidence,
                "reasons": reasons,
                "model_version": model_version,
            }
        )

    return results[0] if is_single else results
