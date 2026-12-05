"""Automated test suite for ThreatFusion AI Network Intrusion Detection System."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from preprocessing.data_cleaning import (
    clean_dataset_records,
    map_binary_labels,
    map_multiclass_labels,
)
from preprocessing.data_loader import load_cicids2017_dataset, validate_csv_schemas
from preprocessing.feature_engineering import validate_feature_consistency
from src.config import RAW_DATA_DIR, TARGET_COL
from src.predict import classify_risk_category, load_artifacts, predict
from src.train import train_and_evaluate_pipeline


@pytest.fixture(scope="module")
def trained_subset_env(tmp_path_factory: pytest.TempPathFactory):
    """Train the full pipeline on a small representative subset (Benign + multiple Attacks) of real CIC-IDS2017."""
    tmp_dir = tmp_path_factory.mktemp("nids_subset")
    raw_subset_dir = tmp_dir / "raw_subset"
    raw_subset_dir.mkdir(parents=True, exist_ok=True)

    # Extract real Benign + Attack rows from DDoS, PortScan, and Wednesday DoS files
    target_files = [
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
    ]
    for fname in target_files:
        fpath = RAW_DATA_DIR / fname
        collected = []
        benign_cnt = 0
        attack_cnt = 0
        for chunk in pd.read_csv(fpath, chunksize=25_000, low_memory=False):
            lbl_col = [c for c in chunk.columns if c.strip() == TARGET_COL][0]
            lbls = chunk[lbl_col].astype(str).str.strip()
            if benign_cnt < 300:
                b_rows = chunk[lbls == "BENIGN"].head(300 - benign_cnt)
                if not b_rows.empty:
                    collected.append(b_rows)
                    benign_cnt += len(b_rows)
            if attack_cnt < 300:
                a_rows = chunk[lbls != "BENIGN"].head(300 - attack_cnt)
                if not a_rows.empty:
                    collected.append(a_rows)
                    attack_cnt += len(a_rows)
            if benign_cnt >= 300 and attack_cnt >= 300:
                break
        if collected:
            pd.concat(collected, ignore_index=True).to_csv(raw_subset_dir / fname, index=False)

    models_dir = tmp_dir / "models"
    reports_dir = tmp_dir / "reports"
    metrics = train_and_evaluate_pipeline(
        raw_dir=raw_subset_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        nrows_per_file=None,
        use_select_from_model=True,
        run_capture_day_check=False,
    )
    return {"models_dir": models_dir, "reports_dir": reports_dir, "metrics": metrics}


def test_csv_schema_validation():
    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))
    assert len(csv_files) == 8, f"Expected 8 CIC-IDS2017 CSV files, found {len(csv_files)}"
    compatible, schemas = validate_csv_schemas(csv_files, target_col=TARGET_COL)
    assert len(compatible) == 8
    assert all(TARGET_COL in cols for cols in schemas.values())


def test_dataset_loading_and_cleaning():
    df = load_cicids2017_dataset(raw_dir=RAW_DATA_DIR, nrows_per_file=200)
    assert not df.empty
    assert TARGET_COL in df.columns
    assert all(c == c.strip() for c in df.columns)

    cleaned, report = clean_dataset_records(df, drop_duplicates=True)
    assert report.final_rows <= report.initial_rows
    assert not cleaned.isna().any().any()

    y_bin = map_binary_labels(cleaned[TARGET_COL])
    assert set(np.unique(y_bin)).issubset({0, 1})

    y_mc = map_multiclass_labels(cleaned[TARGET_COL])
    assert "BENIGN" in set(y_mc.unique())


def test_feature_consistency_and_missing_feature_handling():
    df = pd.DataFrame({"Destination Port": [80, 443], "Flow Duration": [100, 200], "Extra": [1, 2]})
    ordered = validate_feature_consistency(df, ["Flow Duration", "Destination Port"])
    assert list(ordered.columns) == ["Flow Duration", "Destination Port"]

    with pytest.raises(ValueError, match="Missing required feature columns"):
        validate_feature_consistency(df, ["Flow Duration", "NonExistentFeature"])


def test_training_persistence_and_evaluation(trained_subset_env):
    models_dir = trained_subset_env["models_dir"]
    metrics = trained_subset_env["metrics"]

    expected_files = [
        "preprocessing_pipeline.pkl",
        "random_forest_model.pkl",
        "xgboost_model.pkl",
        "multiclass_model.pkl",
        "selected_features.pkl",
        "label_mapping.pkl",
        "model_config.pkl",
        "evaluation_metrics.pkl",
    ]
    for fname in expected_files:
        assert (models_dir / fname).exists(), f"Missing artifact: {fname}"

    assert set(metrics["binary"].keys()) == {"Decision Tree", "Random Forest", "XGBoost"}
    assert set(metrics["multiclass"].keys()) == {"Decision Tree", "Random Forest", "XGBoost"}
    assert metrics["best_binary_model"] in {"Decision Tree", "Random Forest", "XGBoost"}
    assert metrics["best_multiclass_model"] in {"Decision Tree", "Random Forest", "XGBoost"}

    artifacts = load_artifacts(models_dir=models_dir, force_reload=True)
    assert len(artifacts["selected_features"]) > 0


def test_prediction_output_and_json_serializable(trained_subset_env):
    models_dir = trained_subset_env["models_dir"]
    selected_features = joblib.load(models_dir / "selected_features.pkl")

    # Take real rows from raw CSVs
    sample_df = load_cicids2017_dataset(raw_dir=RAW_DATA_DIR, nrows_per_file=5)
    sample_row = sample_df[selected_features].iloc[0].to_dict()

    out = predict(sample_row, models_dir=models_dir)
    assert isinstance(out, dict)
    assert out["module"] == "network"
    assert out["prediction"] in {"BENIGN", "ATTACK"}
    assert isinstance(out["risk_score"], float)
    assert 0.0 <= out["risk_score"] <= 100.0
    assert out["risk_category"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert 0.0 <= out["confidence"] <= 1.0
    assert isinstance(out["reasons"], list) and len(out["reasons"]) >= 1
    assert out["model_version"].startswith("network_")

    # Must be JSON serialisable
    serialized = json.dumps(out)
    assert isinstance(serialized, str)

    # Batch prediction
    batch_out = predict(sample_df[selected_features].iloc[:3], models_dir=models_dir)
    assert isinstance(batch_out, list) and len(batch_out) == 3


def test_risk_score_calculation():
    assert classify_risk_category(10.0) == "LOW"
    assert classify_risk_category(35.0) == "MEDIUM"
    assert classify_risk_category(65.0) == "HIGH"
    assert classify_risk_category(90.0) == "CRITICAL"


def test_invalid_input_handling(trained_subset_env):
    models_dir = trained_subset_env["models_dir"]

    with pytest.raises(ValueError):
        predict(None, models_dir=models_dir)

    with pytest.raises(ValueError):
        predict({}, models_dir=models_dir)

    with pytest.raises(TypeError):
        predict("invalid_string_input", models_dir=models_dir)

    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict({"Destination Port": 80}, models_dir=models_dir)
