"""Central configuration for the ThreatFusion AI Network Intrusion Detection System (NIDS)."""

from pathlib import Path

# Base paths
MODULE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = MODULE_DIR / "datasets"
RAW_DATA_DIR = DATASETS_DIR / "raw"
PROCESSED_DATA_DIR = DATASETS_DIR / "processed"
MODELS_DIR = MODULE_DIR / "models"
EVALUATION_DIR = MODULE_DIR / "evaluation"
REPORTS_DIR = EVALUATION_DIR / "reports"
NOTEBOOKS_DIR = MODULE_DIR / "notebooks"

# Reproducibility
RANDOM_STATE = 42

# Dataset splitting proportions (70% train / 15% val / 15% test)
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Target column
TARGET_COL = "Label"

# Binary label mapping
BINARY_LABEL_MAP = {
    "BENIGN": 0,
}
BINARY_ATTACK_LABEL = 1
BINARY_CLASS_NAMES = {0: "BENIGN", 1: "ATTACK"}

# Multiclass label consolidation mapping (preserves all actual dataset classes)
MULTICLASS_CONSOLIDATION_MAP = {
    "BENIGN": "BENIGN",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "Bot": "Bot",
    "Infiltration": "Infiltration",
    "Heartbleed": "Heartbleed",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
}

# Candidate priority traffic features from CIC-IDS2017 (filtered dynamically against actual columns)
CANDIDATE_PRIORITY_FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Packet Length Mean",
    "Max Packet Length",
    "Min Packet Length",
    "SYN Flag Count",
    "ACK Flag Count",
    "Average Packet Size",
    "Flow IAT Mean",
    "Flow IAT Std",
]

# Risk score thresholds (0-100 scale, configurable based on validation results)
DEFAULT_RISK_THRESHOLDS = {
    "low_max": 25.0,
    "medium_max": 50.0,
    "high_max": 75.0,
    # >= 75.0 is CRITICAL
    "binary_decision_threshold": 0.50,
}

# Model versions and artifact filenames
MODEL_VERSION_BINARY_RF = "network_rf_v1"
MODEL_VERSION_BINARY_XGB = "network_xgb_v1"
MODEL_VERSION_MULTICLASS = "network_mc_v1"

PREPROCESSING_PIPELINE_FILE = MODELS_DIR / "preprocessing_pipeline.pkl"
RANDOM_FOREST_BINARY_FILE = MODELS_DIR / "random_forest_model.pkl"
XGBOOST_BINARY_FILE = MODELS_DIR / "xgboost_model.pkl"
MULTICLASS_MODEL_FILE = MODELS_DIR / "multiclass_model.pkl"
SELECTED_FEATURES_FILE = MODELS_DIR / "selected_features.pkl"
LABEL_MAPPING_FILE = MODELS_DIR / "label_mapping.pkl"
MODEL_CONFIG_FILE = MODELS_DIR / "model_config.pkl"
EVALUATION_METRICS_FILE = MODELS_DIR / "evaluation_metrics.pkl"
