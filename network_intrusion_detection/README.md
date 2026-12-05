# ThreatFusion AI – Network Intrusion Detection System (NIDS)

## 1. Project Overview
This module implements the **Network Intrusion Detection System (NIDS)** for **THREATFUSION AI – Integrated AI-Based Cybersecurity Threat Detection System**. It provides a reproducible, leakage-free Machine Learning pipeline for:
1. Detecting malicious vs. benign network flows (**Binary Classification**).
2. Classifying specific intrusion categories (**Multi-class Classification**).
3. Generating `0–100` attack risk scores, risk categories (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and grounded prediction reasons.
4. Providing a reusable `predict(input_data)` interface ready for integration into the ThreatFusion Flask backend.

---

## 2. Dataset Information
- **Dataset**: CIC-IDS2017 (`MachineLearningCVE` CSV files)
- **Source**: Canadian Institute for Cybersecurity (UNB) — https://www.unb.ca/cic/datasets/ids-2017.html
- **Raw Files Loaded (8 CSVs in `datasets/raw/`)**:
  - `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (225,745 rows)
  - `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` (286,467 rows)
  - `Friday-WorkingHours-Morning.pcap_ISCX.csv` (191,033 rows)
  - `Monday-WorkingHours.pcap_ISCX.csv` (529,918 rows)
  - `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` (288,602 rows)
  - `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` (170,366 rows)
  - `Tuesday-WorkingHours.pcap_ISCX.csv` (445,909 rows)
  - `Wednesday-workingHours.pcap_ISCX.csv` (692,703 rows)

---

## 3. Dataset Statistics (Observed)
- **Total Raw Records**: `2,830,743`
- **Raw Columns**: `79` (`78` numerical network flow features + `1` target `Label`)
- **Benign vs. Attack (Raw)**:
  - `BENIGN`: `2,273,097` (`80.30%`)
  - `ATTACK`: `557,646` (`19.70%`)
- **Missing & Infinity Values (Raw)**:
  - Missing cells: `1,358` (all in `Flow Bytes/s`)
  - Positive infinity (`+Inf`): `4,376` (`1,509` in `Flow Bytes/s`, `2,867` in `Flow Packets/s`)
  - Negative infinity (`-Inf`): `0`
- **Exact Duplicate Rows (Raw)**: `330,995`

---

## 4. Preprocessing Methodology
Implemented in `preprocessing/data_loader.py` and `preprocessing/data_cleaning.py`:
1. **Schema Validation & Standardization**: Verified all 8 CSVs share identical stripped headers and contain `Label`. Stripped leading/trailing spaces from column names and normalized Windows-1252 dash artifacts (`Web Attack - Brute Force`, `Web Attack - XSS`, `Web Attack - Sql Injection`).
2. **Row-Level Deterministic Cleaning**:
   - Replaced `4,376` `+Inf` values with `NaN`.
   - Dropped `2,867` rows containing `NaN` values (`0.10%` of raw data).
   - Removed `329,691` exact duplicate rows after `NaN` removal.
   - **Final Cleaned Dataset**: `2,498,185` rows (`88.25%` retained).
3. **Leakage-Free Column Pruning & Scaling (Fit on Training Set Only)**:
   - Identified and removed `8` constant (zero-variance) columns and `7` exact-duplicate columns using **training data only** (leaving `63` features).
   - Applied Scikit-learn `ColumnTransformer` with `SimpleImputer(strategy="median")` + `RobustScaler()` fit exclusively on the training split.

---

## 5. Feature Extraction & Selection Methodology
Implemented in `preprocessing/feature_engineering.py`:
- Evaluated Random Forest feature importance (`class_weight="balanced_subsample"`) and `SelectFromModel` exclusively on the training split.
- Selected **32 ordered features** out of 63, including key network traffic indicators such as:
  `Destination Port`, `Flow Duration`, `Total Fwd Packets`, `Total Backward Packets`, `Flow IAT Std`, `Flow IAT Max`, `Min Packet Length`, `Max Packet Length`, `Packet Length Mean`, `Average Packet Size`, `PSH Flag Count`, `URG Flag Count`, `Init_Win_bytes_forward`, `Init_Win_bytes_backward`, and others.
- The exact feature list and order are persisted in `models/selected_features.pkl` and enforced during validation, testing, and inference.

---

## 6. Classification Approaches
### A. Binary Classification
- `0 = BENIGN`
- `1 = ATTACK` (all 14 non-benign attack labels mapped to `ATTACK`)

### B. Multi-class Classification (9 Consolidated Classes)
All actual dataset classes are preserved without inventing missing classes:
- `BENIGN`
- `DoS` (`DoS Hulk`, `DoS GoldenEye`, `DoS slowloris`, `DoS Slowhttptest`)
- `PortScan`
- `DDoS`
- `Brute Force` (`FTP-Patator`, `SSH-Patator`)
- `Web Attack` (`Web Attack - Brute Force`, `Web Attack - XSS`, `Web Attack - Sql Injection`)
- `Bot`
- `Infiltration`
- `Heartbleed`

---

## 7. Training & Splitting Methodology
- **Primary Split**: Stratified `70%` Train (`1,748,729`) / `15%` Validation (`374,728`) / `15%` Test (`374,728`) with `random_state=42`, stratified on the 9 multiclass categories so rare classes (`Infiltration`, `Heartbleed`) are represented across all splits.
- **Capture-Day Generalization Investigation**: Because each CIC-IDS2017 attack type occurs on a single capture day, we also ran a cross-day binary diagnostic (training on `Monday–Thursday`, testing on `Friday`). On unseen Friday attack families (`DDoS`, `PortScan`, `Bot`), Random Forest achieved `Precision = 0.9981`, `FPR = 0.0004`, `Recall = 0.3515`, `Macro-F1 = 0.6832`, quantifying cross-day domain shift.
- **Algorithms Compared**:
  1. `DecisionTreeClassifier` (`class_weight="balanced"`)
  2. `RandomForestClassifier` (primary baseline, `class_weight="balanced_subsample"`)
  3. `XGBClassifier` (`tree_method="hist"`, `scale_pos_weight` for binary, balanced `sample_weight` for multiclass)
- **Model Selection**: Best models were selected strictly on **validation** `Macro-F1` (never on test metrics).

---

## 8. Actual Evaluation Results (Held-Out Test Set)

### Binary Classification (Test Set: 374,728 flows)
| Model | Val Macro-F1 | Test Accuracy | Test Precision | Test Recall | Test Macro-F1 | Test Weighted-F1 | Test FPR | Test FNR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | 0.9980 | 0.9989 | 0.9940 | 0.9994 | 0.9980 | 0.9989 | 0.0012 | 0.0006 | 0.9997 |
| Random Forest | 0.9983 | 0.9990 | 0.9951 | 0.9992 | 0.9983 | 0.9990 | 0.0010 | 0.0008 | 1.0000 |
| **XGBoost (Selected)** | **0.9983** | **0.9990** | **0.9942** | **0.9998** | **0.9982** | **0.9990** | **0.0012** | **0.0002** | **1.0000** |

*Note: XGBoost was selected on validation performance (`Val Macro-F1 = 0.9983`, `Val Recall = 0.9997`). Both `random_forest_model.pkl` and `xgboost_model.pkl` are saved.*

### Multi-class Classification (Test Set: 374,728 flows)
| Model | Val Macro-F1 | Val Weighted-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Macro FPR | Macro FNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | 0.9021 | 0.9986 | 0.9985 | 0.9602 | 0.9986 | 0.0002 | 0.0071 |
| Random Forest | 0.9228 | 0.9989 | 0.9988 | 0.9496 | 0.9989 | 0.0002 | 0.0413 |
| **XGBoost (Selected)** | **0.9634** | **0.9990** | **0.9989** | **0.9582** | **0.9989** | **0.0001** | **0.0009** |

#### Per-Class Test Performance (Selected Multiclass Model: XGBoost)
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| BENIGN | 1.0000 | 0.9987 | 0.9993 | 310,867 |
| Bot | 0.6629 | 0.9966 | 0.7962 | 292 |
| Brute Force | 0.9942 | 1.0000 | 0.9971 | 1,373 |
| DDoS | 0.9993 | 0.9999 | 0.9996 | 19,202 |
| DoS | 0.9972 | 0.9997 | 0.9985 | 29,062 |
| Heartbleed | 1.0000 | 1.0000 | 1.0000 | 1 |
| Infiltration | 0.7500 | 1.0000 | 0.8571 | 6 |
| PortScan | 0.9892 | 0.9998 | 0.9944 | 13,604 |
| Web Attack | 0.9668 | 0.9969 | 0.9816 | 321 |

---

## 9. Saved Artifacts (`models/`)
- `preprocessing_pipeline.pkl`: Fitted Scikit-learn `ColumnTransformer` (`SimpleImputer` + `RobustScaler`)
- `random_forest_model.pkl`: Trained Binary Random Forest classifier
- `xgboost_model.pkl`: Trained Binary XGBoost classifier
- `multiclass_model.pkl`: Trained Multiclass XGBoost classifier
- `selected_features.pkl`: Ordered list of 32 selected feature names
- `label_mapping.pkl`: Binary and multiclass index-to-label mappings
- `model_config.pkl`: Best model selections, versions, split sizes, and risk thresholds
- `evaluation_metrics.pkl`: Full validation and test metrics dictionary

All EDA and evaluation visualizations are saved in `evaluation/reports/`.

---

## 10. Running Training, Tests, and Predictions

### Installation
```bash
pip install -r network_intrusion_detection/requirements.txt
```

### Run Automated Tests
```bash
python -m pytest network_intrusion_detection/tests/test_pipeline.py -v
```

### Run Full Training Pipeline
```bash
python network_intrusion_detection/src/train.py
```

### Execute Inference
```python
from network_intrusion_detection.src.predict import predict

result = predict(flow_feature_dict)
```
Example output structure:
```json
{
  "module": "network",
  "prediction": "ATTACK",
  "attack_type": "DDoS",
  "attack_probability": 1.0,
  "risk_score": 100.0,
  "risk_category": "CRITICAL",
  "confidence": 1.0,
  "reasons": [
    "Traffic classified as malicious (estimated attack probability: 100.00%, risk: CRITICAL)",
    "Multiclass classifier identified pattern consistent with DDoS",
    "Key contributing feature 'Bwd Packet Length Std' observed at 2137",
    "Key contributing feature 'Average Packet Size' observed at 1163"
  ],
  "model_version": "network_xgb_v1"
}
```
*Note: Model probabilities reflect uncalibrated classifier confidence scores and should not be interpreted as guaranteed probabilities of compromise.*

---

## 11. Flask Backend Integration
To integrate with the main ThreatFusion AI Flask backend:
```python
import sys
from pathlib import Path
from flask import Blueprint, jsonify, request

NIDS_ROOT = Path(__file__).resolve().parent / "network_intrusion_detection"
if str(NIDS_ROOT) not in sys.path:
    sys.path.insert(0, str(NIDS_ROOT))

from src.predict import predict

nids_bp = Blueprint("nids", __name__)

@nids_bp.route("/api/predict/network", methods=["POST"])
def predict_network_traffic():
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid or empty JSON payload"}), 400
    try:
        result = predict(payload)
        return jsonify(result), 200
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
```
