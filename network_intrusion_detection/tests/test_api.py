"""Flask API integration tests for POST /api/network/scan and GET /api/network/health."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from preprocessing.data_loader import clean_label_string, standardize_column_names
from src.api import create_app
from src.config import RAW_DATA_DIR, TARGET_COL
from src.predict import load_artifacts


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    resp = client.get("/api/network/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["module"] == "network"
    assert data["status"] == "healthy"
    assert data["n_features"] == 32


def test_scan_endpoint_with_real_csv(client):
    # Build a small representative CSV with real BENIGN + DDoS rows
    ddos_path = RAW_DATA_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    benign_rows = None
    attack_rows = None
    for chunk in pd.read_csv(ddos_path, chunksize=50_000, low_memory=False):
        lbl_col = [c for c in chunk.columns if c.strip() == TARGET_COL][0]
        lbls = clean_label_string(chunk[lbl_col])
        if benign_rows is None:
            b = chunk[lbls == "BENIGN"].head(5)
            if not b.empty:
                benign_rows = b
        if attack_rows is None:
            a = chunk[lbls == "DDoS"].head(5)
            if not a.empty:
                attack_rows = a
        if benign_rows is not None and attack_rows is not None:
            break

    sample_df = pd.concat([benign_rows, attack_rows], ignore_index=True)
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")

    resp = client.post(
        "/api/network/scan",
        data={"file": (io.BytesIO(csv_bytes), "sample_ddos.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["module"] == "network"
    assert data["status"] == "success"
    assert data["total_flows"] == 10
    assert data["attack_count"] >= 1
    assert data["prediction"] == "ATTACK"
    assert "DDoS" in data["attack_type_counts"]
    assert len(data["results"]) == 10


def test_scan_endpoint_with_json_flow(client):
    arts = load_artifacts()
    feats = arts["selected_features"]
    df = pd.read_csv(RAW_DATA_DIR / "Monday-WorkingHours.pcap_ISCX.csv", nrows=2)
    df.columns = standardize_column_names(list(df.columns))
    payload = df[feats].iloc[0].to_dict()

    resp = client.post("/api/network/scan", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["module"] == "network"
    assert data["prediction"] == "BENIGN"
    assert 0.0 <= data["risk_score"] <= 100.0


def test_scan_endpoint_invalid_uploads(client):
    # No file or JSON
    resp_empty = client.post("/api/network/scan")
    assert resp_empty.status_code == 400

    # Wrong extension
    resp_txt = client.post(
        "/api/network/scan",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert resp_txt.status_code == 400

    # Empty CSV
    resp_empty_csv = client.post(
        "/api/network/scan",
        data={"file": (io.BytesIO(b""), "empty.csv")},
        content_type="multipart/form-data",
    )
    assert resp_empty_csv.status_code == 400

    # CSV missing required feature columns
    resp_missing_cols = client.post(
        "/api/network/scan",
        data={"file": (io.BytesIO(b"col_a,col_b\n1,2\n"), "bad_schema.csv")},
        content_type="multipart/form-data",
    )
    assert resp_missing_cols.status_code == 400
    assert "Missing required feature columns" in resp_missing_cols.get_json()["error"]

    # Malformed JSON
    resp_bad_json = client.post(
        "/api/network/scan",
        data=b"{bad json",
        content_type="application/json",
    )
    assert resp_bad_json.status_code == 400
