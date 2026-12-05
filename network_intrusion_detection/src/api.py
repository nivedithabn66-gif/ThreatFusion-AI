"""Flask Blueprint and standalone app factory for ThreatFusion AI NIDS (/api/network/scan)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from flask import Blueprint, Flask, jsonify, request

from src.config import MODELS_DIR
from src.predict import classify_risk_category, load_artifacts, predict

network_bp = Blueprint("network_nids", __name__)

MAX_SCAN_ROWS = 10_000


def _summarize_batch(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-flow predictions into a ThreatFusion scan summary."""
    total = len(results)
    attack_results = [r for r in results if r["prediction"] == "ATTACK"]
    attack_count = len(attack_results)
    benign_count = total - attack_count

    risk_scores = [r["risk_score"] for r in results]
    max_risk = round(max(risk_scores), 2) if risk_scores else 0.0
    mean_risk = round(sum(risk_scores) / total, 2) if total > 0 else 0.0

    attack_type_counts: Dict[str, int] = {}
    for r in attack_results:
        atype = r["attack_type"]
        attack_type_counts[atype] = attack_type_counts.get(atype, 0) + 1

    return {
        "module": "network",
        "status": "success",
        "total_flows": total,
        "benign_count": benign_count,
        "attack_count": attack_count,
        "prediction": "ATTACK" if attack_count > 0 else "BENIGN",
        "risk_score": max_risk,
        "mean_risk_score": mean_risk,
        "risk_category": classify_risk_category(max_risk),
        "attack_type_counts": attack_type_counts,
        "model_version": results[0]["model_version"] if results else "unknown",
        "results": results,
    }


@network_bp.route("/api/network/health", methods=["GET"])
def network_health():
    """Health check verifying NIDS model artifacts are loadable."""
    try:
        artifacts = load_artifacts(MODELS_DIR)
        return jsonify(
            {
                "module": "network",
                "status": "healthy",
                "n_features": len(artifacts["selected_features"]),
                "best_binary_model": artifacts["model_config"].get("best_binary_model"),
                "best_multiclass_model": artifacts["model_config"].get("best_multiclass_model"),
            }
        ), 200
    except Exception as exc:
        return jsonify({"module": "network", "status": "unhealthy", "error": str(exc)}), 500


@network_bp.route("/api/network/scan", methods=["POST"])
def scan_network_traffic():
    """Scan uploaded CIC-IDS2017-compatible CSV or JSON flow records for network intrusions."""
    # Case 1: Multipart CSV upload
    if "file" in request.files:
        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"module": "network", "status": "error", "error": "No file selected."}), 400
        if not uploaded.filename.lower().endswith(".csv"):
            return jsonify(
                {"module": "network", "status": "error", "error": "Invalid file type. Only .csv files are supported."}
            ), 400

        raw_bytes = uploaded.read()
        if not raw_bytes or not raw_bytes.strip():
            return jsonify({"module": "network", "status": "error", "error": "Uploaded CSV file is empty."}), 400

        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), nrows=MAX_SCAN_ROWS, low_memory=False)
        except Exception as exc:
            return jsonify(
                {"module": "network", "status": "error", "error": f"Failed to parse CSV file: {exc}"}
            ), 400

        if df.empty:
            return jsonify({"module": "network", "status": "error", "error": "CSV contains no data rows."}), 400

        try:
            results = predict(df)
            return jsonify(_summarize_batch(results)), 200
        except (ValueError, TypeError) as exc:
            return jsonify({"module": "network", "status": "error", "error": str(exc)}), 400

    # Case 2: JSON payload (single flow dict, list of dicts, or {"flows": [...]})
    if request.is_json:
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"module": "network", "status": "error", "error": "Malformed JSON payload."}), 400

        if isinstance(payload, dict) and "flows" in payload:
            flows = payload["flows"]
            if not isinstance(flows, list) or not flows:
                return jsonify(
                    {"module": "network", "status": "error", "error": "'flows' must be a non-empty list."}
                ), 400
            try:
                results = predict(flows)
                return jsonify(_summarize_batch(results)), 200
            except (ValueError, TypeError) as exc:
                return jsonify({"module": "network", "status": "error", "error": str(exc)}), 400

        try:
            out = predict(payload)
            if isinstance(out, list):
                return jsonify(_summarize_batch(out)), 200
            return jsonify(out), 200
        except (ValueError, TypeError) as exc:
            return jsonify({"module": "network", "status": "error", "error": str(exc)}), 400

    return jsonify(
        {
            "module": "network",
            "status": "error",
            "error": "Unsupported request. Upload a multipart 'file' (.csv) or send application/json.",
        }
    ), 400


def create_app() -> Flask:
    """Create a standalone Flask app with the NIDS blueprint registered."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload cap
    app.register_blueprint(network_bp)
    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5001, debug=False)
