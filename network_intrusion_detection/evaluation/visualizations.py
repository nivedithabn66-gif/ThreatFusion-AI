"""Visualization utilities for EDA and model evaluation in NIDS."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve, auc

from src.config import REPORTS_DIR

sns.set_theme(style="whitegrid", palette="deep")


def _ensure_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_binary_distribution(
    benign_count: int,
    attack_count: int,
    output_dir: Path = REPORTS_DIR,
    filename: str = "eda_binary_distribution.png",
) -> Path:
    """Plot Benign vs Attack record counts."""
    _ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["BENIGN", "ATTACK"]
    counts = [benign_count, attack_count]
    colors = ["#2ecc71", "#e74c3c"]
    bars = ax.bar(labels, counts, color=colors, width=0.5)
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / max(sum(counts), 1)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("CIC-IDS2017 Dataset Distribution: BENIGN vs ATTACK", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Flows")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_attack_category_distribution(
    label_counts: Dict[str, int],
    output_dir: Path = REPORTS_DIR,
    filename: str = "eda_attack_category_distribution.png",
    title: str = "CIC-IDS2017 Attack Category Distribution",
) -> Path:
    """Plot horizontal bar chart of label counts (log scale for readability)."""
    _ensure_dir(output_dir)
    items = sorted(label_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in items]
    counts = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(labels))))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, counts, color="#3498db")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    for bar, cnt in zip(bars, counts):
        ax.text(
            cnt * 1.1,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,}",
            va="center",
            fontsize=9,
        )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Record Count (log scale)")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_missing_and_inf_analysis(
    missing_cols: Dict[str, int],
    inf_cols: Dict[str, Dict[str, int]],
    output_dir: Path = REPORTS_DIR,
    filename: str = "eda_missing_inf_analysis.png",
) -> Path:
    """Plot missing value and infinity counts across affected columns."""
    _ensure_dir(output_dir)
    all_cols = sorted(set(missing_cols.keys()) | set(inf_cols.keys()))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if not all_cols:
        ax.text(0.5, 0.5, "No Missing or Infinity Values Detected", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        na_vals = [missing_cols.get(c, 0) for c in all_cols]
        pos_inf = [inf_cols.get(c, {}).get("pos_inf", 0) for c in all_cols]
        neg_inf = [inf_cols.get(c, {}).get("neg_inf", 0) for c in all_cols]
        x = np.arange(len(all_cols))
        w = 0.25
        ax.bar(x - w, na_vals, width=w, label="NaN / Missing", color="#f39c12")
        ax.bar(x, pos_inf, width=w, label="+Inf", color="#e74c3c")
        ax.bar(x + w, neg_inf, width=w, label="-Inf", color="#8e44ad")
        ax.set_xticks(x)
        ax.set_xticklabels(all_cols, rotation=20, ha="right")
        ax.set_ylabel("Count")
        ax.legend()
        ax.set_title("Missing and Infinity Values by Column", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    top_n: int = 20,
    output_dir: Path = REPORTS_DIR,
    filename: str = "eda_correlation_heatmap.png",
) -> Path:
    """Plot correlation heatmap for the top_n highest-variance/most-correlated features."""
    _ensure_dir(output_dir)
    cols = list(corr_matrix.columns[:top_n])
    sub = corr_matrix.loc[cols, cols]
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(sub, cmap="coolwarm", center=0.5, vmin=0, vmax=1, linewidths=0.3, ax=ax)
    ax.set_title(f"Feature Correlation Heatmap (Top {len(cols)} Features)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_numerical_distributions(
    df: pd.DataFrame,
    features: List[str],
    output_dir: Path = REPORTS_DIR,
    filename: str = "eda_numerical_distributions.png",
    max_plots: int = 6,
) -> Path:
    """Plot log1p-scaled histograms of key numerical features."""
    _ensure_dir(output_dir)
    chosen = [f for f in features if f in df.columns][:max_plots]
    n = len(chosen)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No numerical features available", ha="center", va="center")
        out_path = output_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes_flat = np.array(axes).reshape(-1)
    sample_df = df.sample(n=min(len(df), 100_000), random_state=42)

    for idx, feat in enumerate(chosen):
        ax = axes_flat[idx]
        vals = pd.to_numeric(sample_df[feat], errors="coerce").dropna()
        vals = vals[np.isfinite(vals)]
        vals_clipped = np.clip(vals, a_min=0, a_max=None)
        ax.hist(np.log1p(vals_clipped), bins=40, color="#2980b9", edgecolor="white", alpha=0.85)
        ax.set_title(f"{feat} (log1p)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Frequency")

    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.suptitle("Numerical Feature Distributions (Sampled)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    output_dir: Path = REPORTS_DIR,
    filename: str = "confusion_matrix.png",
) -> Path:
    """Plot confusion matrix heatmap."""
    _ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(max(6, 0.85 * len(class_names)), max(5, 0.75 * len(class_names))))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curves(
    roc_data: Dict[str, Dict[str, np.ndarray]],
    title: str = "Binary ROC Curves (Test Set)",
    output_dir: Path = REPORTS_DIR,
    filename: str = "roc_curve_binary.png",
) -> Path:
    """Plot ROC curves for multiple binary models."""
    _ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(7, 6))
    for model_name, data in roc_data.items():
        fpr, tpr, _ = roc_curve(data["y_true"], data["y_prob"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Attack Recall)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pr_curves(
    pr_data: Dict[str, Dict[str, np.ndarray]],
    title: str = "Precision-Recall Curves (Test Set)",
    output_dir: Path = REPORTS_DIR,
    filename: str = "pr_curve_binary.png",
) -> Path:
    """Plot Precision-Recall curves for multiple binary models."""
    _ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(7, 6))
    for model_name, data in pr_data.items():
        precision, recall, _ = precision_recall_curve(data["y_true"], data["y_prob"])
        pr_auc = auc(recall, precision)
        ax.plot(recall, precision, lw=2, label=f"{model_name} (PR-AUC = {pr_auc:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="lower left")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_feature_importance(
    imp_df: pd.DataFrame,
    top_n: int = 20,
    title: str = "Top 20 Most Important Network Traffic Features (Random Forest)",
    output_dir: Path = REPORTS_DIR,
    filename: str = "feature_importance.png",
) -> Path:
    """Plot top_n feature importances."""
    _ensure_dir(output_dir)
    top_df = imp_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(5, 0.35 * len(top_df))))
    ax.barh(top_df["feature"], top_df["importance"], color="#16a085")
    ax.set_xlabel("Importance Score")
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    title: str = "Model Comparison",
    output_dir: Path = REPORTS_DIR,
    filename: str = "model_comparison.png",
) -> Path:
    """Plot grouped bar chart comparing models on Accuracy, Precision, Recall, Macro F1, Weighted F1."""
    _ensure_dir(output_dir)
    metrics = [m for m in ["accuracy", "precision", "recall", "macro_f1", "weighted_f1"] if m in comparison_df.columns]
    melted = comparison_df.melt(id_vars=["model"], value_vars=metrics, var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=melted, x="metric", y="score", hue="model", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("Evaluation Metric")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_classwise_performance(
    report_dict: Dict[str, Any],
    class_names: List[str],
    title: str = "Class-wise F1-Score Performance (Multiclass Test Set)",
    output_dir: Path = REPORTS_DIR,
    filename: str = "classwise_performance.png",
) -> Path:
    """Plot per-class precision, recall, and F1-score from sklearn classification_report(output_dict=True)."""
    _ensure_dir(output_dir)
    rows = []
    for cls in class_names:
        if cls in report_dict:
            rows.append(
                {
                    "class": cls,
                    "precision": report_dict[cls]["precision"],
                    "recall": report_dict[cls]["recall"],
                    "f1-score": report_dict[cls]["f1-score"],
                }
            )
    df_cls = pd.DataFrame(rows)
    melted = df_cls.melt(id_vars=["class"], var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=melted, x="class", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    out_path = output_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
