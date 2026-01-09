from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

import matplotlib
matplotlib.use("Agg")  # important for scripts / headless run
import matplotlib.pyplot as plt


def _ensure_out_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_score_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir = _ensure_out_dir(out_dir)
    score_cols = [c for c in ["math score", "reading score", "writing score"] if c in df.columns]
    if len(score_cols) < 1:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist([df[c].dropna() for c in score_cols], bins=20, label=score_cols)
    ax.set_title("Score distributions")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.legend()
    _save(fig, out_dir / "scores_hist.png")


def plot_pass_rate_by_category(df: pd.DataFrame, category_col: str, out_dir: Path) -> None:
    out_dir = _ensure_out_dir(out_dir)
    if "pass_fail" not in df.columns or category_col not in df.columns:
        return

    rates = df.groupby(category_col, dropna=False)["pass_fail"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(rates.index.astype(str), rates.values)
    ax.set_title(f"Pass rate by {category_col}")
    ax.set_ylabel("Pass rate")
    ax.set_xlabel(category_col)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, out_dir / f"pass_rate_by_{category_col.replace(' ', '_')}.png")


def plot_correlation(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir = _ensure_out_dir(out_dir)
    num_cols = [c for c in ["math score", "reading score", "writing score", "final_grade"] if c in df.columns]
    if len(num_cols) < 2:
        return

    corr = df[num_cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.values, aspect="auto")
    ax.set_title("Correlation (numeric features)")
    ax.set_xticks(range(len(num_cols)), labels=num_cols)
    ax.set_yticks(range(len(num_cols)), labels=num_cols)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.colorbar(im, ax=ax)
    _save(fig, out_dir / "correlation_heatmap.png")


def make_all_figures(df: pd.DataFrame, out_dir: Path) -> None:
    plot_score_distributions(df, out_dir)
    plot_pass_rate_by_category(df, "lunch", out_dir)
    plot_pass_rate_by_category(df, "test preparation course", out_dir)
    plot_pass_rate_by_category(df, "parental level of education", out_dir)
    plot_correlation(df, out_dir)

from typing import Dict, Any
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc


def save_confusion_matrix(model, X_test, y_test, out_path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    y_pred = model.predict(X_test)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        ax=ax,
        display_labels=["Fail", "Pass"],
        values_format="d",
        colorbar=False,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_roc_curve_comparison(
    models: Dict[str, Any],
    X_test,
    y_test,
    out_path,
    title: str = "ROC Curve (Model Comparison)",
) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))

    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

import numpy as np

def save_regression_pred_vs_actual(
    y_true,
    y_pred,
    out_path,
    title: str = "Predicted vs Actual",
) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, alpha=0.7)
    ax.set_xlabel("Actual final_grade")
    ax.set_ylabel("Predicted final_grade")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_regression_residuals_hist(
    residuals,
    out_path,
    title: str = "Residuals distribution",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(residuals, bins=25)
    ax.set_xlabel("Residual (y_true - y_pred)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
