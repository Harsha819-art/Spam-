"""Model evaluation, comparison, best-model selection, and visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

IMBALANCE_EXPLANATION = (
    "In the SMS Spam Collection dataset, legitimate messages (Ham) form the vast majority "
    "(roughly 87%), while Spam messages make up only about 13%. Because of this class imbalance, "
    "a naive classifier that predicts every message as Ham would still achieve ~87% accuracy while "
    "failing to catch a single spam message (0% Spam Recall). Therefore, we evaluate Precision "
    "(avoiding false alarms on real messages), Recall (catching actual spam), and F1-score "
    "(the harmonic mean balancing Precision and Recall) with Spam treated as the positive class."
)


def evaluate_model(
    model_name: str,
    model_pipeline: Any,
    X_test: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a trained pipeline on test data with Spam (1) as the positive class."""
    y_pred = model_pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Not Spam (Ham)", "Spam"],
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Not Spam (Ham)", "Spam"],
        output_dict=True,
        zero_division=0,
    )

    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "model_name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
        "supports_proba": bool(hasattr(model_pipeline, "predict_proba")),
    }


def build_comparison_table(eval_results: list[dict[str, Any]]) -> pd.DataFrame:
    """Create the standardized comparison table from evaluated model results."""
    rows = [
        {
            "Model Name": res["model_name"],
            "Accuracy": round(res["accuracy"], 4),
            "Precision": round(res["precision"], 4),
            "Recall": round(res["recall"], 4),
            "F1-score": round(res["f1_score"], 4),
        }
        for res in eval_results
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["F1-score", "Recall", "Precision", "Accuracy"],
            ascending=False,
        ).reset_index(drop=True)
    return df


def select_best_model(eval_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best model by balanced F1-score, Recall, and Precision."""
    if not eval_results:
        raise ValueError("Cannot select best model from empty evaluation results.")

    ranked = sorted(
        eval_results,
        key=lambda r: (
            round(r["f1_score"], 6),
            round((r["precision"] + r["recall"]) / 2.0, 6),
            round(r["recall"], 6),
            round(r["precision"], 6),
            round(r["accuracy"], 6),
        ),
        reverse=True,
    )
    winner = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None

    explanation_parts = [
        f"**{winner['model_name']}** achieved the strongest overall balance on the held-out "
        f"test set with an **F1-score of {winner['f1_score']:.4f}** "
        f"(Precision: **{winner['precision']:.4f}**, Recall: **{winner['recall']:.4f}**, "
        f"Accuracy: **{winner['accuracy']:.4f}**).",
        f"On the test split, it correctly flagged **{winner['tp']}** spam messages with only "
        f"**{winner['fp']}** false positives (legitimate messages marked as spam) and "
        f"**{winner['fn']}** false negatives (missed spam).",
    ]

    if runner_up is not None:
        f1_diff = winner["f1_score"] - runner_up["f1_score"]
        explanation_parts.append(
            f"Compared to the runner-up (**{runner_up['model_name']}**, F1-score: "
            f"{runner_up['f1_score']:.4f}, Precision: {runner_up['precision']:.4f}, "
            f"Recall: {runner_up['recall']:.4f}), {winner['model_name']} leads by "
            f"**{f1_diff:+.4f}** in F1-score."
        )

    if "Linear Support Vector Machine" in winner["model_name"]:
        explanation_parts.append(
            "LinearSVC excels on high-dimensional sparse TF-IDF text features because "
            "maximum-margin linear hyperplanes separate discriminative spam keywords cleanly "
            "without being distorted by correlated n-grams or overly conservative probability shrinkage."
        )
    elif "Logistic Regression" in winner["model_name"]:
        explanation_parts.append(
            "Logistic Regression learns well-calibrated feature weights across TF-IDF unigrams "
            "and bigrams with L2 regularization, preventing overfitting while preserving high recall."
        )
    else:
        explanation_parts.append(
            "Multinomial Naive Bayes performs strongly when word-frequency likelihood ratios "
            "between Spam and Ham are distinct, offering fast and competitive probabilistic classification."
        )

    return {
        "best_model_name": winner["model_name"],
        "best_metrics": winner,
        "ranked_models": [r["model_name"] for r in ranked],
        "explanation": " ".join(explanation_parts),
    }


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, and F1-score."""
    melted = comparison_df.melt(
        id_vars="Model Name",
        value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Model Name",
        palette="viridis",
        ax=ax,
    )
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Classifier Performance Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("Evaluation Metric")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Model", loc="lower right", frameon=True)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrices(
    eval_results: list[dict[str, Any]],
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot confusion matrix heatmaps side by side for all evaluated models."""
    n_models = len(eval_results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.2))
    if n_models == 1:
        axes = [axes]

    labels = ["Ham (0)", "Spam (1)"]
    for ax, res in zip(axes, eval_results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(res["model_name"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    fig.suptitle("Confusion Matrices on Held-Out Test Set", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
