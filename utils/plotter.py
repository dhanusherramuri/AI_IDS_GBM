"""
===============================================================================
Plotting Utilities

Reusable plotting functions for IDS experiments.
===============================================================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)


def plot_confusion_matrix(
    matrix,
    save_path,
):

    fig, ax = plt.subplots(figsize=(6, 6))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=matrix
    )

    disp.plot(
        ax=ax,
        colorbar=False,
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_roc_curve(
    y_true,
    probabilities,
    save_path,
):

    fig, ax = plt.subplots(figsize=(6, 6))

    RocCurveDisplay.from_predictions(
        y_true,
        probabilities,
        ax=ax,
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_precision_recall_curve(
    y_true,
    probabilities,
    save_path,
):

    fig, ax = plt.subplots(figsize=(6, 6))

    PrecisionRecallDisplay.from_predictions(
        y_true,
        probabilities,
        ax=ax,
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_feature_importance(
    importance_df,
    save_path,
    top_k=20,
):

    importance = (
        importance_df
        .sort_values(
            "Importance",
            ascending=False,
        )
        .head(top_k)
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.barh(
        importance["Feature"],
        importance["Importance"],
    )

    ax.invert_yaxis()

    ax.set_xlabel("Importance")

    ax.set_ylabel("Feature")

    ax.set_title("Feature Importance")

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()