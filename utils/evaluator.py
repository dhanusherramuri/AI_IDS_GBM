"""
===============================================================================
Evaluation Utilities

Author : Dhanush Rajkumar

Reusable evaluation utilities for binary and multiclass IDS models.
===============================================================================
"""

import time
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
)

def evaluate_model(
    model,
    X_test,
    y_test,
):
    """
    Evaluate a trained model.

    Returns
    -------
    dict
    """

    # ------------------------------------------------------------
    # Inference latency
    # ------------------------------------------------------------

    start = time.perf_counter()

    probabilities = model.predict_proba(X_test)

    predictions = (probabilities[:,1] >= 0.5).astype(int)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)

    end = time.perf_counter()

    latency = ((end - start) / len(X_test)) * 1e6

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    metrics = {

        "accuracy":
            accuracy_score(y_test, predictions),

        "macro_precision":
            precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            ),

        "weighted_precision":
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            ),

        "macro_recall":
            recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            ),

        "weighted_recall":
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            ),

        "macro_f1":
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            ),

        "weighted_f1":
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            ),

        "latency_us_per_sample":
            latency,
        
        "balanced_accuracy":
            balanced_accuracy_score(
                y_test,
                predictions,
            ),
    }
    
    if probabilities is not None:

        if probabilities.shape[1] == 2:

            metrics["roc_auc"] = roc_auc_score(

                y_test,

                probabilities[:, 1],

            )

        else:

            metrics["roc_auc"] = roc_auc_score(

                y_test,

                probabilities,

                multi_class="ovr",

                average="macro",

            )
        

    report = pd.DataFrame(
        classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        )
    ).transpose()

    matrix = pd.DataFrame(
        confusion_matrix(
            y_test,
            predictions,
        )
    )

    prediction_df = pd.DataFrame({

    "Actual": y_test.values,

    "Predicted": predictions,

    })

    if probabilities is not None:

        if probabilities.shape[1] == 2:

            prediction_df["Probability"] = probabilities[:, 1]

    return {

    "metrics": metrics,

    "classification_report": report,

    "confusion_matrix": matrix,

    "predictions": prediction_df,

    "probabilities": probabilities,

}