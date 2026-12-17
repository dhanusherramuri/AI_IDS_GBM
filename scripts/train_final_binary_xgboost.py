import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import xgboost as xgb

from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from configs.config import *

from utils.logger import get_logger
from utils.data_loader import load_task_data

logger = get_logger("binary_xgboost")

# =============================================================================
# Experiment
# =============================================================================

EXPERIMENT_NAME = "binary_xgboost"

EXPERIMENT_DIR = get_experiment_dir(EXPERIMENT_NAME)

CV_FOLDS = 5

# =============================================================================
# Build Model
# =============================================================================

def build_model():

    return xgb.XGBClassifier(

        objective=XGB_OBJECTIVE,

        eval_metric=XGB_EVAL_METRIC,

        tree_method=XGB_TREE_METHOD,

        device=XGB_DEVICE,

        sampling_method="gradient_based",

        random_state=XGB_RANDOM_STATE,

        n_jobs=-1,

        verbosity=0,

        enable_categorical=False,

    )

# def get_scale_pos_weight(y):

#     counts = y.value_counts()

#     logger.info("Training Distribution")

#     logger.info(counts)

#     minority = counts.min()

#     majority = counts.max()

#     return majority / minority


# =============================================================================
# Load Best Parameters
# =============================================================================

def load_best_parameters():

    path = EXPERIMENT_DIR / "best_params.json"

    with open(path) as f:

        params = json.load(f)

    logger.info("=" * 70)
    logger.info("Best Parameters")
    logger.info("=" * 70)

    for key, value in params.items():

        logger.info(f"{key:25s}: {value}")

    return params

# =============================================================================
# Save Hyperparameter Table
# =============================================================================

def save_hyperparameter_table(best_params):

    df = pd.DataFrame({

        "Parameter": list(best_params.keys()),

        "Value": list(best_params.values()),

    })

    df.to_csv(

        EXPERIMENT_DIR / "hyperparameters.csv",

        index=False,

    )

    fig, ax = plt.subplots(figsize=(6,3))

    ax.axis("off")

    table = ax.table(

        cellText=df.values,

        colLabels=df.columns,

        loc="center",

    )

    table.scale(1.2,1.5)

    plt.savefig(

        EXPERIMENT_DIR/"hyperparameters.png",

        dpi=300,

        bbox_inches="tight",

    )

    plt.close()
    
# =============================================================================
# Train One Fold
# =============================================================================

def train_one_fold(
    X_train,
    y_train,
    X_valid,
    y_valid,
    best_params,
):

    counts = y_train.value_counts()

    scale_pos_weight = counts.max() / counts.min()

    model = build_model()

    model.set_params(

        **best_params,

        scale_pos_weight=scale_pos_weight,

    )

    start_train = time.time()

    model.fit(
    X_train,
    y_train,
    eval_set=[
        (X_train, y_train),
        (X_valid, y_valid),
    ],
    verbose=False,
    )

    end_train = time.time()

    train_time = end_train - start_train

    # ------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------

    train_pred = model.predict(X_train)

    valid_pred = model.predict(X_valid)

    train_prob = model.predict_proba(X_train)[:, 1]

    valid_prob = model.predict_proba(X_valid)[:, 1]

    # ------------------------------------------------------------
    # Training Metrics
    # ------------------------------------------------------------

    train_metrics = {

        "accuracy":
            accuracy_score(y_train, train_pred),

        "precision":
            precision_score(
                y_train,
                train_pred,
                average="macro",
                zero_division=0,
            ),

        "recall":
            recall_score(
                y_train,
                train_pred,
                average="macro",
                zero_division=0,
            ),

        "macro_f1":
            f1_score(
                y_train,
                train_pred,
                average="macro",
                zero_division=0,
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_train,
                train_pred,
            ),

        "roc_auc":
            roc_auc_score(
                y_train,
                train_prob,
            ),

    }

    # ------------------------------------------------------------
    # Validation Metrics
    # ------------------------------------------------------------

    valid_metrics = {

        "accuracy":
            accuracy_score(y_valid, valid_pred),

        "precision":
            precision_score(
                y_valid,
                valid_pred,
                average="macro",
                zero_division=0,
            ),

        "recall":
            recall_score(
                y_valid,
                valid_pred,
                average="macro",
                zero_division=0,
            ),

        "macro_f1":
            f1_score(
                y_valid,
                valid_pred,
                average="macro",
                zero_division=0,
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_valid,
                valid_pred,
            ),

        "roc_auc":
            roc_auc_score(
                y_valid,
                valid_prob,
            ),

    }

    return {

        "model": model,

        "training_time": train_time,

        "train_metrics": train_metrics,

        "valid_metrics": valid_metrics,

    }


# =============================================================================
# Cross Validation
# =============================================================================

def run_cross_validation(
    X,
    y,
    best_params,
):

    logger.info("")
    logger.info("=" * 70)
    logger.info("5-FOLD CROSS VALIDATION")
    logger.info("=" * 70)

    cv = StratifiedKFold(

        n_splits=CV_FOLDS,

        shuffle=True,

        random_state=RANDOM_STATE,

    )

    fold_results = []

    for fold, (train_idx, valid_idx) in enumerate(

        cv.split(X, y),

        start=1,

    ):

        logger.info("")
        logger.info(f"Fold {fold}/{CV_FOLDS}")

        X_train = X.iloc[train_idx]

        y_train = y.iloc[train_idx]

        X_valid = X.iloc[valid_idx]

        y_valid = y.iloc[valid_idx]

        result = train_one_fold(

            X_train,

            y_train,

            X_valid,

            y_valid,

            best_params,

        )

        train = result["train_metrics"]

        valid = result["valid_metrics"]

        logger.info(
            f"Train Accuracy : {train['accuracy']:.5f}"
        )

        logger.info(
            f"Valid Accuracy : {valid['accuracy']:.5f}"
        )

        logger.info(
            f"Train Macro F1 : {train['macro_f1']:.5f}"
        )

        logger.info(
            f"Valid Macro F1 : {valid['macro_f1']:.5f}"
        )

        fold_results.append({

            "Fold": fold,

            "Train Accuracy": train["accuracy"],

            "Validation Accuracy": valid["accuracy"],

            "Train Precision": train["precision"],

            "Validation Precision": valid["precision"],

            "Train Recall": train["recall"],

            "Validation Recall": valid["recall"],

            "Train Macro F1": train["macro_f1"],

            "Validation Macro F1": valid["macro_f1"],

            "Train Balanced Accuracy":
                train["balanced_accuracy"],

            "Validation Balanced Accuracy":
                valid["balanced_accuracy"],

            "Train ROC AUC":
                train["roc_auc"],

            "Validation ROC AUC":
                valid["roc_auc"],

            "Training Time":
                result["training_time"],

        })

    fold_df = pd.DataFrame(fold_results)

    fold_df.to_csv(

        EXPERIMENT_DIR / "fold_metrics.csv",

        index=False,

    )

    summary = pd.DataFrame({

        "Metric": fold_df.columns[1:],

        "Mean": fold_df.iloc[:,1:].mean().values,

        "Std": fold_df.iloc[:,1:].std().values,

    })

    summary.to_csv(

        EXPERIMENT_DIR / "average_metrics.csv",

        index=False,

    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("Cross Validation Completed")
    logger.info("=" * 70)

    return fold_df

# =============================================================================
# Cross Validation Plots
# =============================================================================

def generate_cv_plots(fold_df):

    # ============================================================
    # Accuracy
    # ============================================================

    plt.figure(figsize=(8,5))

    plt.plot(
        fold_df["Fold"],
        fold_df["Train Accuracy"],
        marker="o",
        linewidth=2,
        label="Training",
    )

    plt.plot(
        fold_df["Fold"],
        fold_df["Validation Accuracy"],
        marker="s",
        linewidth=2,
        label="Validation",
    )

    plt.xlabel("Fold")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        EXPERIMENT_DIR / "cv_accuracy.png",
        dpi=300,
    )

    plt.close()

    # ============================================================
    # Macro F1
    # ============================================================

    plt.figure(figsize=(8,5))

    plt.plot(
        fold_df["Fold"],
        fold_df["Train Macro F1"],
        marker="o",
        linewidth=2,
        label="Training",
    )

    plt.plot(
        fold_df["Fold"],
        fold_df["Validation Macro F1"],
        marker="s",
        linewidth=2,
        label="Validation",
    )

    plt.xlabel("Fold")
    plt.ylabel("Macro F1")
    plt.title("Training vs Validation Macro F1")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        EXPERIMENT_DIR / "cv_macro_f1.png",
        dpi=300,
    )

    plt.close()

    # ============================================================
    # ROC AUC
    # ============================================================

    plt.figure(figsize=(8,5))

    plt.plot(
        fold_df["Fold"],
        fold_df["Train ROC AUC"],
        marker="o",
        linewidth=2,
        label="Training",
    )

    plt.plot(
        fold_df["Fold"],
        fold_df["Validation ROC AUC"],
        marker="s",
        linewidth=2,
        label="Validation",
    )

    plt.xlabel("Fold")
    plt.ylabel("ROC AUC")
    plt.title("Training vs Validation ROC-AUC")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        EXPERIMENT_DIR / "cv_roc_auc.png",
        dpi=300,
    )

    plt.close()

    # ============================================================
    # Training Time
    # ============================================================

    plt.figure(figsize=(8,5))

    plt.bar(
        fold_df["Fold"].astype(str),
        fold_df["Training Time"],
    )

    plt.xlabel("Fold")
    plt.ylabel("Seconds")
    plt.title("Training Time per Fold")

    plt.tight_layout()

    plt.savefig(
        EXPERIMENT_DIR / "cv_training_time.png",
        dpi=300,
    )

    plt.close()

    # ============================================================
    # Summary Metrics
    # ============================================================

    metrics = [

        "Validation Accuracy",

        "Validation Precision",

        "Validation Recall",

        "Validation Macro F1",

        "Validation Balanced Accuracy",

        "Validation ROC AUC",

    ]

    means = [

        fold_df[col].mean()

        for col in metrics

    ]

    plt.figure(figsize=(10,5))

    plt.bar(metrics, means)

    plt.xticks(rotation=30, ha="right")

    plt.ylabel("Score")

    plt.title("Average Validation Metrics")

    plt.tight_layout()

    plt.savefig(

        EXPERIMENT_DIR / "cv_metric_summary.png",

        dpi=300,

    )

    plt.close()

    logger.info("Cross Validation plots generated.")
    
# =============================================================================
# Final Model Training
# =============================================================================

def train_final_model(
    X_train,
    y_train,
    best_params,
):

    logger.info("")
    logger.info("=" * 70)
    logger.info("FINAL MODEL TRAINING")
    logger.info("=" * 70)

    counts = y_train.value_counts()

    scale_pos_weight = counts.max() / counts.min()

    logger.info(f"Training Samples : {len(X_train):,}")
    logger.info(f"Features         : {X_train.shape[1]}")

    model = build_model()

    model.set_params(

        **best_params,

        scale_pos_weight=scale_pos_weight,

    )

    start = time.time()

    model.fit(

        X_train,

        y_train,

        verbose=False,

    )

    elapsed = time.time() - start

    logger.info("")
    logger.info(f"Training Time : {elapsed:.2f} seconds")

    return model


# =============================================================================
# Save Model
# =============================================================================

def save_model(model):

    model_path = EXPERIMENT_DIR / "model.joblib"

    joblib.dump(

        model,

        model_path,

    )

    logger.info("")
    logger.info(f"Model Saved : {model_path}")


# =============================================================================
# Feature Importance
# =============================================================================

def save_feature_importance(
    model,
    X_train,
):

    importance = pd.DataFrame({

        "Feature": X_train.columns,

        "Importance": model.feature_importances_,

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False,

    )

    importance.to_csv(

        EXPERIMENT_DIR / "feature_importance.csv",

        index=False,

    )

    logger.info("Feature Importance Saved.")

    return importance


# =============================================================================
# Feature Importance Plot
# =============================================================================

def plot_feature_importance(

    importance,

):

    plt.figure(

        figsize=(8,6)

    )

    plt.barh(

        importance["Feature"],

        importance["Importance"],

    )

    plt.gca().invert_yaxis()

    plt.xlabel("Importance")

    plt.ylabel("Feature")

    plt.title("Feature Importance")

    plt.tight_layout()

    plt.savefig(

        EXPERIMENT_DIR / "feature_importance.png",

        dpi=300,

    )

    plt.close()

    logger.info("Feature Importance Plot Saved.")
    
# =============================================================================
# Evaluate Model
# =============================================================================

def evaluate_model(
    model,
    X_test,
    y_test,
):

    logger.info("")
    logger.info("=" * 70)
    logger.info("FINAL TEST EVALUATION")
    logger.info("=" * 70)

    # -------------------------------------------------------------------------
    # Prediction
    # -------------------------------------------------------------------------

    start = time.time()

    probabilities = model.predict_proba(X_test)

    predictions = (probabilities[:,1] >= 0.5).astype(int)

    end = time.time()

    latency = (

        (end - start)

        / len(X_test)

    ) * 1e6

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------

    metrics = {

        "accuracy":
            accuracy_score(
                y_test,
                predictions,
            ),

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

        "balanced_accuracy":
            balanced_accuracy_score(
                y_test,
                predictions,
            ),

        "roc_auc":
            roc_auc_score(
                y_test,
                probabilities[:,1],
            ),

        "latency_us_per_sample":
            latency,

    }
    # -------------------------------------------------------------------------
    # Classification Report
    # -------------------------------------------------------------------------

    report = pd.DataFrame(

        classification_report(

            y_test,

            predictions,

            output_dict=True,

            zero_division=0,

        )

    ).transpose()

    # -------------------------------------------------------------------------
    # Confusion Matrix
    # -------------------------------------------------------------------------

    matrix = confusion_matrix(

        y_test,

        predictions,

    )

    matrix_df = pd.DataFrame(matrix)

    # -------------------------------------------------------------------------
    # Predictions DataFrame
    # -------------------------------------------------------------------------

    prediction_df = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": predictions,

        "Probability_Attack": probabilities[:, 0],

        "Probability_Benign": probabilities[:, 1],

    })

    # -------------------------------------------------------------------------
    # Print Metrics
    # -------------------------------------------------------------------------

    logger.info("")
    logger.info("=" * 70)
    logger.info("Final Test Metrics")
    logger.info("=" * 70)

    for key, value in metrics.items():

        logger.info(f"{key:25s}: {value:.6f}")
    
    return {

    "metrics": metrics,

    "classification_report": report,

    "confusion_matrix": matrix_df,

    "predictions": prediction_df,

    "probabilities": probabilities,

    "prediction_labels": predictions,

    }
    
# =============================================================================
# Save Results
# =============================================================================

def save_results(results):

    # ----------------------------------------------------------
    # Metrics
    # ----------------------------------------------------------

    metrics_df = pd.DataFrame(

        [results["metrics"]]

    )

    metrics_df.to_csv(

        EXPERIMENT_DIR / "final_test_metrics.csv",

        index=False,

    )

    # ----------------------------------------------------------
    # Classification Report
    # ----------------------------------------------------------

    results["classification_report"].to_csv(

        EXPERIMENT_DIR / "classification_report.csv",

        index=True,

    )

    # ----------------------------------------------------------
    # Confusion Matrix CSV
    # ----------------------------------------------------------

    results["confusion_matrix"].to_csv(

        EXPERIMENT_DIR / "confusion_matrix.csv",

        index=False,

    )

    # ----------------------------------------------------------
    # Predictions
    # ----------------------------------------------------------

    results["predictions"].to_csv(

        EXPERIMENT_DIR / "predictions.csv",

        index=False,

    )

    logger.info("Evaluation CSV files saved.")


# =============================================================================
# Confusion Matrix Plot
# =============================================================================

def plot_confusion_matrix(results):

    disp = ConfusionMatrixDisplay(

        confusion_matrix=results["confusion_matrix"].values,

    )

    fig, ax = plt.subplots(figsize=(6,6))

    disp.plot(

        ax=ax,

        colorbar=False,

    )

    plt.title("Confusion Matrix")

    plt.tight_layout()

    plt.savefig(

        EXPERIMENT_DIR / "confusion_matrix.png",

        dpi=300,

    )

    plt.close()

    logger.info("Confusion Matrix Saved.")


# =============================================================================
# ROC Curve
# =============================================================================

def plot_roc_curve(

    y_test,

    probabilities,

):

    fig, ax = plt.subplots(figsize=(6,6))

    RocCurveDisplay.from_predictions(

        y_test,

        probabilities[:,1],

        ax=ax,

    )

    plt.tight_layout()

    plt.savefig(

        EXPERIMENT_DIR / "roc_curve.png",

        dpi=300,

    )

    plt.close()

    logger.info("ROC Curve Saved.")


# =============================================================================
# Precision Recall Curve
# =============================================================================

def plot_precision_recall_curve(

    y_test,

    probabilities,

):

    fig, ax = plt.subplots(figsize=(6,6))

    PrecisionRecallDisplay.from_predictions(

        y_test,

        probabilities[:,1],

        ax=ax,

    )

    plt.tight_layout()

    plt.savefig(

        EXPERIMENT_DIR / "precision_recall_curve.png",

        dpi=300,

    )

    plt.close()

    logger.info("Precision Recall Curve Saved.")


# =============================================================================
# Experiment Summary
# =============================================================================

def save_experiment_summary(

    best_params,

    fold_df,

    results,
    
    num_features,

):

    summary = {

        "Algorithm":

            "XGBoost",

        "Task":

            "Binary Classification",

        "Number of Features":
            int(num_features),

        "CV Mean Accuracy":

            float(

                fold_df["Validation Accuracy"].mean()

            ),

        "CV Std Accuracy":

            float(

                fold_df["Validation Accuracy"].std()

            ),

        "Final Test Accuracy":

            float(

                results["metrics"]["accuracy"]

            ),

        "Final Macro F1":

            float(

                results["metrics"]["macro_f1"]

            ),

        "Final ROC AUC":

            float(

                results["metrics"]["roc_auc"]

            ),

        "Best Parameters":

            best_params,

    }

    with open(

        EXPERIMENT_DIR / "experiment_summary.json",

        "w",

    ) as f:

        json.dump(

            summary,

            f,

            indent=4,

        )

    logger.info("Experiment Summary Saved.")
    

# =============================================================================
# Main
# =============================================================================

def main():

    logger.info("=" * 70)
    logger.info("Final Binary XGBoost Experiment")
    logger.info("=" * 70)

    # -------------------------------------------------------------------------
    # Load Dataset
    # -------------------------------------------------------------------------

    data = load_task_data(TASK_BINARY)

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    feature_names = data["feature_names"]
    label_map = data["label_map"]
    scaler = data["scaler"]

    logger.info(f"Training Samples : {len(X_train):,}")
    logger.info(f"Testing Samples  : {len(X_test):,}")
    logger.info(f"Features         : {X_train.shape[1]}")

    # -------------------------------------------------------------------------
    # Load Hyperparameters
    # -------------------------------------------------------------------------

    best_params = load_best_parameters()

    save_hyperparameter_table(best_params)

    # -------------------------------------------------------------------------
    # Cross Validation
    # -------------------------------------------------------------------------

    fold_df = run_cross_validation(
        X_train,
        y_train,
        best_params,
    )

    generate_cv_plots(fold_df)

    # -------------------------------------------------------------------------
    # Train Final Model
    # -------------------------------------------------------------------------

    model = train_final_model(
        X_train,
        y_train,
        best_params,
    )

    save_model(model)

    # -------------------------------------------------------------------------
    # Feature Importance
    # -------------------------------------------------------------------------

    importance = save_feature_importance(
        model,
        X_train,
    )

    plot_feature_importance(
        importance,
    )

    # -------------------------------------------------------------------------
    # Final Evaluation
    # -------------------------------------------------------------------------

    results = evaluate_model(
        model,
        X_test,
        y_test,
    )

    save_results(results)

    plot_confusion_matrix(results)

    plot_roc_curve(
        y_test,
        results["probabilities"],
    )

    plot_precision_recall_curve(
        y_test,
        results["probabilities"],
    )

    # -------------------------------------------------------------------------
    # Experiment Summary
    # -------------------------------------------------------------------------

    save_experiment_summary(
        best_params=best_params,
        fold_df=fold_df,
        results=results,
        num_features=X_train.shape[1],
    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("Binary XGBoost Experiment Completed Successfully")
    logger.info("=" * 70)


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":

    main()
    
    
# def train_final_model(
#     X_train,
#     y_train,
#     best_params,
# ):
#     """
#     Train the final XGBoost model on the complete training dataset.
#     """

#     logger.info("")
#     logger.info("=" * 70)
#     logger.info("Training Final Binary XGBoost Model")
#     logger.info("=" * 70)

#     counts = y_train.value_counts()

#     scale_pos_weight = counts[0] / counts[1]

#     model = build_model()

#     model.set_params(

#         **best_params,

#         scale_pos_weight=scale_pos_weight,

#     )
    

#     start = time.time()
    
#     logger.info(f"X_train shape : {X_train.shape}")
#     logger.info(f"y_train shape : {y_train.shape}")

#     model.fit(

#         X_train,

#         y_train,

#         verbose=True,

#     )
    
#     # logger.info(f"Best Iteration : {model.best_iteration}")
#     logger.info(f"Number of Trees : {model.n_estimators}")
    
#     importance = pd.DataFrame({
#     "Feature": X_train.columns,
#     "Importance": model.feature_importances_,
#     })

#     importance = importance.sort_values(
#         by="Importance",
#         ascending=False,
#     )

#     importance.to_csv(
#         EXPERIMENT_DIR / "feature_importance.csv",
#         index=False,
#     )

#     elapsed = time.time() - start

#     logger.info("")
#     logger.info(f"Training Time : {elapsed:.2f} seconds")
    
    
#     return model

# def save_model(model):
#     """
#     Save trained model.
#     """

#     model_path = EXPERIMENT_DIR / "model.joblib"

#     joblib.dump(model, model_path)

#     logger.info("")
#     logger.info("=" * 70)
#     logger.info(f"Model saved : {model_path}")
    
# def save_results(results):
#     """
#     Save evaluation outputs.
#     """

#     pd.DataFrame(
#         [results["metrics"]]
#     ).to_csv(

#         EXPERIMENT_DIR / "metrics.csv",

#         index=False,

#     )

#     results["classification_report"].to_csv(

#         EXPERIMENT_DIR / "classification_report.csv",

#         index=True,

#     )

#     results["confusion_matrix"].to_csv(

#         EXPERIMENT_DIR / "confusion_matrix.csv",

#         index=False,

#     )

#     results["predictions"].to_csv(

#         EXPERIMENT_DIR / "predictions.csv",

#         index=False,

#     )

#     logger.info("")
#     logger.info("=" * 70)
#     logger.info("Evaluation results saved.")



# def main():

#     logger.info("=" * 70)
#     logger.info("Final Binary XGBoost")
#     logger.info("=" * 70)

#     data = load_task_data(TASK_BINARY)

#     X_train = data["X_train"]
#     y_train = data["y_train"]

#     X_test = data["X_test"]
#     y_test = data["y_test"]

#     logger.info(f"Training Samples : {len(X_train):,}")
#     logger.info(f"Testing Samples  : {len(X_test):,}")
#     logger.info(f"Features         : {len(data['feature_names'])}")

#     best_params = load_best_parameters()
    
#     hyper = pd.DataFrame({

#     "Parameter": best_params.keys(),

#     "Value": best_params.values(),

#     })

#     hyper.to_csv(

#         EXPERIMENT_DIR/"hyperparameters.csv",

#         index=False,

#     )
    
#     fig, ax = plt.subplots(figsize=(6,3))

#     ax.axis("off")

#     table = ax.table(

#         cellText=hyper.values,

#         colLabels=hyper.columns,

#         loc="center",

#     )

#     table.scale(1.2,1.5)

#     plt.savefig(

#         EXPERIMENT_DIR/"hyperparameters.png",

#         dpi=300,

#         bbox_inches="tight",

#     )

#     plt.close()

#     model = train_final_model(

#         X_train,
#         y_train,
#         best_params,

#     )

#     save_model(model)

#     results = evaluate_model(

#         model,

#         X_test,

#         y_test,

#     )

#     logger.info("")
#     logger.info("=" * 70)
#     logger.info("Final Test Metrics")
#     logger.info("=" * 70)

#     for metric, value in results["metrics"].items():

#         logger.info(f"{metric:25s}: {value:.6f}")

#     save_results(results)
    
#     plot_confusion_matrix(

#     results["confusion_matrix"].values,

#     EXPERIMENT_DIR / "confusion_matrix.png",

#     )

#     plot_roc_curve(

#         y_test,

#         results["probabilities"][:, 1],

#         EXPERIMENT_DIR / "roc_curve.png",

#     )

#     plot_precision_recall_curve(

#         y_test,

#         results["probabilities"][:, 1],

#         EXPERIMENT_DIR / "precision_recall_curve.png",

#     )

#     importance = pd.read_csv(

#         EXPERIMENT_DIR / "feature_importance.csv"

#     )

#     plot_feature_importance(

#         importance,

#         EXPERIMENT_DIR / "feature_importance.png",

#     )

#     logger.info("")
#     logger.info("=" * 70)
#     logger.info("Binary XGBoost Completed Successfully")
#     logger.info("=" * 70)
    
# if __name__ == "__main__":
#     main()