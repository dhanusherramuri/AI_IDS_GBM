import json
import time
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

from sklearn.metrics import (
    f1_score,
    accuracy_score
)

from configs.config import *

from utils.logger import get_logger

from utils.data_loader import load_task_data

from utils.evaluator import evaluate_model

from utils.plotter import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_feature_importance,
)

logger = get_logger("binary_xgboost")

EXPERIMENT_DIR = get_experiment_dir("binary_xgboost")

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

def get_scale_pos_weight(y):

    counts = y.value_counts()

    logger.info("Training Distribution")

    logger.info(counts)

    minority = counts.min()

    majority = counts.max()

    return majority / minority


def load_best_parameters():
    """
    Load the best Stage-2 parameters.
    """

    path = EXPERIMENT_DIR / "best_params.json"

    with open(path, "r") as f:
        params = json.load(f)

    logger.info("")
    logger.info("=" * 70)
    logger.info("Loaded Best Parameters")
    logger.info(params)

    return params


def train_final_model(
    X_train,
    y_train,
    best_params,
):
    """
    Train the final XGBoost model on the complete training dataset.
    """

    logger.info("")
    logger.info("=" * 70)
    logger.info("Training Final Binary XGBoost Model")
    logger.info("=" * 70)

    counts = y_train.value_counts()

    scale_pos_weight = counts[0] / counts[1]

    model = build_model()

    model.set_params(

        **best_params,

        scale_pos_weight=scale_pos_weight,

    )
    

    start = time.time()
    
    logger.info(f"X_train shape : {X_train.shape}")
    logger.info(f"y_train shape : {y_train.shape}")

    model.fit(

        X_train,

        y_train,

        verbose=True,

    )
    
    # logger.info(f"Best Iteration : {model.best_iteration}")
    logger.info(f"Number of Trees : {model.n_estimators}")
    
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

    elapsed = time.time() - start

    logger.info("")
    logger.info(f"Training Time : {elapsed:.2f} seconds")
    
    
    return model

def save_model(model):
    """
    Save trained model.
    """

    model_path = EXPERIMENT_DIR / "model.joblib"

    joblib.dump(model, model_path)

    logger.info("")
    logger.info("=" * 70)
    logger.info(f"Model saved : {model_path}")
    
def save_results(results):
    """
    Save evaluation outputs.
    """

    pd.DataFrame(
        [results["metrics"]]
    ).to_csv(

        EXPERIMENT_DIR / "metrics.csv",

        index=False,

    )

    results["classification_report"].to_csv(

        EXPERIMENT_DIR / "classification_report.csv",

        index=True,

    )

    results["confusion_matrix"].to_csv(

        EXPERIMENT_DIR / "confusion_matrix.csv",

        index=False,

    )

    results["predictions"].to_csv(

        EXPERIMENT_DIR / "predictions.csv",

        index=False,

    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("Evaluation results saved.")



def main():

    logger.info("=" * 70)
    logger.info("Final Binary XGBoost")
    logger.info("=" * 70)

    data = load_task_data(TASK_BINARY)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    logger.info(f"Training Samples : {len(X_train):,}")
    logger.info(f"Testing Samples  : {len(X_test):,}")
    logger.info(f"Features         : {len(data['feature_names'])}")

    best_params = load_best_parameters()

    model = train_final_model(

        X_train,
        y_train,
        best_params,

    )

    save_model(model)

    results = evaluate_model(

        model,

        X_test,

        y_test,

    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("Final Test Metrics")
    logger.info("=" * 70)

    for metric, value in results["metrics"].items():

        logger.info(f"{metric:25s}: {value:.6f}")

    save_results(results)
    
    plot_confusion_matrix(

    results["confusion_matrix"].values,

    EXPERIMENT_DIR / "confusion_matrix.png",

    )

    plot_roc_curve(

        y_test,

        results["probabilities"][:, 1],

        EXPERIMENT_DIR / "roc_curve.png",

    )

    plot_precision_recall_curve(

        y_test,

        results["probabilities"][:, 1],

        EXPERIMENT_DIR / "precision_recall_curve.png",

    )

    importance = pd.read_csv(

        EXPERIMENT_DIR / "feature_importance.csv"

    )

    plot_feature_importance(

        importance,

        EXPERIMENT_DIR / "feature_importance.png",

    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("Binary XGBoost Completed Successfully")
    logger.info("=" * 70)
    
if __name__ == "__main__":
    main()