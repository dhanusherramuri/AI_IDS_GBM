import json
import time
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

from sklearn.model_selection import (
    ParameterGrid,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from sklearn.metrics import (
    f1_score,
    accuracy_score
)

from configs.config import *

from utils.logger import get_logger

from utils.data_loader import load_task_data

from utils.evaluator import evaluate_model

logger = get_logger("binary_xgboost")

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

def create_tuning_subset(
    X,
    y,
):

    splitter = StratifiedShuffleSplit(

        n_splits=1,

        train_size=TUNING_FRACTION,

        random_state=RANDOM_STATE,

    )

    train_index, _ = next(

        splitter.split(X, y)

    )

    return (

        X.iloc[train_index].reset_index(drop=True),

        y.iloc[train_index].reset_index(drop=True),

    )

def get_scale_pos_weight(y):

    counts = y.value_counts()

    logger.info("Training Distribution")

    logger.info(counts)

    minority = counts.min()

    majority = counts.max()

    return majority / minority

def train_one_fold(
    X_train,
    y_train,
    X_valid,
    y_valid,
    params,
):
    """
    Train one XGBoost model for a single CV fold.

    Returns
    -------
    macro_f1 : float
    accuracy : float
    """

    # ------------------------------------------------------------
    # Compute class imbalance
    # ------------------------------------------------------------

    counts = y_train.value_counts()

    scale_pos_weight = counts.max() / counts.min()

    # ------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------

    model = build_model()

    model.set_params(

        **params,

        scale_pos_weight=scale_pos_weight,

        early_stopping_rounds=EARLY_STOPPING_ROUNDS,

    )

    # ------------------------------------------------------------
    # Train
    # ------------------------------------------------------------

    model.fit(

        X_train,

        y_train,

        eval_set=[(X_valid, y_valid)],

        verbose=False,

    )

    # ------------------------------------------------------------
    # Validation predictions
    # ------------------------------------------------------------

    predictions = model.predict(X_valid)

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    macro_f1 = f1_score(

        y_valid,

        predictions,

        average="macro",

        zero_division=0,

    )

    accuracy = accuracy_score(

        y_valid,

        predictions,

    )

    return {
    "macro_f1": macro_f1,
    "accuracy": accuracy,
    "best_iteration": model.best_iteration,
    "best_score": getattr(model, "best_score", None),
    }

def grid_search(
    X,
    y,
    param_grid,
    experiment_name,
):
    """
    Stage-1 Grid Search using 5-Fold Stratified Cross Validation.

    Returns
    -------
    dict
        Best hyperparameters.
    """

    logger.info("")
    logger.info("=" * 70)
    logger.info(f"{experiment_name.upper()} Grid Search")
    logger.info("=" * 70)

    cv = StratifiedKFold(

        n_splits=CV_FOLDS,

        shuffle=True,

        random_state=RANDOM_STATE,

    )

    results = []

    best_score = -1.0

    best_params = None

    grid = list(ParameterGrid(param_grid))

    total = len(grid)

    logger.info(f"Total Parameter Combinations : {total}")

    for idx, params in enumerate(grid, start=1):

        logger.info("")
        logger.info("-" * 70)
        logger.info(f"Combination {idx}/{total}")
        logger.info(params)

        fold_f1 = []

        fold_accuracy = []

        start = time.time()
        
        fold_best_iteration = []

        for fold, (train_idx, valid_idx) in enumerate(
            cv.split(X, y),
            start=1,
        ):

            X_train = X.iloc[train_idx]

            y_train = y.iloc[train_idx]

            X_valid = X.iloc[valid_idx]

            y_valid = y.iloc[valid_idx]

            result = train_one_fold(
                X_train,
                y_train,
                X_valid,
                y_valid,
                params,
            )

            fold_f1.append(result["macro_f1"])
            fold_accuracy.append(result["accuracy"])
            fold_best_iteration.append(result["best_iteration"])

            logger.info(
                f"Fold {fold} | "
                f"Macro-F1={result['macro_f1']:.5f} | "
                f"Accuracy={result['accuracy']:.5f}"
            )
            

        mean_best_iteration = int(np.mean(fold_best_iteration))
        
        elapsed = time.time() - start

        mean_f1 = np.mean(fold_f1)

        std_f1 = np.std(fold_f1)

        mean_acc = np.mean(fold_accuracy)

        logger.info("")
        logger.info(f"Mean Macro-F1 : {mean_f1:.5f}")
        logger.info(f"Mean Accuracy : {mean_acc:.5f}")
        logger.info(f"Std F1        : {std_f1:.5f}")
        logger.info(f"Time          : {elapsed:.1f} sec")

        results.append({

            **params,

            "macro_f1": mean_f1,
            "accuracy": mean_acc,
            "best_iteration": mean_best_iteration,
            "std_f1": std_f1,
            "time_sec": elapsed,

        })

        pd.DataFrame(results).sort_values(

            by="macro_f1",

            ascending=False,

        ).to_csv(

            RESULTS_CSV_DIR / f"binary_{experiment_name}_results.csv",

            index=False,

        )

        if mean_f1 > best_score:

            best_score = mean_f1

            best_params = params.copy()

            logger.info("")
            logger.info("★★★★★ New Best Model ★★★★★")
            logger.info(best_params)
            logger.info(f"Macro-F1 : {best_score:.5f}")

    logger.info("")
    logger.info("=" * 70)
    logger.info(f"{experiment_name.upper()} Grid Search Complete")
    logger.info("=" * 70)

    logger.info(f"Best Macro-F1 : {best_score:.5f}")
    logger.info(f"Best Params   : {best_params}")

    with open(

        RESULTS_REPORTS_DIR / f"binary_{experiment_name}_best_params.json",

        "w",

    ) as f:

        json.dump(

            best_params,

            f,

            indent=4,

        )

    return best_params
    
def main():

    logger.info("=" * 70)

    logger.info("Binary XGBoost")

    logger.info("=" * 70)

    data = load_task_data(TASK_BINARY)

    X_train = data["X_train"]

    y_train = data["y_train"]

    X_test = data["X_test"]

    y_test = data["y_test"]

    logger.info(f"Train Samples : {len(X_train):,}")

    logger.info(f"Test Samples  : {len(X_test):,}")

    logger.info(f"Features      : {len(data['feature_names'])}")

    X_tune, y_tune = create_tuning_subset(

        X_train,

        y_train,

    )

    logger.info("")

    logger.info(f"Tuning Samples : {len(X_tune):,}")

    scale_pos_weight = get_scale_pos_weight(y_tune)

    logger.info(f"Scale Pos Weight : {scale_pos_weight:.4f}")
    
    logger.info("")
    logger.info("Starting Stage 1")

    best_stage1 = grid_search(

        X_tune,

        y_tune,

        STAGE1_PARAM_GRID,

        "stage1",

    )

    logger.info("")
    logger.info("Starting Stage 2")

    best_stage2 = grid_search(

        X_tune,

        y_tune,

        STAGE2_PARAM_GRID,

        "stage2",

    )

    logger.info("")
    logger.info("=" * 70)
    logger.info("Final Best Parameters")
    logger.info(best_stage2)
    

if __name__ == "__main__":

    main()