"""
===============================================================================
Generic Training Utilities

Author : Dhanush Rajkumar

Reusable trainer for XGBoost and LightGBM.

===============================================================================
"""

import time
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    ParameterGrid,
    StratifiedKFold,
)

from sklearn.metrics import f1_score


class GridSearchTrainer:

    def __init__(
        self,
        estimator,
        param_grid,
        cv=5,
        random_state=42,
    ):

        self.estimator = estimator

        self.param_grid = list(ParameterGrid(param_grid))

        self.cv = cv

        self.random_state = random_state

        self.results = []

    def search(
        self,
        X,
        y,
        sample_weight=None,
        logger=None,
    ):

        best_score = -1

        best_model = None

        best_params = None

        skf = StratifiedKFold(

            n_splits=self.cv,

            shuffle=True,

            random_state=self.random_state,

        )

        total = len(self.param_grid)

        for i, params in enumerate(self.param_grid, start=1):

            if logger:
                logger.info("=" * 60)
                logger.info(f"Combination {i}/{total}")
                logger.info(params)

            fold_scores = []

            start = time.time()

            for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y), start=1):

                X_train = X.iloc[train_idx]

                y_train = y.iloc[train_idx]

                X_valid = X.iloc[valid_idx]

                y_valid = y.iloc[valid_idx]

                model = self.estimator.set_params(**params)

                if sample_weight is not None:

                    sw = np.array([sample_weight[c] for c in y_train])

                    model.fit(
                        X_train,
                        y_train,
                        sample_weight=sw,
                    )

                else:

                    model.fit(
                        X_train,
                        y_train,
                    )

                pred = model.predict(X_valid)

                score = f1_score(
                    y_valid,
                    pred,
                    average="macro",
                )

                fold_scores.append(score)

                if logger:
                    logger.info(
                        f"Fold {fold}: {score:.6f}"
                    )

            elapsed = time.time() - start

            mean_score = np.mean(fold_scores)

            std_score = np.std(fold_scores)

            self.results.append({

                "params": params,

                "mean_macro_f1": mean_score,

                "std_macro_f1": std_score,

                "training_time": elapsed,

            })

            if logger:

                logger.info(f"Mean : {mean_score:.6f}")

                logger.info(f"Std  : {std_score:.6f}")

            if mean_score > best_score:

                best_score = mean_score

                best_params = params

                best_model = self.estimator.set_params(**params)

        return {

            "best_model": best_model,

            "best_params": best_params,

            "best_score": best_score,

            "cv_results": pd.DataFrame(self.results),

        }