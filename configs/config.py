"""
===============================================================================
AI_IDS_2 Configuration

Author : Dhanush Rajkumar
Project: Optimized Gradient Boosting Framework for IoT Intrusion Detection
Paper  : Almahaqeri et al. (Scientific Reports, 2026)

This is the ONLY file where project paths and global settings should be defined.
All other scripts should import configuration from here.

Example:
    from configs.config import PREPARED_BINARY_DIR
===============================================================================
"""

from pathlib import Path
import platform


# ==============================================================================
# PROJECT ROOT
# ==============================================================================

# AI_IDS_2/
# ├── configs/
# │     └── config.py
# # Therefore:
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ==============================================================================
# EXPERIMENT DIRECTORY
# ==============================================================================

def get_experiment_dir(experiment_name):

    experiment_dir = RESULTS_DIR / experiment_name

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return experiment_dir

# ==============================================================================
# DIRECTORY STRUCTURE
# ==============================================================================

# Raw Dataset
DATASET_DIR = PROJECT_ROOT / "Dataset_ORG"
RAW_DATA_DIR = DATASET_DIR / "MERGED_CSV"

# Prepared datasets
PREPARED_DIR = PROJECT_ROOT / "prepared"

PREPARED_BINARY_DIR = PREPARED_DIR / "binary"
PREPARED_MC8_DIR = PREPARED_DIR / "multiclass8"
PREPARED_MC34_DIR = PREPARED_DIR / "multiclass34"

# Utility folders
CONFIG_DIR = PROJECT_ROOT / "configs"
UTILS_DIR = PROJECT_ROOT / "utils"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Outputs
MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_CSV_DIR = RESULTS_DIR / "csv"
RESULTS_FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_REPORTS_DIR = RESULTS_DIR / "reports"
RESULTS_LOGS_DIR = RESULTS_DIR / "logs"

# Optional
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# ==============================================================================
# CREATE DIRECTORIES IF THEY DON'T EXIST
# ==============================================================================

for directory in [
    MODELS_DIR,
    RESULTS_DIR,
    RESULTS_CSV_DIR,
    RESULTS_FIGURES_DIR,
    RESULTS_REPORTS_DIR,
    RESULTS_LOGS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# GLOBAL SETTINGS
# ==============================================================================

RANDOM_STATE = 42

N_JOBS = -1

CV_FOLDS = 5

EARLY_STOPPING_ROUNDS = 25

SCORING = "f1_macro"

# ==============================================================================
# TRAINING CONFIGURATION
# ==============================================================================

# Fraction of training data used for hyperparameter tuning
TUNING_FRACTION = 0.15

# Stage 1 Grid Search
STAGE1_PARAM_GRID = {

    "max_depth": [6, 8],

    "learning_rate": [0.05, 0.1],

    "n_estimators": [300, 500],

}

# Stage 2 search is generated automatically around Stage 1 winner
# ==============================================================================
# STAGE 2 GRID SEARCH
# ==============================================================================
STAGE2_PARAM_GRID = {

    "learning_rate": [0.10],

    "max_depth": [6],

    "n_estimators": [500],

    "subsample": [0.80, 0.90, 1.00],

    "colsample_bytree": [0.80, 0.90, 1.00],

    "min_child_weight": [1, 3, 5],

    "gamma": [0.0, 0.1, 0.3],

}

# XGBoost defaults
XGB_OBJECTIVE = "binary:logistic"

XGB_EVAL_METRIC = "auc"

XGB_TREE_METHOD = "hist"

XGB_DEVICE = "cuda"

XGB_RANDOM_STATE = RANDOM_STATE
# ==============================================================================
# TASKS
# ==============================================================================

TASK_BINARY = "binary"

TASK_MULTICLASS8 = "multiclass8"

TASK_MULTICLASS34 = "multiclass34"

TASKS = (
    TASK_BINARY,
    TASK_MULTICLASS8,
    TASK_MULTICLASS34,
)

# ==============================================================================
# TRAIN / TEST
# ==============================================================================

TRAIN_SPLIT = "train"

TEST_SPLIT = "test"

# ==============================================================================
# GPU CONFIGURATION
# ==============================================================================

USE_GPU = True

# XGBoost
XGB_DEVICE = "cuda"

# LightGBM
LGBM_DEVICE = "gpu"

# ==============================================================================
# FILE NAMES
# ==============================================================================

DATASET_FILE = "dataset.parquet"

SCALER_FILE = "scaler.joblib"

SELECTED_FEATURES_FILE = "selected_features.json"

FEATURE_GAIN_FILE = "feature_gain.csv"

LABEL_MAP_FILE = "label_map.json"

# ==============================================================================
# SYSTEM INFORMATION
# ==============================================================================

SYSTEM = platform.system()

IS_WINDOWS = SYSTEM == "Windows"

IS_LINUX = SYSTEM == "Linux"

IS_MAC = SYSTEM == "Darwin"