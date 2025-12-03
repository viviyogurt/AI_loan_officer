"""
Configuration file for Corporate Loan Default Rate Prediction project

Contains all file paths, hyperparameters, and project settings.
"""

import os
from pathlib import Path

# Base directory for the project
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Data directory
DATA_DIR = BASE_DIR / 'data' / 'AI_training_firm_sample'

# File paths
FIRM_INFO_PATH = DATA_DIR / 'firm_info_sample.csv'
DEPOSIT_PATH = DATA_DIR / 'deposit_sample.csv'
CONT_FIRM_PATH = DATA_DIR / 'cont_firm_sample.csv'
BALSHEET_PATH = DATA_DIR / 'balsheet_sample.csv'
PROFIT_PATH = DATA_DIR / 'profit_sample.csv'
CASHFLOW_PATH = DATA_DIR / 'cashflow_sample.csv'

# Output directories
OUTPUT_DIR = BASE_DIR / 'output'
FEATURES_DIR = OUTPUT_DIR / 'features'
MODELS_DIR = OUTPUT_DIR / 'models'
REPORTS_DIR = OUTPUT_DIR / 'reports'

# Create output directories if they don't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Encoding for Chinese characters
DATA_ENCODING = 'utf-8'

# Default definition parameters
DEFAULT_THRESHOLD_DAYS = 90  # Days past due to consider as default
DEFAULT_REPAYMENT_THRESHOLD = 0.95  # If repaid < 95% of loan amount, consider default

# Feature engineering parameters
FEATURE_WINDOW_YEARS = 2  # Use financial data from 2 years before loan
OUTCOME_WINDOW_YEARS = 2  # Track default within 2 years after loan

# Feature selection parameters
MAX_FEATURES = 50  # Maximum number of features to select
VIF_THRESHOLD = 10  # Variance Inflation Factor threshold
IV_THRESHOLD = 0.02  # Information Value minimum threshold

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Class imbalance handling
USE_SMOTE = False  # Set to True to use SMOTE oversampling
CLASS_WEIGHT = 'balanced'  # Options: 'balanced', None, or dict

# Model hyperparameters
LIGHTGBM_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.05,
    'max_depth': 6,
    'num_leaves': 31,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'class_weight': CLASS_WEIGHT,
    'random_state': RANDOM_STATE,
    'verbose': -1
}

XGBOOST_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.05,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': RANDOM_STATE,
    'eval_metric': 'auc',
    'use_label_encoder': False
}

CATBOOST_PARAMS = {
    'iterations': 500,
    'learning_rate': 0.05,
    'depth': 6,
    'auto_class_weights': 'Balanced',
    'random_state': RANDOM_STATE,
    'verbose': False
}

