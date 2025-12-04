"""
Debug script to analyze why some features have zero coefficients in regression
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import src.config as config
from src.data_loader import load_data
from src.target_construction import construct_target_variable
from src.feature_engineering import construct_all_features
from src.data_preprocessing import DataPreprocessor
import sys
import os
# Fix import path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from scripts.run_feature_selection import merge_features_with_target

print("=" * 80)
print("DEBUGGING ZERO COEFFICIENTS IN REGRESSION")
print("=" * 80)

# Load data
print("\n[1] Loading data...")
data_dict = load_data()

# Construct target
print("\n[2] Constructing target...")
target_df = construct_target_variable(data_dict['cont_firm'])

# Construct features
print("\n[3] Constructing features...")
features_df = construct_all_features(data_dict)

# Merge features with target
print("\n[4] Merging features with target...")
X, y = merge_features_with_target(features_df, target_df, data_dict)

print(f"\nMerged dataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Default rate: {y.mean():.2%}")

# Preprocess data
print("\n[5] Preprocessing data...")
preprocessor = DataPreprocessor()
X_preprocessed, y_preprocessed = preprocessor.preprocess(X, y)

print(f"\nAfter preprocessing: {X_preprocessed.shape[1]} features")

# Check specific features mentioned in the issue
problem_features = [
    'loan_amount_to_ta_winsorized', 'loan_amount_winsorized', 'loan_term_days_winsorized',
    'asset_turnover_winsorized', 'ar_turnover_winsorized', 'inventory_turnover_winsorized',
    'cash_ratio_winsorized', 'wc_to_ta_winsorized', 'cash_to_ta_winsorized',
    'item33_yoy_change_winsorized', 'item33_yoy_diff_winsorized',
    'item57_yoy_change_winsorized', 'item57_yoy_diff_winsorized',
    'ceo_age', 'cfo_age', 'firm_age'
]

print("\n" + "=" * 80)
print("ANALYZING PROBLEM FEATURES")
print("=" * 80)

for feat in problem_features:
    if feat in X_preprocessed.columns:
        col_data = X_preprocessed[feat]
        print(f"\n{feat}:")
        print(f"  Data type: {col_data.dtype}")
        print(f"  Non-null count: {col_data.notna().sum()} / {len(col_data)}")
        print(f"  Null count: {col_data.isnull().sum()}")
        print(f"  Unique values: {col_data.nunique()}")
        print(f"  Variance: {col_data.var():.6f}")
        print(f"  Mean: {col_data.mean():.6f}")
        print(f"  Std: {col_data.std():.6f}")
        print(f"  Min: {col_data.min():.6f}")
        print(f"  Max: {col_data.max():.6f}")
        print(f"  Zero count: {(col_data == 0).sum()}")
        print(f"  Infinite count: {np.isinf(col_data).sum()}")
        
        # Check correlation with target
        if col_data.notna().sum() > 0:
            valid_idx = col_data.notna()
            if valid_idx.sum() > 10:  # Need at least 10 valid values
                corr = col_data[valid_idx].corr(y_preprocessed[valid_idx])
                print(f"  Correlation with target: {corr:.6f}")
    else:
        print(f"\n{feat}: NOT FOUND in preprocessed features")
        # Check if original exists
        orig_feat = feat.replace('_winsorized', '')
        if orig_feat in X_preprocessed.columns:
            print(f"  But original '{orig_feat}' exists")
        elif orig_feat in X.columns:
            print(f"  Original '{orig_feat}' exists in X but not in X_preprocessed")

# Check time-series features specifically
print("\n" + "=" * 80)
print("CHECKING TIME-SERIES FEATURES")
print("=" * 80)

ts_features = [col for col in X_preprocessed.columns if 'yoy' in col or 'rolling' in col or 'change' in col]
print(f"\nFound {len(ts_features)} time-series features")

for feat in ts_features[:10]:  # Check first 10
    col_data = X_preprocessed[feat]
    print(f"\n{feat}:")
    print(f"  Non-null: {col_data.notna().sum()}, Null: {col_data.isnull().sum()}")
    print(f"  Unique: {col_data.nunique()}, Variance: {col_data.var():.6f}")
    if col_data.notna().sum() > 0:
        print(f"  Value range: [{col_data.min():.6f}, {col_data.max():.6f}]")
        print(f"  Zero count: {(col_data == 0).sum()}")

