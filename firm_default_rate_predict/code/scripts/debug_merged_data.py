"""
Debug script to check merged data after merge_features_with_target
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data
from src.target_construction import construct_target_variable
from src.feature_engineering import construct_all_features
import pandas as pd
import numpy as np

# Import the merge function
import importlib.util
spec = importlib.util.spec_from_file_location("run_feature_selection", 
    os.path.join(os.path.dirname(__file__), "run_feature_selection.py"))
run_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_module)
merge_features_with_target = run_module.merge_features_with_target

print("=" * 80)
print("DEBUGGING MERGED DATA AFTER merge_features_with_target")
print("=" * 80)

# Load data
print("\n[1] Loading and preparing data...")
data_dict = load_data()
features_df = construct_all_features(data_dict)
target_df = construct_target_variable(data_dict['cont_firm'])

print(f"  Features shape: {features_df.shape}")
print(f"  Target shape: {target_df.shape}")

# Merge
print("\n[2] Merging features with target...")
X, y = merge_features_with_target(features_df, target_df, data_dict)

print(f"  Merged X shape: {X.shape}")
print(f"  Merged y shape: {y.shape}")

# Check for NaN values
print("\n[3] Checking for NaN values in merged data...")
print(f"  Features with all NaN: {X.isnull().all().sum()}")
print(f"  Features with any NaN: {X.isnull().any().sum()}")
print(f"  Features with >50% NaN:")
for col in X.columns:
    nan_pct = X[col].isnull().sum() / len(X)
    if nan_pct > 0.5:
        print(f"    - {col}: {nan_pct:.1%} NaN")

# Check for zero variance
print("\n[4] Checking for zero variance features...")
numeric_cols = X.select_dtypes(include=[np.number]).columns
zero_var_features = []
for col in numeric_cols:
    var_val = X[col].var()
    if pd.isna(var_val) or var_val == 0:
        zero_var_features.append(col)
        print(f"    - {col}: var={var_val}, unique={X[col].nunique()}")

# Check sample values
print("\n[5] Sample merged data (first 5 rows, first 10 columns):")
sample_cols = list(X.columns)[:10]
print(X[sample_cols].head(5))

# Check specific features that showed NaN in regression
print("\n[6] Checking specific features that showed NaN in regression:")
problem_features = ['roa', 'roe', 'cash_ratio', 'wc_to_ta', 'equity_multiplier', 
                   'interest_coverage', 'operating_margin', 'net_margin']
for feat in problem_features:
    if feat in X.columns:
        print(f"  {feat}:")
        print(f"    NaN count: {X[feat].isnull().sum()} / {len(X)} ({X[feat].isnull().sum()/len(X):.1%})")
        print(f"    Non-null values: {X[feat].notna().sum()}")
        if X[feat].notna().sum() > 0:
            print(f"    Sample non-null values: {X[feat].dropna().head(3).tolist()}")
            print(f"    Variance: {X[feat].var()}")
        else:
            print(f"    WARNING: All values are NaN!")

# Check if features exist in original features_df
print("\n[7] Checking if features exist in original features_df:")
for feat in problem_features:
    if feat in features_df.columns:
        print(f"  {feat}: EXISTS in features_df")
        print(f"    NaN count in features_df: {features_df[feat].isnull().sum()} / {len(features_df)}")
        print(f"    Sample values: {features_df[feat].dropna().head(3).tolist()}")
    else:
        print(f"  {feat}: NOT FOUND in features_df")

print("\n" + "=" * 80)
print("DEBUG COMPLETE")
print("=" * 80)

