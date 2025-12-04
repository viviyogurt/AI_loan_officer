"""
Debug script to check for extreme values and infinite values in merged data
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
print("CHECKING FOR EXTREME VALUES AND INFINITE VALUES")
print("=" * 80)

# Load and merge data
data_dict = load_data()
features_df = construct_all_features(data_dict)
target_df = construct_target_variable(data_dict['cont_firm'])
X, y = merge_features_with_target(features_df, target_df, data_dict)

print(f"\nMerged X shape: {X.shape}")

# Check for infinite values
print("\n[1] Checking for infinite values...")
numeric_cols = X.select_dtypes(include=[np.number]).columns
inf_features = []
for col in numeric_cols:
    inf_count = np.isinf(X[col]).sum()
    if inf_count > 0:
        inf_features.append(col)
        print(f"  {col}: {inf_count} infinite values ({inf_count/len(X):.1%})")

# Check for extreme values
print("\n[2] Checking for extreme values (abs > 1e10)...")
extreme_features = []
for col in numeric_cols:
    extreme_count = (np.abs(X[col]) > 1e10).sum()
    if extreme_count > 0:
        extreme_features.append(col)
        max_val = X[col].abs().max()
        print(f"  {col}: {extreme_count} extreme values, max abs={max_val:.2e}")

# Check variance
print("\n[3] Checking variance (features with variance > 1e10)...")
high_var_features = []
for col in numeric_cols:
    var_val = X[col].var()
    if pd.notna(var_val) and var_val > 1e10:
        high_var_features.append(col)
        print(f"  {col}: variance={var_val:.2e}")

# Check specific problematic features
print("\n[4] Detailed check of problematic features:")
problem_features = ['roa', 'roe', 'equity_multiplier', 'interest_coverage', 
                   'operating_margin', 'net_margin']
for feat in problem_features:
    if feat in X.columns:
        print(f"\n  {feat}:")
        print(f"    Min: {X[feat].min():.6e}")
        print(f"    Max: {X[feat].max():.6e}")
        print(f"    Mean: {X[feat].mean():.6e}")
        print(f"    Std: {X[feat].std():.6e}")
        print(f"    Variance: {X[feat].var():.6e}")
        print(f"    Infinite: {np.isinf(X[feat]).sum()}")
        print(f"    NaN: {X[feat].isnull().sum()}")
        print(f"    Percentiles: 1%={X[feat].quantile(0.01):.6e}, 99%={X[feat].quantile(0.99):.6e}")

# Check what happens when we try to use these in regression
print("\n[5] Testing regression with cleaned data...")
from sklearn.preprocessing import RobustScaler

# Clean data: remove infinite, handle extreme values
X_clean = X[numeric_cols].copy()
X_clean = X_clean.replace([np.inf, -np.inf], np.nan)

# Fill NaN with median
for col in X_clean.columns:
    X_clean[col] = X_clean[col].fillna(X_clean[col].median())

# Cap extreme values at 99th percentile
for col in X_clean.columns:
    q99 = X_clean[col].quantile(0.99)
    q01 = X_clean[col].quantile(0.01)
    X_clean[col] = X_clean[col].clip(lower=q01, upper=q99)

print(f"  Cleaned X shape: {X_clean.shape}")
print(f"  Features with infinite after cleaning: {np.isinf(X_clean).sum().sum()}")
print(f"  Features with NaN after cleaning: {X_clean.isnull().sum().sum()}")

# Check variance after cleaning
print("\n[6] Variance after cleaning:")
for feat in problem_features[:3]:
    if feat in X_clean.columns:
        print(f"  {feat}: variance={X_clean[feat].var():.6e} (was {X[feat].var():.6e})")

print("\n" + "=" * 80)
print("DEBUG COMPLETE")
print("=" * 80)

