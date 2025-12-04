"""
Test regression with detailed diagnostics to understand zero coefficients
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import src.config as config
from src.data_loader import load_data
from src.target_construction import construct_target_variable
from src.feature_engineering import construct_all_features
from src.data_preprocessing import DataPreprocessor
from scripts.run_feature_selection import merge_features_with_target

try:
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import Logit
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("statsmodels not available")

# Load and prepare data
print("Loading data...")
data_dict = load_data()
target_df = construct_target_variable(data_dict['cont_firm'])
features_df = construct_all_features(data_dict)
X, y = merge_features_with_target(features_df, target_df, data_dict)

preprocessor = DataPreprocessor()
X_preprocessed, y_preprocessed = preprocessor.preprocess(X, y)

# Get numeric features
X_numeric = X_preprocessed.select_dtypes(include=[np.number]).copy()

# Clean data
X_numeric = X_numeric.replace([np.inf, -np.inf], np.nan)
for col in X_numeric.columns:
    if X_numeric[col].isnull().any():
        median_val = X_numeric[col].median()
        if pd.notna(median_val):
            X_numeric[col] = X_numeric[col].fillna(median_val)
        else:
            X_numeric[col] = X_numeric[col].fillna(0)

# Remove zero variance
valid_features = []
for col in X_numeric.columns:
    var_val = X_numeric[col].var()
    n_unique = X_numeric[col].nunique()
    if pd.notna(var_val) and var_val > 1e-10 and n_unique > 1:
        valid_features.append(col)

X_numeric = X_numeric[valid_features]

# Test with a small group of features
test_features = ['loan_amount_to_ta_winsorized', 'loan_amount_winsorized', 'loan_term_days_winsorized']
test_features = [f for f in test_features if f in X_numeric.columns]

if len(test_features) > 0 and STATSMODELS_AVAILABLE:
    print(f"\nTesting regression with {len(test_features)} features:")
    print(f"Features: {test_features}")
    
    X_test = X_numeric[test_features].copy()
    
    # Check data statistics
    print("\nFeature statistics:")
    for col in test_features:
        print(f"  {col}:")
        print(f"    Mean: {X_test[col].mean():.6e}, Std: {X_test[col].std():.6e}")
        print(f"    Min: {X_test[col].min():.6e}, Max: {X_test[col].max():.6e}")
        print(f"    NaN: {X_test[col].isnull().sum()}, Inf: {np.isinf(X_test[col]).sum()}")
    
    # Standardize features (this might help)
    print("\nStandardizing features...")
    X_test_std = X_test.copy()
    for col in X_test_std.columns:
        mean_val = X_test_std[col].mean()
        std_val = X_test_std[col].std()
        if std_val > 1e-10:
            X_test_std[col] = (X_test_std[col] - mean_val) / std_val
        else:
            print(f"  Warning: {col} has zero std, skipping standardization")
    
    # Try regression without standardization
    print("\n[Test 1] Regression WITHOUT standardization:")
    try:
        X_const = sm.add_constant(X_test, has_constant='add')
        logit_model = Logit(y_preprocessed, X_const)
        logit_result = logit_model.fit(disp=0, method='bfgs', maxiter=200)
        
        summary_table = logit_result.summary2().tables[1]
        print("  Results:")
        for feat in test_features:
            if feat in summary_table.index:
                row = summary_table.loc[feat]
                coef = row['Coef.']
                z_stat = row['z'] if 'z' in row.index else row.get('t', np.nan)
                std_err = row['Std.Err.'] if 'Std.Err.' in row.index else np.nan
                print(f"    {feat}: coef={coef:.6f}, z={z_stat:.2f}, std_err={std_err:.6f}")
            else:
                print(f"    {feat}: DROPPED")
    except Exception as e:
        print(f"  Failed: {e}")
    
    # Try regression WITH standardization
    print("\n[Test 2] Regression WITH standardization:")
    try:
        X_const_std = sm.add_constant(X_test_std, has_constant='add')
        logit_model_std = Logit(y_preprocessed, X_const_std)
        logit_result_std = logit_model_std.fit(disp=0, method='bfgs', maxiter=200)
        
        summary_table_std = logit_result_std.summary2().tables[1]
        print("  Results:")
        for feat in test_features:
            if feat in summary_table_std.index:
                row = summary_table_std.loc[feat]
                coef = row['Coef.']
                z_stat = row['z'] if 'z' in row.index else row.get('t', np.nan)
                std_err = row['Std.Err.'] if 'Std.Err.' in row.index else np.nan
                print(f"    {feat}: coef={coef:.6f}, z={z_stat:.2f}, std_err={std_err:.6f}")
            else:
                print(f"    {feat}: DROPPED")
    except Exception as e:
        print(f"  Failed: {e}")
    
    # Check if there's perfect separation
    print("\n[Test 3] Checking for perfect separation:")
    for feat in test_features:
        # Check if feature perfectly separates default/non-default
        feat_data = X_test[feat]
        default_mask = y_preprocessed == 1
        non_default_mask = y_preprocessed == 0
        
        if default_mask.sum() > 0 and non_default_mask.sum() > 0:
            default_vals = feat_data[default_mask]
            non_default_vals = feat_data[non_default_mask]
            
            if len(default_vals) > 0 and len(non_default_vals) > 0:
                default_min = default_vals.min()
                default_max = default_vals.max()
                non_default_min = non_default_vals.min()
                non_default_max = non_default_vals.max()
                
                # Check for separation
                if default_max < non_default_min or default_min > non_default_max:
                    print(f"  {feat}: PERFECT SEPARATION detected!")
                    print(f"    Default range: [{default_min:.6f}, {default_max:.6f}]")
                    print(f"    Non-default range: [{non_default_min:.6f}, {non_default_max:.6f}]")
                else:
                    print(f"  {feat}: No perfect separation")
                    print(f"    Default range: [{default_min:.6f}, {default_max:.6f}]")
                    print(f"    Non-default range: [{non_default_min:.6f}, {non_default_max:.6f}]")
                    print(f"    Overlap: Yes")

