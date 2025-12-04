"""
Detailed analysis of why features have zero coefficients in regression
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

print("=" * 80)
print("DETAILED ANALYSIS: WHY FEATURES HAVE ZERO COEFFICIENTS")
print("=" * 80)

# Load and prepare data
print("\n[1] Loading and preparing data...")
data_dict = load_data()
target_df = construct_target_variable(data_dict['cont_firm'])
features_df = construct_all_features(data_dict)
X, y = merge_features_with_target(features_df, target_df, data_dict)

preprocessor = DataPreprocessor()
X_preprocessed, y_preprocessed = preprocessor.preprocess(X, y)

print(f"\nDataset: {X_preprocessed.shape[0]} samples, {X_preprocessed.shape[1]} features")
print(f"Default rate: {y_preprocessed.mean():.2%}")

# Focus on problematic features from the log
problem_features = [
    'loan_amount_to_ta_winsorized', 'loan_amount_winsorized', 'loan_term_days_winsorized',
    'asset_turnover_winsorized', 'ar_turnover_winsorized', 'inventory_turnover_winsorized',
    'cash_ratio_winsorized', 'wc_to_ta_winsorized', 'cash_to_ta_winsorized',
    'item33_yoy_change_winsorized', 'item33_yoy_diff_winsorized',
    'item57_yoy_change_winsorized', 'item57_yoy_diff_winsorized',
    'item59_yoy_change_winsorized', 'item59_yoy_diff_winsorized',
    'item1_yoy_change_winsorized', 'item1_yoy_diff_winsorized',
    'item34_yoy_change_winsorized', 'item34_yoy_diff_winsorized',
    'item3_yoy_change_winsorized', 'item3_yoy_diff_winsorized',
    'item22_yoy_change_winsorized', 'item22_yoy_diff_winsorized',
    'net_income_change_index_winsorized', 'sales_profit_margin_change_winsorized',
]

print("\n" + "=" * 80)
print("ANALYZING WHY FEATURES ARE DROPPED FROM REGRESSION")
print("=" * 80)

# Get numeric features only
X_numeric = X_preprocessed.select_dtypes(include=[np.number]).copy()

# Check which features would be removed before regression
print("\n[Step 1] Checking features that would be removed BEFORE regression:")
print("-" * 80)

removed_before_regression = []
for col in problem_features:
    if col in X_numeric.columns:
        col_data = X_numeric[col]
        
        # Check conditions that would cause removal
        var_val = col_data.var()
        n_unique = col_data.nunique()
        n_non_null = col_data.notna().sum()
        zero_count = (col_data == 0).sum()
        zero_pct = zero_count / len(col_data) if len(col_data) > 0 else 0
        
        issues = []
        
        # Check variance threshold (from feature_selection.py line 553)
        if pd.isna(var_val) or var_val <= 1e-10:
            issues.append(f"Zero/very low variance (var={var_val:.2e})")
        
        # Check unique values
        if n_unique <= 1:
            issues.append(f"Only {n_unique} unique value(s)")
        
        # Check if mostly zeros
        if zero_pct > 0.5:
            issues.append(f"Too many zeros ({zero_pct:.1%})")
        
        # Check if mostly NaN (should have been removed in preprocessing)
        if n_non_null / len(col_data) < 0.5:
            issues.append(f"Too many NaN ({1 - n_non_null/len(col_data):.1%})")
        
        if issues:
            removed_before_regression.append((col, issues))
            print(f"\n{col}:")
            print(f"  Variance: {var_val:.6e}, Unique: {n_unique}, Non-null: {n_non_null}/{len(col_data)}")
            print(f"  Zero count: {zero_count} ({zero_pct:.1%})")
            print(f"  Issues: {', '.join(issues)}")
        else:
            print(f"\n{col}: PASSES pre-regression checks")
            print(f"  Variance: {var_val:.6e}, Unique: {n_unique}, Zero pct: {zero_pct:.1%}")

# Now check what happens during regression
print("\n" + "=" * 80)
print("[Step 2] Testing regression with problematic features")
print("=" * 80)

if STATSMODELS_AVAILABLE:
    # Prepare data like in statistical_regression_selection
    X_test = X_numeric.copy()
    
    # Clean data (same as in feature_selection.py)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN with median
    for col in X_test.columns:
        if X_test[col].isnull().any():
            median_val = X_test[col].median()
            if pd.notna(median_val):
                X_test[col] = X_test[col].fillna(median_val)
            else:
                X_test[col] = X_test[col].fillna(0)
    
    # Remove zero variance features
    valid_features = []
    for col in X_test.columns:
        var_val = X_test[col].var()
        n_unique = X_test[col].nunique()
        if pd.notna(var_val) and var_val > 1e-10 and n_unique > 1:
            valid_features.append(col)
    
    X_test = X_test[valid_features]
    print(f"\nAfter cleaning: {len(valid_features)} valid features")
    
    # Test regression with a subset of problematic features
    test_features = [f for f in problem_features if f in X_test.columns][:10]
    
    if len(test_features) > 0:
        print(f"\nTesting regression with {len(test_features)} features...")
        X_test_subset = X_test[test_features].copy()
        
        # Check for perfect collinearity
        print("\nChecking for perfect collinearity:")
        corr_matrix = X_test_subset.corr().abs()
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.99:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
        
        if high_corr_pairs:
            print(f"  Found {len(high_corr_pairs)} pairs with correlation > 0.99:")
            for feat1, feat2, corr_val in high_corr_pairs[:5]:
                print(f"    {feat1} <-> {feat2}: {corr_val:.4f}")
        else:
            print("  No perfect collinearity detected")
        
        # Try running regression
        try:
            X_test_const = sm.add_constant(X_test_subset, has_constant='add')
            logit_model = Logit(y_preprocessed, X_test_const)
            logit_result = logit_model.fit(disp=0, method='bfgs', maxiter=200)
            
            summary_table = logit_result.summary2().tables[1]
            
            print(f"\nRegression converged. Features in results:")
            for feat in test_features:
                if feat in summary_table.index:
                    row = summary_table.loc[feat]
                    coef = row['Coef.']
                    z_stat = row['z'] if 'z' in row.index else row.get('t', np.nan)
                    print(f"  {feat}: coef={coef:.6f}, z={z_stat:.2f}")
                else:
                    print(f"  {feat}: DROPPED from regression (likely perfect collinearity)")
                    # Check why
                    feat_data = X_test_subset[feat]
                    print(f"    Variance: {feat_data.var():.6e}, Unique: {feat_data.nunique()}")
                    
        except Exception as e:
            print(f"\nRegression failed: {e}")
            print("This might indicate numerical instability or perfect separation")

# Summary
print("\n" + "=" * 80)
print("SUMMARY OF FINDINGS")
print("=" * 80)

print("\n1. Features removed BEFORE regression (zero variance/constant):")
if removed_before_regression:
    for feat, issues in removed_before_regression:
        print(f"   - {feat}: {', '.join(issues)}")
else:
    print("   None found")

print("\n2. Potential reasons for zero coefficients:")
print("   a) Perfect collinearity: Feature is linear combination of other features")
print("   b) Numerical instability: Extreme variance or scale differences")
print("   c) Low correlation with target: Feature has no predictive power")
print("   d) Too many zeros: Feature is mostly zero, reducing information content")
print("   e) Convergence issues: Logit model cannot converge with this feature")

print("\n3. Recommendations:")
print("   - Check for perfect collinearity between features")
print("   - Standardize features before regression")
print("   - Remove features with >50% zeros")
print("   - Check if features need different transformations")

