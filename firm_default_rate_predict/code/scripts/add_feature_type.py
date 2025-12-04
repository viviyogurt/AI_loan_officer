"""
Script to add feature_type column to features_metadata.csv

Feature types:
- N: Numerical (continuous values, ratios, amounts) - should be winsorized
- C: Categorical (codes, levels, indicators) - should NOT be winsorized
- O: Other (dates, IDs, etc.) - should NOT be winsorized
"""

import pandas as pd
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import src.config as config

# Load metadata
metadata_path = config.BASE_DIR / 'transferrable_data' / 'features_metadata.csv'
df = pd.read_csv(metadata_path, encoding='utf-8')

# Define feature types based on analysis
feature_types = {
    # Liquidity Ratios - all numerical
    'LR_01': 'N', 'LR_02': 'N', 'LR_03': 'N', 'LR_04': 'N', 'LR_05': 'N',
    'LR_06': 'N', 'LR_07': 'N', 'LR_09': 'N',
    
    # Leverage/Solvency Ratios - mostly numerical, but LS_08 is indicator
    'LS_01': 'N', 'LS_02': 'N', 'LS_03': 'N', 'LS_04': 'N', 'LS_05': 'N',
    'LS_06': 'N', 'LS_07': 'N', 'LS_08': 'C',  # Negative Equity Indicator (0/1)
    'LS_09': 'N', 'LS_10': 'N', 'LS_12': 'N', 'LS_13': 'N', 'LS_14': 'N',
    'LS_15': 'N', 'LS_16': 'N', 'LS_17': 'N',
    
    # Profitability Ratios - all numerical
    'PR_01': 'N', 'PR_02': 'N', 'PR_03': 'N', 'PR_04': 'N', 'PR_05': 'N',
    'PR_06': 'N', 'PR_07': 'N', 'PR_09': 'N',
    
    # Cash Flow Ratios - all numerical
    'CF_01': 'N', 'CF_02': 'N', 'CF_03': 'N', 'CF_04': 'N', 'CF_05': 'N', 'CF_06': 'N',
    
    # Operating Efficiency Ratios - all numerical
    'OE_01': 'N', 'OE_02': 'N', 'OE_03': 'N', 'OE_04': 'N', 'OE_05': 'N',
    'OE_06': 'N', 'OE_07': 'N', 'OE_08': 'N', 'OE_09': 'N', 'OE_10': 'N',
    
    # Classic Credit Scoring Models - numerical scores
    'CS_01': 'N', 'CS_02': 'N',
    
    # Firm-specific Features
    'FS_01': 'N',  # Firm Age - numerical
    'FS_02': 'C',  # Enterprise Level - categorical code
    'FS_03': 'C',  # Technology Level - categorical code
    'FS_04': 'C',  # Management Level - categorical code
    'FS_05': 'C',  # Market Orientation - categorical code
    'FS_06': 'C',  # Industry Classification - categorical code
    'FS_07': 'N',  # CEO Age - numerical
    'FS_08': 'C',  # CEO Education Level - categorical code
    'FS_09': 'N',  # CFO Age - numerical
    'FS_10': 'C',  # CFO Education Level - categorical code
    'FS_11': 'C',  # Business Scale - categorical code
    'FS_12': 'C',  # Economy Type - categorical code
    
    # Loan Contract Features
    'LC_01': 'N',  # Loan Amount - numerical
    'LC_02': 'N',  # Loan Term (Days) - numerical
    'LC_03': 'C',  # Repayment Method - categorical code
    'LC_04': 'C',  # Guarantee Form - categorical code
    'LC_05': 'C',  # Guarantee Method - categorical code
    'LC_06': 'C',  # Loan Type 1 - categorical code
    'LC_07': 'C',  # Loan Type 2 - categorical code
    'LC_08': 'N',  # Loan Interest Rate - numerical
    'LC_09': 'N',  # Annual Interest Expense - numerical
    
    # Bank Relationship Features - all numerical (aggregates)
    'BR_01': 'N', 'BR_02': 'N', 'BR_03': 'N', 'BR_04': 'N', 'BR_05': 'N',
    'BR_06': 'N', 'BR_07': 'N', 'BR_08': 'N',
    
    # Time-Series/Change Features
    'TS_01': 'N',  # Change Rate - numerical
    'TS_02': 'N',  # Change Amount - numerical
    'TS_03': 'N', 'TS_04': 'N', 'TS_05': 'N', 'TS_06': 'N',
    'TS_07': 'N', 'TS_08': 'N', 'TS_09': 'N', 'TS_10': 'N',
    'TS_11': 'N', 'TS_12': 'N', 'TS_13': 'N', 'TS_14': 'N',
    'TS_15': 'N',  # Rolling Mean - numerical
    'TS_16': 'N',  # Rolling Std - numerical
    'TS_17': 'C',  # Two-Year Negative Income Indicator (0/1) - categorical
    'TS_18': 'N',  # Change Index - numerical
    'TS_19': 'N',  # Change Rate - numerical
    'TS_20': 'N',  # Change Rate - numerical
}

# Add feature_type column
df['feature_type'] = df['feature_id'].map(feature_types)

# Check for missing mappings
missing = df[df['feature_type'].isna()]
if len(missing) > 0:
    print(f"Warning: {len(missing)} features without type mapping:")
    print(missing[['feature_id', 'feature_name_en']])
    # Fill with 'O' for others
    df['feature_type'] = df['feature_type'].fillna('O')

# Save updated metadata
df.to_csv(metadata_path, index=False, encoding='utf-8')
print(f"\nUpdated {metadata_path}")
print(f"Total features: {len(df)}")
print(f"  Numerical (N): {len(df[df['feature_type'] == 'N'])}")
print(f"  Categorical (C): {len(df[df['feature_type'] == 'C'])}")
print(f"  Other (O): {len(df[df['feature_type'] == 'O'])}")

