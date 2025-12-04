"""
Debug script to check data merging and feature values
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data
from src.target_construction import construct_target_variable
from src.feature_engineering import construct_all_features
import pandas as pd
import numpy as np

print("=" * 80)
print("DEBUGGING DATA MERGE AND FEATURE VALUES")
print("=" * 80)

# Load data
print("\n[1] Loading data...")
data_dict = load_data()
print(f"  Loaded {len(data_dict)} data sources")

# Construct features
print("\n[2] Constructing features...")
features_df = construct_all_features(data_dict)
print(f"  Features shape: {features_df.shape}")
print(f"  Features columns (first 20): {list(features_df.columns)[:20]}")

# Check for repdate
if 'repdate' in features_df.columns:
    print(f"  Features with repdate: {features_df['repdate'].notna().sum()} / {len(features_df)}")
    print(f"  Unique repdates: {features_df['repdate'].nunique()}")
else:
    print("  WARNING: No 'repdate' column in features!")

# Check feature values
print("\n[3] Checking feature values...")
print(f"  Features with all NaN: {features_df.isnull().all().sum()}")
print(f"  Features with any NaN: {features_df.isnull().any().sum()}")
print(f"  Features with zero variance:")
numeric_cols = features_df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if col not in ['clicode', 'repdate']:
        if features_df[col].var() == 0 or features_df[col].nunique() <= 1:
            print(f"    - {col}: var={features_df[col].var():.6f}, unique={features_df[col].nunique()}")

# Sample feature values
print("\n[4] Sample feature values (first 5 rows, first 10 numeric columns):")
sample_cols = [c for c in numeric_cols if c not in ['clicode', 'repdate']][:10]
print(features_df[sample_cols].head(5))

# Construct target
print("\n[5] Constructing target...")
target_df = construct_target_variable(data_dict['cont_firm'])
print(f"  Target shape: {target_df.shape}")
print(f"  Default rate: {target_df['default'].mean():.2%}")

# Check merging logic
print("\n[6] Testing merge logic...")
if 'repdate' in features_df.columns:
    features_df['repdate'] = pd.to_datetime(features_df['repdate'], format='%Y%m%d', errors='coerce')
    features_with_date = features_df[features_df['repdate'].notna()].copy()
    print(f"  Features with date: {len(features_with_date)}")
    
    # Check a sample client
    if 'clicode' in features_df.columns:
        sample_clicode = features_df['clicode'].iloc[0]
        client_features = features_with_date[features_with_date['clicode'] == sample_clicode]
        print(f"  Sample client '{sample_clicode}' has {len(client_features)} feature records")
        if len(client_features) > 0:
            print(f"    Date range: {client_features['repdate'].min()} to {client_features['repdate'].max()}")
            print(f"    Sample feature values:")
            for col in sample_cols[:5]:
                if col in client_features.columns:
                    print(f"      {col}: {client_features[col].values[:3]}")

# Check what happens after merge
print("\n[7] Simulating merge for one loan...")
if 'contno' in target_df.columns and 'clicode' in target_df.columns:
    sample_loan = target_df.iloc[0]
    sample_clicode = str(sample_loan['clicode'])
    loan_date = pd.to_datetime(sample_loan.get('begindate', '20000101'), format='%Y%m%d', errors='coerce')
    
    print(f"  Sample loan: clicode={sample_clicode}, date={loan_date}")
    
    if 'repdate' in features_df.columns:
        client_ts_features = features_with_date[
            (features_with_date['clicode'] == sample_clicode) & 
            (features_with_date['repdate'] < loan_date)
        ]
        print(f"  Found {len(client_ts_features)} matching feature records")
        
        if len(client_ts_features) > 0:
            latest = client_ts_features.sort_values('repdate', ascending=False).iloc[0]
            print(f"  Latest record date: {latest['repdate']}")
            print(f"  Latest record feature values (sample):")
            for col in sample_cols[:5]:
                if col in latest.index:
                    val = latest[col]
                    print(f"    {col}: {val} (type: {type(val).__name__}, isnan: {pd.isna(val)})")

print("\n" + "=" * 80)
print("DEBUG COMPLETE")
print("=" * 80)

