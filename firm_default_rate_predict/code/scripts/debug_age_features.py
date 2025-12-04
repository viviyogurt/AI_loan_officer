"""
Debug why age features (ceo_age, cfo_age, firm_age) are empty
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import src.config as config
from src.data_loader import load_data
from src.target_construction import construct_target_variable
from scripts.run_feature_selection import merge_features_with_target
from src.feature_engineering import construct_all_features

print("=" * 80)
print("DEBUGGING AGE FEATURES")
print("=" * 80)

# Load data
print("\n[1] Loading data...")
data_dict = load_data()
target_df = construct_target_variable(data_dict['cont_firm'])

# Check firm_info data
print("\n[2] Checking firm_info data...")
firm_info = data_dict['firm_info']
print(f"Firm info shape: {firm_info.shape}")
print(f"Firm info columns: {firm_info.columns.tolist()}")

# Check birthday columns
if 'birthday_ceo' in firm_info.columns:
    print(f"\nbirthday_ceo:")
    print(f"  Non-null count: {firm_info['birthday_ceo'].notna().sum()} / {len(firm_info)}")
    print(f"  Sample values: {firm_info['birthday_ceo'].head(10).tolist()}")
    print(f"  Data type: {firm_info['birthday_ceo'].dtype}")
    
if 'birthday_cfo' in firm_info.columns:
    print(f"\nbirthday_cfo:")
    print(f"  Non-null count: {firm_info['birthday_cfo'].notna().sum()} / {len(firm_info)}")
    print(f"  Sample values: {firm_info['birthday_cfo'].head(10).tolist()}")
    print(f"  Data type: {firm_info['birthday_cfo'].dtype}")

if 'founddate' in firm_info.columns:
    print(f"\nfounddate:")
    print(f"  Non-null count: {firm_info['founddate'].notna().sum()} / {len(firm_info)}")
    print(f"  Sample values: {firm_info['founddate'].head(10).tolist()}")
    print(f"  Data type: {firm_info['founddate'].dtype}")

# Check target_df
print("\n[3] Checking target_df (loan contracts)...")
print(f"Target shape: {target_df.shape}")
print(f"Sample begindate values: {target_df['begindate'].head(5).tolist()}")
print(f"begindate type: {target_df['begindate'].dtype}")

# Check if clicode matches
print("\n[4] Checking clicode matching...")
target_clicodes = set(target_df['clicode'].astype(str).unique())
firm_clicodes = set(firm_info['clicode'].astype(str).unique())
print(f"Unique clicodes in target: {len(target_clicodes)}")
print(f"Unique clicodes in firm_info: {len(firm_clicodes)}")
print(f"Overlap: {len(target_clicodes & firm_clicodes)}")
print(f"Target-only: {len(target_clicodes - firm_clicodes)}")
print(f"Firm-only: {len(firm_clicodes - target_clicodes)}")

# Test age calculation for a few loans
print("\n[5] Testing age calculation for sample loans...")
features_df = construct_all_features(data_dict)
X, y = merge_features_with_target(features_df, target_df, data_dict)

print(f"\nMerged dataset shape: {X.shape}")
print(f"Age features in merged dataset:")
for age_col in ['ceo_age', 'cfo_age', 'firm_age']:
    if age_col in X.columns:
        col_data = X[age_col]
        print(f"\n{age_col}:")
        print(f"  Non-null: {col_data.notna().sum()} / {len(col_data)}")
        print(f"  Null: {col_data.isnull().sum()}")
        if col_data.notna().sum() > 0:
            print(f"  Sample values: {col_data[col_data.notna()].head(10).tolist()}")
            print(f"  Mean: {col_data.mean():.2f}, Std: {col_data.std():.2f}")
    else:
        print(f"\n{age_col}: NOT FOUND in merged dataset")

# Check a specific loan
print("\n[6] Checking a specific loan...")
sample_loan = target_df.iloc[0]
sample_clicode = str(sample_loan['clicode'])
sample_loan_date = sample_loan['begindate']

print(f"Sample loan:")
print(f"  clicode: {sample_clicode}")
print(f"  loan_date: {sample_loan_date}")
print(f"  loan_year: {pd.to_datetime(sample_loan_date).year if pd.notna(sample_loan_date) else 'N/A'}")

# Check firm_info for this client
client_firm_info = firm_info[firm_info['clicode'].astype(str) == sample_clicode]
print(f"\nFirm info for this client:")
print(f"  Records found: {len(client_firm_info)}")
if len(client_firm_info) > 0:
    firm_row = client_firm_info.iloc[0]
    print(f"  founddate: {firm_row.get('founddate', 'N/A')}")
    print(f"  birthday_ceo: {firm_row.get('birthday_ceo', 'N/A')}")
    print(f"  birthday_cfo: {firm_row.get('birthday_cfo', 'N/A')}")
    
    # Test age calculation
    if pd.notna(sample_loan_date):
        loan_year = pd.to_datetime(sample_loan_date).year
        
        # Test firm_age
        if 'founddate' in firm_row.index and pd.notna(firm_row['founddate']):
            founddate_val = firm_row['founddate']
            founddate_str = str(int(founddate_val)) if pd.api.types.is_integer_dtype(type(founddate_val)) else str(founddate_val).strip()
            if len(founddate_str) >= 4 and founddate_str[:4].isdigit():
                found_year = int(founddate_str[:4])
                firm_age = loan_year - found_year
                print(f"\n  Calculated firm_age: {firm_age} (loan_year={loan_year} - found_year={found_year})")
        
        # Test ceo_age
        if 'birthday_ceo' in firm_row.index and pd.notna(firm_row['birthday_ceo']):
            birthday_val = firm_row['birthday_ceo']
            birthday_str = str(birthday_val).strip()
            if birthday_str.isdigit() and len(birthday_str) == 4:
                birthday_year = int(birthday_str)
                ceo_age = loan_year - birthday_year
                print(f"  Calculated ceo_age: {ceo_age} (loan_year={loan_year} - birthday_year={birthday_year})")
        
        # Test cfo_age
        if 'birthday_cfo' in firm_row.index and pd.notna(firm_row['birthday_cfo']):
            birthday_val = firm_row['birthday_cfo']
            birthday_str = str(birthday_val).strip()
            if birthday_str.isdigit() and len(birthday_str) == 4:
                birthday_year = int(birthday_str)
                cfo_age = loan_year - birthday_year
                print(f"  Calculated cfo_age: {cfo_age} (loan_year={loan_year} - birthday_year={birthday_year})")

