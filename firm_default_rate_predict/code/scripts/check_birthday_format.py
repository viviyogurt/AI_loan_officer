"""Quick script to check birthday column formats"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import src.config as config

# Check firm_info
print("=" * 80)
print("Checking firm_info.csv")
print("=" * 80)
firm_df = pd.read_csv(config.FIRM_INFO_PATH, encoding='utf-8', nrows=100)
print(f"\nColumns: {firm_df.columns.tolist()}")
print(f"\nbirthday_ceo column exists: {'birthday_ceo' in firm_df.columns}")
print(f"birthday_cfo column exists: {'birthday_cfo' in firm_df.columns}")

if 'birthday_ceo' in firm_df.columns:
    print(f"\nbirthday_ceo dtype: {firm_df['birthday_ceo'].dtype}")
    print(f"birthday_ceo non-null count: {firm_df['birthday_ceo'].notna().sum()}")
    print(f"\nSample birthday_ceo values:")
    print(firm_df['birthday_ceo'].head(20).tolist())
    print(f"\nUnique birthday_ceo formats (first 20 non-null):")
    non_null = firm_df['birthday_ceo'].dropna().head(20)
    for val in non_null:
        print(f"  {val} (type: {type(val).__name__}, len: {len(str(val)) if pd.notna(val) else 'N/A'})")

if 'birthday_cfo' in firm_df.columns:
    print(f"\nbirthday_cfo dtype: {firm_df['birthday_cfo'].dtype}")
    print(f"birthday_cfo non-null count: {firm_df['birthday_cfo'].notna().sum()}")
    print(f"\nSample birthday_cfo values:")
    print(firm_df['birthday_cfo'].head(20).tolist())

# Check cont_firm
print("\n" + "=" * 80)
print("Checking cont_firm.csv")
print("=" * 80)
cont_df = pd.read_csv(config.CONT_FIRM_PATH, encoding='utf-8', nrows=100)
print(f"\nColumns: {cont_df.columns.tolist()}")
print(f"\nbaserate column exists: {'baserate' in cont_df.columns}")
print(f"floatrange column exists: {'floatrange' in cont_df.columns}")
if 'baserate' in cont_df.columns:
    print(f"baserate non-null count: {cont_df['baserate'].notna().sum()}")
    print(f"Sample baserate values: {cont_df['baserate'].head(10).tolist()}")
if 'floatrange' in cont_df.columns:
    print(f"floatrange non-null count: {cont_df['floatrange'].notna().sum()}")
    print(f"Sample floatrange values: {cont_df['floatrange'].head(10).tolist()}")

