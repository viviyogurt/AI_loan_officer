"""Check feature names after revision"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data
from src.feature_engineering import construct_trend_features
from src.raw_data_preprocessing import preprocess_raw_data

print("=" * 80)
print("CHECKING FEATURE NAMES")
print("=" * 80)

# Load data
data = load_data()

# Preprocess raw data (needed for clean feature construction)
data_prep, _ = preprocess_raw_data(data)

# Construct trend features
print("\nConstructing trend features...")
trend_features = construct_trend_features(data_prep['balsheet'], data_prep['profit'])

print("\nGenerated Trend Feature Names:")
trend_cols = [c for c in trend_features.columns if c not in ['clicode', 'repdate']]
for col in sorted(trend_cols):
    print(f"  - {col}")

# Verify specific renaming
expected_renames = [
    'net_profit_item22_yoy_change',
    'total_assets_item33_yoy_change',
    'revenue_item3_yoy_change'
]

print("\nVerifying specific renames:")
for expected in expected_renames:
    if expected in trend_cols:
        print(f"  [OK] Found {expected}")
    else:
        print(f"  [MISSING] {expected} not found")

print("\n" + "=" * 80)

