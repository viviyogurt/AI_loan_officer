"""Quick check of preprocessing results"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data
from src.raw_data_preprocessing import preprocess_raw_data

print("=" * 80)
print("CHECKING RAW DATA PREPROCESSING")
print("=" * 80)

# Load and preprocess
data = load_data()
data_prep, preprocessor = preprocess_raw_data(data)

print("\n[1] Checking log transformations:")
for source in ['balsheet', 'profit', 'cont_firm', 'deposit']:
    if source in data_prep:
        log_cols = [c for c in data_prep[source].columns if c.startswith('log_')]
        print(f"  {source}: {len(log_cols)} log columns")
        if log_cols:
            print(f"    Examples: {log_cols[:5]}")

print("\n[2] Checking date standardization:")
for source in ['balsheet', 'profit', 'cont_firm', 'deposit']:
    if source in data_prep:
        date_cols = {
            'balsheet': 'repdate',
            'profit': 'repdate',
            'cont_firm': 'begindate',
            'deposit': 'date'
        }
        date_col = date_cols.get(source)
        if date_col and date_col in data_prep[source].columns:
            dtype = data_prep[source][date_col].dtype
            print(f"  {source}.{date_col}: {dtype}")

print("\n[3] Preprocessing statistics:")
stats = preprocessor.get_preprocessing_report()
for source, source_stats in stats.items():
    print(f"\n  {source}:")
    if 'log_transformation' in source_stats:
        log_stats = source_stats['log_transformation']
        print(f"    Log transformed: {len(log_stats.get('columns_transformed', []))} columns")
    if 'winsorization' in source_stats:
        win_stats = source_stats['winsorization']
        print(f"    Winsorized: {len(win_stats.get('columns_winsorized', []))} columns")
    if 'sanity_checks' in source_stats:
        sanity_stats = source_stats['sanity_checks']
        violations = sanity_stats.get('violations', {})
        if violations:
            print(f"    Sanity violations: {sum(v.get('count', 0) for v in violations.values())} values marked as NaN")

print("\n" + "=" * 80)
print("PREPROCESSING CHECK COMPLETED")
print("=" * 80)

