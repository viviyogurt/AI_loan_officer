"""
Standalone script to run feature selection and report results

This script:
1. Loads data
2. Constructs features and target
3. Runs multiple feature selection methods
4. Reports selected and rejected features with reasons
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import warnings

# Suppress all warnings
warnings.filterwarnings('ignore')
import warnings as warnings_module
warnings_module.filterwarnings('ignore')

# Suppress specific warnings from statsmodels and pandas
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

# Add code directory to path (go up one level from scripts folder to code, then add code to path)
code_dir = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, code_dir)

import src.config as config
from src.data_loader import load_data
from src.target_construction import construct_target_variable
from src.feature_engineering import construct_all_features
from src.data_preprocessing import preprocess_data
from src.raw_data_preprocessing import preprocess_raw_data
from src.feature_selection import (
    select_features, analyze_missing_values, 
    variance_threshold_selection, vif_selection,
    univariate_selection, iv_selection,
    statistical_regression_selection
)

# Setup Logging - save to logs folder
log_file = config.LOGS_DIR / f"feature_selection_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"Log file: {log_file}")


def _extract_year(value):
    """Safely extract a 4-digit year from mixed data types."""
    if pd.isna(value) or value == '':
        return np.nan
    try:
        value_str = str(int(float(value))).strip()
    except Exception:
        value_str = str(value).strip()
    if len(value_str) >= 4 and value_str[:4].isdigit():
        year = int(value_str[:4])
        if 1800 <= year <= 2100:
            return year
    parsed = pd.to_datetime(value_str, errors='coerce')
    return parsed.year if pd.notna(parsed) else np.nan


def _prepare_firm_lookup(firm_info_df):
    """Create a lookup table with one row per clicode for firm attributes."""
    if firm_info_df is None or firm_info_df.empty:
        return pd.DataFrame(columns=['clicode'])
    
    df = firm_info_df.copy()
    df['clicode'] = df['clicode'].astype(str)
    
    if 'founddate' in df.columns:
        df['founddate'] = pd.to_datetime(df['founddate'], format='%Y%m%d', errors='coerce')
        df['found_year'] = df['founddate'].dt.year
    else:
        df['found_year'] = np.nan
    
    for col in ['birthday_ceo', 'birthday_cfo']:
        if col in df.columns:
            df[f'{col}_year'] = df[col].apply(_extract_year)
        else:
            df[f'{col}_year'] = np.nan
    
    rename_map = {
        'edulevel_ceo': 'ceo_edu',
        'edulevel_cfo': 'cfo_edu',
        'indkind1': 'industry'
    }
    df = df.rename(columns=rename_map)
    
    keep_cols = [
        'clicode', 'found_year', 'birthday_ceo_year', 'birthday_cfo_year',
        'entlevel', 'techlevel', 'manlevel', 'marketort', 'industry',
        'ceo_edu', 'cfo_edu', 'busiscale', 'economytyp'
    ]
    for col in keep_cols:
        if col not in df.columns:
            df[col] = np.nan
    
    df = df.sort_values('founddate', ascending=False if 'founddate' in df.columns else True)
    df = df.drop_duplicates('clicode', keep='first')
    return df[keep_cols]


def _merge_panel_asof(loans_df, panel_df, left_on, right_on):
    """Helper to merge panel data (with repdate) using merge_asof per clicode."""
    if panel_df is None or panel_df.empty:
        return loans_df
    
    panel = panel_df.dropna(subset=[right_on]).copy()
    if panel.empty:
        return loans_df
    
    panel = panel.sort_values(['clicode', right_on])
    merged = loans_df.sort_values(['clicode', left_on]).reset_index(names='_orig_order')
    merged = pd.merge_asof(
        merged,
        panel,
        left_on=left_on,
        right_on=right_on,
        by='clicode',
        direction='backward',
        allow_exact_matches=True
    )
    merged = merged.sort_values('_orig_order').drop(columns=['_orig_order'])
    return merged


def _compute_deposit_features(loans_df, deposit_df, deposit_date_col):
    """Compute deposit aggregates for each loan prior to its begindate."""
    deposit_cols = [
        'deposit_mean', 'deposit_std', 'deposit_max', 'deposit_min',
        'deposit_total', 'draw_total', 'transaction_count',
        'deposit_volatility', 'net_deposit'
    ]
    result = pd.DataFrame(np.nan, index=loans_df.index, columns=deposit_cols)
    
    if deposit_df is None or deposit_df.empty or deposit_date_col is None:
        return result
    
    df = deposit_df.dropna(subset=[deposit_date_col]).copy()
    if df.empty:
        return result
    
    df['clicode'] = df['clicode'].astype(str)
    grouped = df.groupby('clicode')
    
    for loan_idx, loan in loans_df[['clicode', 'begindate']].iterrows():
        client = loan['clicode']
        loan_date = loan['begindate']
        if client not in grouped.groups:
            continue
        client_df = grouped.get_group(client)
        history = client_df[client_df[deposit_date_col] < loan_date]
        if history.empty:
            continue
        result.at[loan_idx, 'deposit_mean'] = history['depositrest'].mean() if 'depositrest' in history else np.nan
        result.at[loan_idx, 'deposit_std'] = history['depositrest'].std() if 'depositrest' in history else np.nan
        result.at[loan_idx, 'deposit_max'] = history['depositrest'].max() if 'depositrest' in history else np.nan
        result.at[loan_idx, 'deposit_min'] = history['depositrest'].min() if 'depositrest' in history else np.nan
        result.at[loan_idx, 'deposit_total'] = history['depositsum'].sum() if 'depositsum' in history else np.nan
        result.at[loan_idx, 'draw_total'] = history['drawsum'].sum() if 'drawsum' in history else np.nan
        result.at[loan_idx, 'transaction_count'] = len(history)
        mean_val = result.at[loan_idx, 'deposit_mean']
        std_val = result.at[loan_idx, 'deposit_std']
        if pd.notna(mean_val) and mean_val != 0 and pd.notna(std_val):
            result.at[loan_idx, 'deposit_volatility'] = std_val / (mean_val + 1e-8)
        if pd.notna(result.at[loan_idx, 'deposit_total']) and pd.notna(result.at[loan_idx, 'draw_total']):
            result.at[loan_idx, 'net_deposit'] = result.at[loan_idx, 'deposit_total'] - result.at[loan_idx, 'draw_total']
    
    return result


def merge_features_with_target(features_df, target_df, data_dict):
    """
    Merge features with target variable based on clicode and time windows
    
    The new implementation enforces one row per loan by:
    - Using merge_asof for time-series features (point-in-time)
    - Vectorizing firm and profit lookups
    - Computing deposit and loan-specific features after alignment
    """
    logger.info("Merging features with target variable...")
    
    # ---------- Prepare target loans ----------
    target_df = target_df.copy()
    if 'contno' in target_df.columns:
        target_df['contno'] = target_df['contno'].astype(str)
    else:
        target_df['contno'] = target_df.index.astype(str)
    missing_contno = target_df['contno'].isin(['nan', 'None', '', 'NaT'])
    target_df.loc[missing_contno, 'contno'] = target_df.loc[missing_contno].index.map(lambda idx: f"loan_{idx}")
    target_df['clicode'] = target_df['clicode'].astype(str)
    target_df['begindate'] = pd.to_datetime(target_df['begindate'], format='%Y%m%d', errors='coerce')
    
    loans = target_df.copy()
    loans['clicode'] = loans['clicode'].astype(str)
    loans = loans[loans['begindate'].notna()].copy()
    
    dup_count = loans[loans['contno'].notna()].duplicated('contno').sum() if 'contno' in loans.columns else 0
    if dup_count > 0:
        logger.warning(f"Target data has {dup_count} duplicate contno entries. Keeping the latest begindate per loan.")
        loans = loans.sort_values('begindate').drop_duplicates('contno', keep='last')
    
    meta_cols = [
        'contno', 'clicode', 'begindate', 'default',
        'baserate', 'floatrange', 'loansum', 'loansum_vch',
        'loan_term_days', 'repayway', 'guarform', 'guarway',
        'loantyp1', 'loantyp2', 'loan_amount'
    ]
    for col in meta_cols:
        if col not in loans.columns:
            loans[col] = np.nan
    
    loans = loans[meta_cols].copy()
    loans['loansum_vch'] = loans['loansum_vch'].fillna(loans['loansum'])
    loans['_loan_order'] = np.arange(len(loans))

    # ---------- Remove loan-level columns from engineered feature panel ----------
    features_df = features_df.copy()
    loan_level_cols = {
        'default',
        'baserate', 'floatrange', 'loansum', 'loansum_vch',
        'loan_term_days', 'repayway', 'guarform', 'guarway',
        'loantyp1', 'loantyp2', 'loan_amount',
        'loan_interest_rate', 'annual_interest_expense',
        'new_loan_interest', 'total_interest_expense',
        'interest_coverage_capacity'
    }
    drop_from_features = [col for col in features_df.columns if col in loan_level_cols]
    if drop_from_features:
        logger.info(
            "Removing %d loan-level columns from engineered features before merge: %s",
            len(drop_from_features),
            drop_from_features[:10]
        )
        features_df = features_df.drop(columns=drop_from_features, errors='ignore')
    
    # ---------- Merge time-series engineered features ----------
    if 'repdate' in features_df.columns:
        ts_df = features_df.copy()
        ts_df['clicode'] = ts_df['clicode'].astype(str)
        ts_df['repdate'] = pd.to_datetime(ts_df['repdate'], format='%Y%m%d', errors='coerce')
        ts_df = ts_df.dropna(subset=['repdate'])
        keep_cols = [c for c in ts_df.columns if c not in ['contno']]
        loans_sorted = loans.sort_values(['begindate', 'clicode']).reset_index(drop=True)
        ts_sorted = ts_df[keep_cols].sort_values(['repdate', 'clicode']).reset_index(drop=True)
        loans = pd.merge_asof(
            loans_sorted,
            ts_sorted,
            left_on='begindate',
            right_on='repdate',
            by='clicode',
            direction='backward',
            allow_exact_matches=True
        )
        loans = loans.sort_values('_loan_order')
        loans = loans.drop(columns=['repdate'], errors='ignore')
    else:
        logger.warning("Features dataframe missing repdate; skipping point-in-time merge.")
    
    # ---------- Firm info (static) ----------
    firm_lookup = _prepare_firm_lookup(data_dict.get('firm_info', pd.DataFrame()))
    if not firm_lookup.empty:
        loans = loans.merge(firm_lookup, on='clicode', how='left')
    loan_year = loans['begindate'].dt.year
    loans['firm_age'] = loan_year - loans['found_year']
    loans['ceo_age'] = loan_year - loans['birthday_ceo_year']
    loans['cfo_age'] = loan_year - loans['birthday_cfo_year']
    for col in ['firm_age', 'ceo_age', 'cfo_age']:
        loans[col] = loans[col].where((loans[col] >= 0) & (loans[col] < 200))
    loans = loans.drop(columns=['found_year', 'birthday_ceo_year', 'birthday_cfo_year'], errors='ignore')
    
    # ---------- Profit snapshot for interest/revenue ----------
    profit_df = data_dict.get('profit', pd.DataFrame())
    if 'repdate' in profit_df.columns:
        profit_panel = profit_df[['clicode', 'repdate', 'item13', 'item3']].copy()
        profit_panel['clicode'] = profit_panel['clicode'].astype(str)
        profit_panel['repdate'] = pd.to_datetime(profit_panel['repdate'], format='%Y%m%d', errors='coerce')
        profit_panel = profit_panel.dropna(subset=['repdate'])
        loans_sorted = loans.sort_values(['begindate', 'clicode']).reset_index(drop=True)
        profit_sorted = profit_panel.sort_values(['repdate', 'clicode']).reset_index(drop=True)
        loans = pd.merge_asof(
            loans_sorted,
            profit_sorted,
            left_on='begindate',
            right_on='repdate',
            by='clicode',
            direction='backward',
            allow_exact_matches=True
        )
        loans = loans.sort_values('_loan_order')
        loans = loans.drop(columns=['repdate'], errors='ignore')
        loans = loans.rename(columns={'item13': 'latest_item13', 'item3': 'latest_item3'})
    else:
        loans['latest_item13'] = np.nan
        loans['latest_item3'] = np.nan
    
    # ---------- Deposit aggregates ----------
    deposit_df = data_dict.get('deposit', pd.DataFrame())
    deposit_date_col = None
    if deposit_df is not None and not deposit_df.empty:
        deposit_df = deposit_df.copy()
        deposit_df['clicode'] = deposit_df['clicode'].astype(str)
        date_cols = [col for col in deposit_df.columns if 'date' in col.lower()]
        if date_cols:
            deposit_date_col = date_cols[0]
            deposit_df[deposit_date_col] = pd.to_datetime(deposit_df[deposit_date_col], format='%Y%m%d', errors='coerce')
    deposit_features = _compute_deposit_features(loans[['clicode', 'begindate']].copy(), deposit_df, deposit_date_col)
    for col in deposit_features.columns:
        loans[col] = deposit_features[col]
    
    # ---------- Loan-specific contract features ----------
    float_adj = 1 + loans['floatrange'].fillna(0) / 100
    loans['loan_interest_rate'] = loans['baserate'] * float_adj
    loans.loc[loans['baserate'].isna(), 'loan_interest_rate'] = np.nan
    
    loans['annual_interest_expense'] = np.where(
        loans['loan_interest_rate'].notna() & loans['loansum_vch'].notna(),
        loans['loansum_vch'] * loans['loan_interest_rate'] / 100,
        np.nan
    )
    loans['new_loan_interest'] = loans['annual_interest_expense']
    loans['total_interest_expense'] = loans['new_loan_interest']
    loans.loc[loans['latest_item13'].notna(), 'total_interest_expense'] = (
        loans['new_loan_interest'].fillna(0) + loans['latest_item13']
    )
    loans['interest_coverage_capacity'] = np.where(
        (loans['total_interest_expense'].notna()) & (loans['latest_item3'].notna()) & (loans['latest_item3'] > 0),
        loans['total_interest_expense'] / (loans['latest_item3'] + 1e-8),
        np.nan
    )
    
    # ---------- Final cleanup ----------
    loans = loans.sort_values('_loan_order').drop(columns=['_loan_order'])
    exclusion_cols = {
        'default', 'begindate', 'baserate', 'floatrange', 'loansum',
        'loansum_vch', 'loan_term_days', 'repayway', 'guarform',
        'guarway', 'loantyp1', 'loantyp2', 'loan_amount',
        'latest_item13', 'latest_item3'
    }
    exclude_for_X = {'contno', 'clicode', 'default'}.union(exclusion_cols)
    loans = loans.drop_duplicates('contno', keep='last')
    
    # Drop duplicated columns created by merges (e.g., *_x, *_y)
    for col in [c for c in loans.columns if c.endswith('_x') or c.endswith('_y')]:
        base = col[:-2]
        if base in loans.columns:
            loans[base] = loans[base].combine_first(loans[col])
            loans.drop(columns=[col], inplace=True)
        else:
            loans.rename(columns={col: base}, inplace=True)
    
    feature_cols = [col for col in loans.columns if col not in exclude_for_X]
    X = loans[feature_cols].copy()
    y = loans['default'].copy()
    
    logger.info(f"Merged dataset: {len(X)} samples, {len(feature_cols)} features")
    logger.info(f"Default rate: {y.mean():.2%} ({y.sum()} defaults / {len(y)} total)")
    
    dup_after = loans.duplicated('contno').sum()
    if dup_after:
        logger.warning(f"Duplicate loans remain after merge: {dup_after}")
    else:
        logger.info("Each loan now has a single observation (no duplicate contno).")
    
    return X, y


def run_comprehensive_feature_selection(X, y, focus_on_missing_and_regression=False):
    """
    Run comprehensive feature selection pipeline and report results
    
    Args:
        X: Feature dataframe
        y: Target variable
        focus_on_missing_and_regression: If True, only run missing value analysis and statistical regression
        
    Returns:
        dict: Results from all selection methods
    """
    logger.info("=" * 80)
    logger.info("COMPREHENSIVE FEATURE SELECTION PIPELINE")
    if focus_on_missing_and_regression:
        logger.info("FOCUS MODE: Missing Value Analysis + Statistical Regression (Prof.Su Method)")
    logger.info("=" * 80)
    
    results = {
        'initial_features': list(X.columns),
        'initial_count': len(X.columns),
        'methods': {}
    }
    
    # Step 1: Missing Value Analysis
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: Missing Value Analysis")
    logger.info("=" * 80)
    missing_stats = analyze_missing_values(X)
    high_missing = missing_stats[missing_stats['missing_pct'] > 50]['feature'].tolist()
    results['removed_high_missing'] = high_missing
    logger.info(f"Features with >50% missing: {len(high_missing)}")
    if high_missing:
        logger.info(f"Removed: {high_missing[:10]}...")
        X = X.drop(columns=high_missing)
    
    # Prepare numeric features for later use
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X_numeric = X[numeric_cols].copy()
    X_numeric = X_numeric.fillna(X_numeric.median())
    
    if not focus_on_missing_and_regression:
        # Step 2: Variance Threshold
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: Variance Threshold Selection")
        logger.info("=" * 80)
        try:
            var_selected = variance_threshold_selection(X_numeric, y, threshold=config.VARIANCE_THRESHOLD)
            var_removed = [c for c in X_numeric.columns if c not in var_selected]
            results['methods']['variance'] = {
                'selected': var_selected,
                'removed': var_removed,
                'count': len(var_selected)
            }
            logger.info(f"Selected: {len(var_selected)}, Removed: {len(var_removed)}")
        except Exception as e:
            logger.error(f"Variance selection failed: {e}")
            results['methods']['variance'] = {'error': str(e)}
        
        # Step 3: VIF (Multicollinearity)
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: VIF Selection (Multicollinearity)")
        logger.info("=" * 80)
        try:
            vif_selected = vif_selection(X_numeric, y, threshold=config.VIF_THRESHOLD)
            vif_removed = [c for c in X_numeric.columns if c not in vif_selected]
            results['methods']['vif'] = {
                'selected': vif_selected,
                'removed': vif_removed,
                'count': len(vif_selected)
            }
            logger.info(f"Selected: {len(vif_selected)}, Removed: {len(vif_removed)}")
        except Exception as e:
            logger.error(f"VIF selection failed: {e}")
            results['methods']['vif'] = {'error': str(e)}
        
        # Step 4: Univariate Selection (F-test + Chi-square)
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: Univariate Selection (F-test + Chi-square)")
        logger.info("=" * 80)
        try:
            uni_selected = univariate_selection(X, y, k=config.MAX_FEATURES)
            uni_removed = [c for c in X.columns if c not in uni_selected]
            results['methods']['univariate'] = {
                'selected': uni_selected,
                'removed': uni_removed,
                'count': len(uni_selected)
            }
            logger.info(f"Selected: {len(uni_selected)} features")
        except Exception as e:
            logger.error(f"Univariate selection failed: {e}")
            results['methods']['univariate'] = {'error': str(e)}
        
        # Step 5: Information Value
        logger.info("\n" + "=" * 80)
        logger.info("STEP 5: Information Value Selection")
        logger.info("=" * 80)
        try:
            iv_selected = iv_selection(X_numeric, y, top_k=config.MAX_FEATURES)
            iv_removed = [c for c in X_numeric.columns if c not in iv_selected]
            results['methods']['iv'] = {
                'selected': iv_selected,
                'removed': iv_removed,
                'count': len(iv_selected)
            }
            logger.info(f"Selected: {len(iv_selected)} features")
        except Exception as e:
            logger.error(f"IV selection failed: {e}")
            results['methods']['iv'] = {'error': str(e)}
        
        # Step 7: Ensemble Selection
        logger.info("\n" + "=" * 80)
        logger.info("STEP 7: Ensemble Selection")
        logger.info("=" * 80)
        try:
            ensemble_selected = select_features(X, y, method='ensemble', top_k=config.MAX_FEATURES)
            ensemble_removed = [c for c in X.columns if c not in ensemble_selected]
            results['methods']['ensemble'] = {
                'selected': ensemble_selected,
                'removed': ensemble_removed,
                'count': len(ensemble_selected)
            }
            logger.info(f"Selected: {len(ensemble_selected)} features")
        except Exception as e:
            logger.error(f"Ensemble selection failed: {e}")
            results['methods']['ensemble'] = {'error': str(e)}
    else:
        logger.info("\n" + "=" * 80)
        logger.info("Skipping variance/VIF/univariate/IV/ensemble steps (focus mode).")
        logger.info("=" * 80)
    
    # Step 6: Statistical Regression (Prof.Su method) - Always run this method
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: Statistical Regression Selection (Prof.Su Method)")
    logger.info("=" * 80)
    try:
        detailed_regression_results = {}
        stat_selected, group_results = statistical_regression_selection(
            X, y, 
            feature_categories=None, 
            top_k=config.MAX_FEATURES,
            detailed_results=detailed_regression_results
        )
        stat_removed = [c for c in X.columns if c not in stat_selected]
        results['methods']['statistical_regression'] = {
            'selected': stat_selected,
            'removed': stat_removed,
            'count': len(stat_selected),
            'group_results': group_results  # Store detailed group-by-group results
        }
        logger.info(f"Selected: {len(stat_selected)} features")
    except Exception as e:
        logger.error(f"Statistical regression selection failed: {e}", exc_info=True)
        results['methods']['statistical_regression'] = {'error': str(e)}
    
    return results


def generate_feature_selection_report(results, output_path):
    """
    Generate detailed feature selection report
    
    Args:
        results: Dictionary with selection results
        output_path: Path to save report
    """
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("FEATURE SELECTION REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"\nInitial Features: {results['initial_count']}")
    report_lines.append(f"Features Removed (High Missing): {len(results.get('removed_high_missing', []))}")
    report_lines.append("\n" + "=" * 80)
    
    # Summary by method
    report_lines.append("\nSELECTION SUMMARY BY METHOD:")
    report_lines.append("-" * 80)
    for method, result in results['methods'].items():
        if 'error' in result:
            report_lines.append(f"\n{method.upper()}: ERROR - {result['error']}")
        else:
            report_lines.append(f"\n{method.upper()}:")
            report_lines.append(f"  Selected: {result['count']} features")
            report_lines.append(f"  Removed: {len(result['removed'])} features")
    
    # Detailed selected features
    report_lines.append("\n" + "=" * 80)
    report_lines.append("SELECTED FEATURES BY METHOD:")
    report_lines.append("=" * 80)
    
    for method, result in results['methods'].items():
        if 'error' not in result and result['selected']:
            report_lines.append(f"\n{method.upper()} ({len(result['selected'])} features):")
            for i, feat in enumerate(result['selected'][:20], 1):  # Show first 20
                report_lines.append(f"  {i}. {feat}")
            if len(result['selected']) > 20:
                report_lines.append(f"  ... and {len(result['selected']) - 20} more")
            
            # Add detailed group-by-group results for statistical regression
            if method == 'statistical_regression' and 'group_results' in result:
                report_lines.append("\n" + "-" * 80)
                report_lines.append("DETAILED GROUP-BY-GROUP REGRESSION RESULTS:")
                report_lines.append("-" * 80)
                for group_name, group_data in result['group_results'].items():
                    if 'error' in group_data:
                        report_lines.append(f"\n{group_name}: ERROR - {group_data['error']}")
                        continue
                    
                    report_lines.append(f"\n{group_name} ({len(group_data['features'])} features):")
                    if 'regression_results' in group_data:
                        reg_df = group_data['regression_results']
                        report_lines.append(f"  {'Feature':<25} {'Coef':>10} {'Z-stat':>10} {'P-value':>10} {'Economic':>12} {'Selected':>10}")
                        report_lines.append("  " + "-" * 88)
                        for _, row in reg_df.iterrows():
                            selected_mark = "✓" if row['feature'] in group_data.get('selected', []) else ""
                            report_lines.append(f"  {row['feature']:<25} {row['coefficient']:>10.4f} "
                                              f"{row['z_statistic']:>10.2f} {row['pvalue']:>10.4f} "
                                              f"{row['economic_sense']:>12} {selected_mark:>10}")
                        
                        if group_data.get('selected'):
                            report_lines.append(f"\n  Selected from this group: {', '.join(group_data['selected'])}")
                            for feat in group_data['selected']:
                                feat_row = reg_df[reg_df['feature'] == feat].iloc[0]
                                report_lines.append(f"    - {feat}: Coef={feat_row['coefficient']:.4f}, "
                                                  f"Z={feat_row['z_statistic']:.2f}, "
                                                  f"P={feat_row['pvalue']:.4f}, "
                                                  f"Economic={feat_row['economic_note']}")
    
    # Features removed and reasons
    report_lines.append("\n" + "=" * 80)
    report_lines.append("FEATURES REMOVED AND REASONS:")
    report_lines.append("=" * 80)
    
    # High missing
    if results.get('removed_high_missing'):
        report_lines.append(f"\nHIGH MISSING VALUES (>50%): {len(results['removed_high_missing'])} features")
        for feat in results['removed_high_missing'][:10]:
            report_lines.append(f"  - {feat}: >50% missing values")
    
    # By method
    for method, result in results['methods'].items():
        if 'error' not in result and result.get('removed'):
            report_lines.append(f"\n{method.upper()} REMOVED ({len(result['removed'])} features):")
            reasons = {
                'variance': 'Low variance (< threshold)',
                'vif': 'High multicollinearity (VIF >= 10)',
                'univariate': 'Low statistical significance',
                'iv': 'Low Information Value (< 0.02)',
                'statistical_regression': 'Low z-statistic or wrong coefficient direction',
                'ensemble': 'Low aggregate rank across methods'
            }
            reason = reasons.get(method, 'Not selected by this method')
            for feat in result['removed'][:10]:
                report_lines.append(f"  - {feat}: {reason}")
            if len(result['removed']) > 10:
                report_lines.append(f"  ... and {len(result['removed']) - 10} more")
    
    # Consensus features (selected by multiple methods)
    report_lines.append("\n" + "=" * 80)
    report_lines.append("CONSENSUS FEATURES (Selected by Multiple Methods):")
    report_lines.append("=" * 80)
    
    all_selections = {}
    for method, result in results['methods'].items():
        if 'error' not in result and result.get('selected'):
            for feat in result['selected']:
                if feat not in all_selections:
                    all_selections[feat] = []
                all_selections[feat].append(method)
    
    consensus_features = {k: v for k, v in all_selections.items() if len(v) >= 3}
    report_lines.append(f"\nFeatures selected by 3+ methods: {len(consensus_features)}")
    for feat, methods in sorted(consensus_features.items(), key=lambda x: len(x[1]), reverse=True)[:20]:
        report_lines.append(f"  - {feat}: Selected by {len(methods)} methods ({', '.join(methods)})")
    
    # Write report
    report_text = "\n".join(report_lines)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"\nReport saved to: {output_path}")
    print("\n" + report_text)
    
    return report_text


def main():
    """Main execution"""
    logger.info("Starting Feature Selection Pipeline")
    
    try:
        # Use dynamic paths from config (already configured based on BASE_DIR)
        # BASE_DIR is automatically calculated from config.py location, so it works on any server
        logger.info(f"Using data from: {config.DATA_DIR}")
        logger.info(f"Base directory: {config.BASE_DIR}")
        
        # Verify data files exist
        data_files = {
            'balsheet': config.BALSHEET_PATH,
            'cashflow': config.CASHFLOW_PATH,
            'profit': config.PROFIT_PATH,
            'cont_firm': config.CONT_FIRM_PATH,
            'firm_info': config.FIRM_INFO_PATH,
            'deposit': config.DEPOSIT_PATH
        }
        
        missing_files = []
        for name, path in data_files.items():
            if not path.exists():
                missing_files.append(f"{name}: {path}")
        
        if missing_files:
            logger.error(f"Missing data files:\n" + "\n".join(missing_files))
            raise FileNotFoundError(f"Some data files are missing. Please check paths in config.py")
        
        # Step 1: Load Data
        logger.info("\n[Step 1] Loading data...")
        data_dict_raw = load_data()
        logger.info(f"Loaded {len(data_dict_raw)} data sources")
        
        # Step 2: Preprocess Raw Data (date standardization, winsorization, log transformation)
        logger.info("\n[Step 2] Preprocessing raw data sources...")
        logger.info("  - Standardizing dates")
        logger.info("  - Performing financial sanity checks")
        logger.info("  - Winsorizing numerical variables")
        logger.info("  - Applying log transformation to Level variables")
        data_dict, raw_preprocessor = preprocess_raw_data(
            data_dict_raw,
            winsorize_percentiles=(config.PREPROCESSING_WINSORIZE_LOWER, config.PREPROCESSING_WINSORIZE_UPPER),
            log_transform=True,
            sanity_check=True
        )
        logger.info("Raw data preprocessing completed")
        
        # Step 3: Construct Target
        logger.info("\n[Step 3] Constructing target variable...")
        target_df = construct_target_variable(data_dict['cont_firm'])
        logger.info(f"Target: {target_df['default'].sum()} defaults / {len(target_df)} loans ({target_df['default'].mean():.2%})")
        
        # Step 4: Construct Features (using preprocessed raw data)
        logger.info("\n[Step 4] Engineering features from preprocessed data...")
        features_df = construct_all_features(data_dict)
        logger.info(f"Generated {features_df.shape[1]} features")
        
        # Step 5: Merge Features with Target
        logger.info("\n[Step 5] Merging features with target...")
        X, y = merge_features_with_target(features_df, target_df, data_dict)
        
        # Step 6: Data Availability Check
        logger.info("\n[Step 6] Checking data availability for each loan contract...")
        from src.data_preprocessing import check_data_availability_for_loans
        availability_df = check_data_availability_for_loans(data_dict, target_df)
        
        # Save availability report
        availability_report_path = config.PREPROCESSING_REPORTS_DIR / f"data_availability_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
        availability_df.to_csv(availability_report_path, index=False, encoding='utf-8')
        logger.info(f"Data availability report saved to: {availability_report_path}")
        
        # Step 7: Feature-Level Preprocessing (after feature construction)
        # This handles: missing values, winsorization of constructed ratios, duplicates
        logger.info("\n[Step 7] Running feature-level preprocessing...")
        logger.info("  Note: Raw data has already been winsorized and log-transformed")
        logger.info("  This step handles: missing values, ratio winsorization, duplicates")
        X_preprocessed, y_preprocessed, preprocessor = preprocess_data(
            X, 
            y,
            missing_threshold=config.PREPROCESSING_MISSING_THRESHOLD
        )
        
        # Add data availability to preprocessing report
        preprocessor.preprocessing_report['data_availability'] = {
            'availability_df': availability_df,
            'summary': {
                'total_loans': len(availability_df),
                'mean_balsheet': float(availability_df['balsheet_records'].mean()),
                'mean_cashflow': float(availability_df['cashflow_records'].mean()),
                'mean_profit': float(availability_df['profit_records'].mean()),
                'mean_deposit': float(availability_df['deposit_records'].mean()),
                'mean_previous_loans': float(availability_df['previous_loans'].mean()),
                'zero_balsheet': int((availability_df['balsheet_records'] == 0).sum()),
                'zero_cashflow': int((availability_df['cashflow_records'] == 0).sum()),
                'zero_profit': int((availability_df['profit_records'] == 0).sum()),
                'zero_deposit': int((availability_df['deposit_records'] == 0).sum()),
                'zero_previous_loans': int((availability_df['previous_loans'] == 0).sum()),
            }
        }
        
        # Generate preprocessing report
        preprocessing_report_path = config.PREPROCESSING_REPORTS_DIR / f"preprocessing_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.txt"
        preprocessor.generate_report(output_path=preprocessing_report_path)
        logger.info(f"Preprocessing report saved to: {preprocessing_report_path}")
        removed_cols = set(X.columns) - set(X_preprocessed.columns)
        added_cols = set(X_preprocessed.columns) - set(X.columns)
        logger.info(
            f"After preprocessing: {X_preprocessed.shape[1]} features "
            f"(removed {len(removed_cols)}, added {len(added_cols)})"
        )
        
        # Step 8: Run Feature Selection (Focus on missing value and statistical regression)
        # Note: Feature selection will standardize features internally for regression
        logger.info("\n[Step 8] Running feature selection (focus: missing value + statistical regression)...")
        logger.info("  Note: Features will be standardized during selection for regression analysis")
        results = run_comprehensive_feature_selection(X_preprocessed, y_preprocessed, focus_on_missing_and_regression=True)
        
        # Step 9: Generate Report
        logger.info("\n[Step 9] Generating feature selection report...")
        report_path = config.REPORTS_DIR / 'feature_selection_report.txt'
        report_text = generate_feature_selection_report(results, report_path)
        
        logger.info("\n" + "=" * 80)
        logger.info("FEATURE SELECTION COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        
        return results
        
    except Exception as e:
        logger.error(f"Feature selection pipeline failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    results = main()

