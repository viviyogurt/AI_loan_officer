"""
Feature engineering module

Constructs all features for corporate loan default prediction:
1. Financial ratios (liquidity, leverage, profitability, efficiency)
2. Cash flow ratios
3. Classic credit scoring models (Altman Z-score, Ohlson O-score)
4. Firm-specific features
5. Loan contract features
6. Bank relationship features
7. Time-series/trend features
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime
import src.config as config

logger = logging.getLogger(__name__)


def _normalize_repdate(df, date_col='repdate'):
    """Normalize repdate column to datetime format
    
    Args:
        df: DataFrame with repdate column
        date_col: Name of date column (default: 'repdate')
        
    Returns:
        DataFrame with normalized date column
    """
    if date_col not in df.columns:
        return df
    
    df = df.copy()
    
    # Check current type
    if pd.api.types.is_datetime64_any_dtype(df[date_col]):
        # Already datetime, return as is
        return df
    elif pd.api.types.is_integer_dtype(df[date_col]) or pd.api.types.is_float_dtype(df[date_col]):
        # Convert from YYYYMMDD integer format
        df[date_col] = pd.to_datetime(df[date_col].astype(str), format='%Y%m%d', errors='coerce')
    elif pd.api.types.is_object_dtype(df[date_col]):
        # Try to parse as string date
        df[date_col] = pd.to_datetime(df[date_col], format='%Y%m%d', errors='coerce')
    
    return df


def _get_col(df, col_name, prefer_suffix='_bs', use_log=True):
    """
    Helper function to get column from merged dataframe, handling suffixes
    Also prefers log-transformed versions if available
    
    Args:
        df: DataFrame
        col_name: Column name to look for
        prefer_suffix: Preferred suffix ('_bs', '_pl', '_cf')
        use_log: Whether to prefer log-transformed version (log_col_name) if available
        
    Returns:
        Series with the column data
    """
    # First, try to get log-transformed version if requested and available
    if use_log:
        log_col_name = f'log_{col_name}'
        # Try with preferred suffix first
        if f'{log_col_name}{prefer_suffix}' in df.columns:
            return df[f'{log_col_name}{prefer_suffix}']
        # Try without suffix
        elif log_col_name in df.columns:
            return df[log_col_name]
        # Try with alternative suffixes
        for suffix in ['_bs', '_pl', '_cf']:
            if f'{log_col_name}{suffix}' in df.columns:
                return df[f'{log_col_name}{suffix}']
    
    # Fall back to original column
    # Try with preferred suffix first
    if f'{col_name}{prefer_suffix}' in df.columns:
        return df[f'{col_name}{prefer_suffix}']
    # Try without suffix
    elif col_name in df.columns:
        return df[col_name]
    # Try with alternative suffix
    elif f'{col_name}_pl' in df.columns:
        return df[f'{col_name}_pl']
    else:
        # Return zeros if not found (to avoid errors)
        logger.warning(f"Column {col_name} not found in dataframe, returning zeros")
        return pd.Series(0, index=df.index)


def _safe_divide(numerator, denominator, epsilon=1e-8):
    """
    Safe division that handles zero denominators properly
    
    Args:
        numerator: Numerator series or scalar
        denominator: Denominator series or scalar
        epsilon: Small value to add to denominator (default: 1e-8)
        
    Returns:
        Series with division result, NaN where denominator is 0 or NaN
    """
    # Handle zero or negative denominators
    if isinstance(denominator, pd.Series):
        valid_mask = (denominator > epsilon) & denominator.notna()
        result = pd.Series(np.nan, index=denominator.index)
        result[valid_mask] = numerator[valid_mask] / (denominator[valid_mask] + epsilon)
        return result
    else:
        if denominator > epsilon and pd.notna(denominator):
            return numerator / (denominator + epsilon)
        else:
            return np.nan if isinstance(numerator, pd.Series) else np.nan


def construct_all_features(data_dict):
    """
    Main function to construct all features from all data sources
    
    Args:
        data_dict: Dictionary containing all dataframes
        
    Returns:
        DataFrame: Combined feature dataframe
    """
    logger.info("Starting feature engineering...")
    
    features_list = []
    
    # 1. Financial ratios from balance sheet and profit & loss (including loan-related features)
    logger.info("Constructing financial ratios...")
    financial_ratios = construct_financial_ratios(
        data_dict['balsheet'],
        data_dict['profit'],
        data_dict.get('cont_firm')  # Pass cont_firm for loan-related leverage features
    )
    features_list.append(financial_ratios)
    
    # 2. Cash flow ratios
    logger.info("Constructing cash flow ratios...")
    cashflow_ratios = construct_cashflow_ratios(
        data_dict['cashflow'],
        data_dict['balsheet'],
        data_dict['profit']
    )
    features_list.append(cashflow_ratios)
    
    # 3. Classic credit scoring models
    logger.info("Constructing Altman Z-score and Ohlson O-score...")
    credit_scores = construct_credit_scores(
        data_dict['balsheet'],
        data_dict['profit']
    )
    features_list.append(credit_scores)
    
    # 4. Firm-specific features
    # Note: Firm features will be calculated per-loan in merge_features_with_target
    # to avoid look-ahead bias. We skip adding them here.
    logger.info("Skipping firm-specific features extraction (will be calculated per-loan in merge)")
    
    # 5. Loan contract features (basic ones, loan-specific ones calculated in merge)
    logger.info("Extracting basic loan contract features...")
    loan_features = extract_loan_features(data_dict['cont_firm'])
    # Only keep basic loan features, loan-specific ones (LC_08, LC_09) will be calculated in merge
    basic_loan_cols = ['loan_amount', 'loan_term_days', 'repayway', 'guarform', 'guarway', 
                      'loantyp1', 'loantyp2', 'clicode', 'contno']
    loan_features = loan_features[[col for col in basic_loan_cols if col in loan_features.columns]]
    features_list.append(loan_features)
    
    # 6. Bank relationship features
    # Note: Deposit features will be calculated per-loan in merge_features_with_target
    # to avoid look-ahead bias. We skip adding them here.
    logger.info("Skipping deposit features extraction (will be calculated per-loan in merge)")
    
    # 7. Time-series/trend features
    logger.info("Constructing time-series trend features...")
    trend_features = construct_trend_features(
        data_dict['balsheet'],
        data_dict['profit']
    )
    features_list.append(trend_features)
    
    # Combine all features
    logger.info("Combining all features...")
    # Filter out empty dataframes
    features_list = [df for df in features_list if len(df) > 0]
    
    if len(features_list) == 0:
        logger.warning("No features to combine!")
        return pd.DataFrame()
    
    # Remove duplicate identifier columns before concatenating
    for i, df in enumerate(features_list):
        if i > 0:
            # Remove identifier columns that already exist in previous dataframes
            cols_to_drop = ['clicode', 'repdate']
            df = df.drop(columns=[col for col in cols_to_drop if col in df.columns and col in features_list[0].columns])
            features_list[i] = df
    
    # Concatenate features that have the same index structure (same number of rows)
    # Features with repdate should have same number of rows (financial statements)
    # Features without repdate (loan features) will be merged separately
    all_features = pd.concat(features_list, axis=1)
    
    # Ensure we have identifier columns
    if 'clicode' not in all_features.columns and len(features_list) > 0:
        if 'clicode' in features_list[0].columns:
            all_features['clicode'] = features_list[0]['clicode'].values
    if 'repdate' not in all_features.columns and len(features_list) > 0:
        if 'repdate' in features_list[0].columns:
            all_features['repdate'] = features_list[0]['repdate'].values
    
    logger.info(f"Total features constructed: {all_features.shape[1]}")
    
    return all_features


def construct_liquidity_ratios(bs_df):
    """Construct liquidity ratios from balance sheet"""
    ratios = pd.DataFrame(index=bs_df.index)
    
    # LR_01: Current Ratio
    ratios['current_ratio'] = _safe_divide(_get_col(bs_df, 'item1'), _get_col(bs_df, 'item34'))
    
    # LR_02: Quick Ratio (Acid Test)
    ratios['quick_ratio'] = _safe_divide(_get_col(bs_df, 'item1') - _get_col(bs_df, 'item11'), _get_col(bs_df, 'item34'))
    
    # LR_03: Cash Ratio
    ratios['cash_ratio'] = _safe_divide(_get_col(bs_df, 'item2'), _get_col(bs_df, 'item34'))
    
    # LR_04: Working Capital to Total Assets (Altman X1)
    ratios['wc_to_ta'] = _safe_divide(_get_col(bs_df, 'item1') - _get_col(bs_df, 'item34'), _get_col(bs_df, 'item33'))
    
    # LR_05: Cash to Total Assets
    ratios['cash_to_ta'] = _safe_divide(_get_col(bs_df, 'item2'), _get_col(bs_df, 'item33'))
    
    # LR_06: Quick Assets to Total Assets
    ratios['quick_assets_to_ta'] = _safe_divide(_get_col(bs_df, 'item1') - _get_col(bs_df, 'item11'), _get_col(bs_df, 'item33'))
    
    # LR_07: Current Assets to Total Assets
    ratios['current_assets_to_ta'] = _safe_divide(_get_col(bs_df, 'item1'), _get_col(bs_df, 'item33'))
    
    # LR_09: Cash to Total Debt
    ratios['cash_to_debt'] = _safe_divide(_get_col(bs_df, 'item2'), _get_col(bs_df, 'item57'))
    
    return ratios


def construct_leverage_ratios(bs_df, pl_df, cont_df=None):
    """Construct leverage/solvency ratios
    
    Args:
        bs_df: Balance sheet dataframe
        pl_df: Profit & loss dataframe (may have suffixes)
        cont_df: Loan contract dataframe (optional, for loan-related features)
    """
    ratios = pd.DataFrame(index=bs_df.index)
    
    # LS_01: Debt to Assets Ratio
    ratios['debt_to_assets'] = _safe_divide(_get_col(bs_df, 'item57'), _get_col(bs_df, 'item33'))
    
    # LS_02: Equity Multiplier
    ratios['equity_multiplier'] = _safe_divide(_get_col(bs_df, 'item33'), _get_col(bs_df, 'item59'))
    
    # LS_03: Long-term Debt Ratio
    ratios['lt_debt_ratio'] = _safe_divide(_get_col(bs_df, 'item50'), _get_col(bs_df, 'item33'))
    
    # LS_04: Interest Coverage Ratio
    ratios['interest_coverage'] = _safe_divide(_get_col(pl_df, 'item14', prefer_suffix='_pl'), _get_col(pl_df, 'item13', prefer_suffix='_pl'))
    
    # LS_05: Current Liabilities to Total Liabilities
    ratios['cl_to_tl'] = _safe_divide(_get_col(bs_df, 'item34'), _get_col(bs_df, 'item57'))
    
    # LS_06: Current Liabilities to Total Assets
    ratios['current_liabilities_to_ta'] = _safe_divide(_get_col(bs_df, 'item34'), _get_col(bs_df, 'item33'))
    
    # LS_07: Current Liabilities to Current Assets
    ratios['current_liabilities_to_ca'] = _safe_divide(_get_col(bs_df, 'item34'), _get_col(bs_df, 'item1'))
    
    # LS_08: Negative Equity Indicator
    ratios['negative_equity'] = ((_get_col(bs_df, 'item57') > _get_col(bs_df, 'item33'))).astype(int)
    
    # LS_09: Equity to Total Liabilities
    ratios['equity_to_liabilities'] = _safe_divide(_get_col(bs_df, 'item59'), _get_col(bs_df, 'item57'))
    
    # LS_12: Interest-bearing Debt Ratio
    # Check if item35 and item51 exist
    try:
        item35 = _get_col(bs_df, 'item35')
        item51 = _get_col(bs_df, 'item51')
        ratios['interest_bearing_debt_ratio'] = _safe_divide(item35 + item51, _get_col(bs_df, 'item57'))
    except (KeyError, ValueError):
        ratios['interest_bearing_debt_ratio'] = np.nan
    
    # Loan-related features (LS_10, LS_13-LS_17) require cont_df
    if cont_df is not None:
        # Merge cont_df with bs_df on clicode (need to align by clicode, not repdate)
        # For now, we'll add these in a separate function that handles the merge properly
        pass
    
    return ratios


def construct_profitability_ratios(bs_df, pl_df):
    """Construct profitability ratios"""
    ratios = pd.DataFrame(index=bs_df.index)
    
    # PR_01: Return on Assets (ROA)
    ratios['roa'] = _safe_divide(_get_col(pl_df, 'item22', prefer_suffix='_pl'), _get_col(bs_df, 'item33'))
    
    # PR_02: Return on Equity (ROE)
    ratios['roe'] = _safe_divide(_get_col(pl_df, 'item22', prefer_suffix='_pl'), _get_col(bs_df, 'item59'))
    
    # PR_03: Operating Profit Margin
    ratios['operating_margin'] = _safe_divide(_get_col(pl_df, 'item7', prefer_suffix='_pl'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # PR_04: Net Profit Margin
    ratios['net_margin'] = _safe_divide(_get_col(pl_df, 'item22', prefer_suffix='_pl'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # PR_05: Retained Earnings to Total Assets (Altman X2)
    ratios['re_to_ta'] = _safe_divide(_get_col(bs_df, 'item63'), _get_col(bs_df, 'item33'))
    
    # PR_06: EBIT to Total Assets (Altman X3)
    ratios['ebit_to_ta'] = _safe_divide(_get_col(pl_df, 'item14', prefer_suffix='_pl') + _get_col(pl_df, 'item13', prefer_suffix='_pl'), _get_col(bs_df, 'item33'))
    
    # PR_07: Net Income to Total Debt
    ratios['net_income_to_debt'] = _safe_divide(_get_col(pl_df, 'item22', prefer_suffix='_pl'), _get_col(bs_df, 'item57'))
    
    # PR_09: Operating Profit to Net Worth
    ratios['operating_profit_to_equity'] = _safe_divide(_get_col(pl_df, 'item7', prefer_suffix='_pl'), _get_col(bs_df, 'item59'))
    
    return ratios


def construct_efficiency_ratios(bs_df, pl_df):
    """Construct operating efficiency ratios"""
    ratios = pd.DataFrame(index=bs_df.index)
    
    # OE_01: Total Assets Turnover (Altman X5)
    ratios['asset_turnover'] = _safe_divide(_get_col(pl_df, 'item3', prefer_suffix='_pl'), _get_col(bs_df, 'item33'))
    
    # OE_02: Accounts Receivable Turnover
    ratios['ar_turnover'] = _safe_divide(_get_col(pl_df, 'item3', prefer_suffix='_pl'), _get_col(bs_df, 'item8'))
    
    # OE_03: Inventory Turnover
    ratios['inventory_turnover'] = _safe_divide(_get_col(pl_df, 'item4', prefer_suffix='_pl'), _get_col(bs_df, 'item11'))
    
    # OE_04: Cash to Sales
    ratios['cash_to_sales'] = _safe_divide(_get_col(bs_df, 'item2'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # OE_05: Accounts Receivable to Sales
    ratios['ar_to_sales'] = _safe_divide(_get_col(bs_df, 'item8'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # OE_06: Inventory to Sales
    ratios['inventory_to_sales'] = _safe_divide(_get_col(bs_df, 'item11'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # OE_07: Quick Assets to Sales
    ratios['quick_assets_to_sales'] = _safe_divide(_get_col(bs_df, 'item1') - _get_col(bs_df, 'item11'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # OE_08: Current Assets to Sales
    ratios['current_assets_to_sales'] = _safe_divide(_get_col(bs_df, 'item1'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # OE_09: Working Capital to Sales
    ratios['working_capital_to_sales'] = _safe_divide(_get_col(bs_df, 'item1') - _get_col(bs_df, 'item34'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    # OE_10: Net Worth to Sales
    ratios['net_worth_to_sales'] = _safe_divide(_get_col(bs_df, 'item59'), _get_col(pl_df, 'item3', prefer_suffix='_pl'))
    
    return ratios


def construct_loan_leverage_features(bs_df, pl_df, cont_df):
    """Construct loan-related leverage features (LS_10, LS_13-LS_17)
    
    These features require merging balance sheet, profit, and loan contract data.
    Note: Loan contract data doesn't have repdate, so we merge on clicode only.
    """
    # Normalize repdate columns to datetime before merging
    bs_df = _normalize_repdate(bs_df.copy())
    pl_df = _normalize_repdate(pl_df.copy())
    
    # Merge bs and pl first
    merged_financial = pd.merge(bs_df, pl_df, on=['clicode', 'repdate'], how='inner', suffixes=('_bs', '_pl'))
    
    # Prepare loan data
    cont_prep = cont_df.copy()
    cont_prep['begindate'] = pd.to_datetime(cont_prep['begindate'], format='%Y%m%d', errors='coerce')
    merged_financial['repdate'] = pd.to_datetime(merged_financial['repdate'], format='%Y%m%d', errors='coerce')
    
    # Initialize result dataframe
    result_df = merged_financial[['clicode', 'repdate']].copy()
    
    # Initialize feature columns
    result_df['loan_amount_to_ta'] = np.nan
    result_df['proposed_leverage_ratio'] = np.nan
    result_df['leverage_change'] = np.nan
    result_df['new_loan_interest'] = np.nan
    result_df['total_interest_expense'] = np.nan
    result_df['interest_coverage_capacity'] = np.nan
    
    # For each financial record, find the most recent loan before repdate
    for idx, row in merged_financial.iterrows():
        clicode = row['clicode']
        repdate = row['repdate']
        
        if pd.isna(repdate):
            continue
        
        # Find loans for this client before repdate
        client_loans = cont_prep[(cont_prep['clicode'] == clicode) & 
                                 (cont_prep['begindate'] < repdate) &
                                 (cont_prep['begindate'].notna())]
        
        if len(client_loans) == 0:
            continue
        
        # Use the most recent loan
        latest_loan = client_loans.sort_values('begindate', ascending=False).iloc[0]
        
        # Get financial values
        item33 = row.get('item33_bs', row.get('item33', np.nan))
        item57 = row.get('item57_bs', row.get('item57', np.nan))
        item13 = row.get('item13_pl', row.get('item13', np.nan))
        item3 = row.get('item3_pl', row.get('item3', np.nan))
        
        # Get loan values
        loansum = latest_loan.get('loansum', 0)
        loansum_vch = latest_loan.get('loansum_vch', loansum)
        baserate = latest_loan.get('baserate', np.nan)
        floatrange = latest_loan.get('floatrange', 0)
        
        # Calculate features
        if pd.notna(item33) and loansum > 0:
            result_df.loc[idx, 'loan_amount_to_ta'] = _safe_divide(loansum, item33)
        
        if pd.notna(item33) and pd.notna(item57) and loansum > 0:
            new_leverage = _safe_divide(item57 + loansum, item33 + loansum)
            current_leverage = _safe_divide(item57, item33)
            result_df.loc[idx, 'proposed_leverage_ratio'] = new_leverage
            result_df.loc[idx, 'leverage_change'] = new_leverage - current_leverage
        
        if pd.notna(baserate):
            new_interest = loansum_vch * baserate * (1 + floatrange / 100) / 100
            result_df.loc[idx, 'new_loan_interest'] = new_interest
            
            if pd.notna(item13):
                result_df.loc[idx, 'total_interest_expense'] = new_interest + item13
                
                if pd.notna(item3):
                    result_df.loc[idx, 'interest_coverage_capacity'] = _safe_divide(new_interest + item13, item3)
    
    return result_df


def construct_financial_ratios(bs_df, pl_df, cont_df=None):
    """Combine all financial ratios
    
    Args:
        bs_df: Balance sheet dataframe
        pl_df: Profit & loss dataframe
        cont_df: Loan contract dataframe (optional, for loan-related leverage features)
    """
    # Normalize repdate columns to datetime before merging
    bs_df = _normalize_repdate(bs_df.copy())
    pl_df = _normalize_repdate(pl_df.copy())
    
    # Merge on common keys (clicode, repdate)
    merged = pd.merge(bs_df, pl_df, on=['clicode', 'repdate'], how='inner', suffixes=('_bs', '_pl'))
    
    # Create a version with balance sheet columns (use _bs suffix columns, fallback to original)
    bs_merged = merged.copy()
    for col in bs_df.columns:
        if col not in ['clicode', 'repdate']:
            if f'{col}_bs' in merged.columns:
                bs_merged[col] = merged[f'{col}_bs']
            elif col in merged.columns:
                bs_merged[col] = merged[col]
    
    liquidity = construct_liquidity_ratios(bs_merged)
    leverage = construct_leverage_ratios(bs_merged, merged, cont_df)
    profitability = construct_profitability_ratios(bs_merged, merged)
    efficiency = construct_efficiency_ratios(bs_merged, merged)
    
    all_ratios = pd.concat([liquidity, leverage, profitability, efficiency], axis=1)
    
    # Add identifiers (already added by individual ratio functions, but ensure they exist)
    if 'clicode' not in all_ratios.columns:
        all_ratios['clicode'] = merged['clicode'].values
    if 'repdate' not in all_ratios.columns:
        all_ratios['repdate'] = merged['repdate'].values
    
    # Add loan-related leverage features if cont_df is provided
    if cont_df is not None:
        loan_leverage = construct_loan_leverage_features(bs_df, pl_df, cont_df)
        if len(loan_leverage) > 0:
            # Ensure repdate is datetime in both dataframes before merging
            all_ratios = _normalize_repdate(all_ratios.copy())
            loan_leverage = _normalize_repdate(loan_leverage.copy())
            # Merge loan leverage features on clicode and repdate
            all_ratios = pd.merge(all_ratios, loan_leverage, on=['clicode', 'repdate'], how='left')
    
    return all_ratios


def construct_cashflow_ratios(cf_df, bs_df, pl_df):
    """Construct cash flow ratios"""
    # Normalize repdate columns to datetime before merging
    cf_df = _normalize_repdate(cf_df.copy())
    bs_df = _normalize_repdate(bs_df.copy())
    pl_df = _normalize_repdate(pl_df.copy())
    
    # Merge dataframes
    merged = pd.merge(cf_df, bs_df, on=['clicode', 'repdate'], how='inner', suffixes=('_cf', '_bs'))
    merged = pd.merge(merged, pl_df, on=['clicode', 'repdate'], how='inner', suffixes=('', '_pl'))
    
    ratios = pd.DataFrame(index=merged.index)
    
    # CF_01: Operating Cash Flow to Debt
    ratios['ocf_to_debt'] = _safe_divide(_get_col(merged, 'item15', prefer_suffix='_cf'), _get_col(merged, 'item57', prefer_suffix='_bs'))
    
    # CF_02: Operating Cash Flow to Revenue
    ratios['ocf_to_revenue'] = _safe_divide(_get_col(merged, 'item15', prefer_suffix='_cf'), _get_col(merged, 'item3', prefer_suffix='_pl'))
    
    # CF_03: Free Cash Flow to Total Assets
    ratios['fcf_to_ta'] = _safe_divide(_get_col(merged, 'item15', prefer_suffix='_cf') - _get_col(merged, 'item22', prefer_suffix='_pl'), _get_col(merged, 'item33', prefer_suffix='_bs'))
    
    # CF_04: Cash Quality (Cash from operations / Revenue)
    ratios['cash_quality'] = _safe_divide(_get_col(merged, 'item1', prefer_suffix='_cf'), _get_col(merged, 'item3', prefer_suffix='_pl'))
    
    # CF_05: Operating Cash Flow to Total Assets
    ratios['ocf_to_ta'] = _safe_divide(_get_col(merged, 'item15', prefer_suffix='_cf'), _get_col(merged, 'item33', prefer_suffix='_bs'))
    
    # CF_06: Operating Cash Flow to Net Worth
    ratios['ocf_to_equity'] = _safe_divide(_get_col(merged, 'item15', prefer_suffix='_cf'), _get_col(merged, 'item59', prefer_suffix='_bs'))
    
    ratios['clicode'] = merged['clicode'].values
    ratios['repdate'] = merged['repdate'].values
    
    return ratios


def construct_credit_scores(bs_df, pl_df):
    """Construct Altman Z-score and Ohlson O-score"""
    # Normalize repdate columns to datetime before merging
    bs_df = _normalize_repdate(bs_df.copy())
    pl_df = _normalize_repdate(pl_df.copy())
    
    merged = pd.merge(bs_df, pl_df, on=['clicode', 'repdate'], how='inner', suffixes=('_bs', '_pl'))
    
    scores = pd.DataFrame(index=merged.index)
    
    # Altman Z-Score Components
    X1 = _safe_divide(_get_col(merged, 'item1', prefer_suffix='_bs') - _get_col(merged, 'item34', prefer_suffix='_bs'), _get_col(merged, 'item33', prefer_suffix='_bs'))  # WC/TA
    X2 = _safe_divide(_get_col(merged, 'item63', prefer_suffix='_bs'), _get_col(merged, 'item33', prefer_suffix='_bs'))  # RE/TA
    X3 = _safe_divide(_get_col(merged, 'item14', prefer_suffix='_pl') + _get_col(merged, 'item13', prefer_suffix='_pl'), _get_col(merged, 'item33', prefer_suffix='_bs'))  # EBIT/TA
    X4 = _safe_divide(_get_col(merged, 'item59', prefer_suffix='_bs'), _get_col(merged, 'item57', prefer_suffix='_bs'))  # Equity/Liabilities
    X5 = _safe_divide(_get_col(merged, 'item3', prefer_suffix='_pl'), _get_col(merged, 'item33', prefer_suffix='_bs'))  # Sales/TA
    
    # Altman Z'-Score (for private firms)
    scores['altman_zscore'] = 0.717*X1 + 0.847*X2 + 3.107*X3 + 0.420*X4 + 0.998*X5
    
    # Ohlson O-Score (simplified version)
    SIZE = np.log(_get_col(merged, 'item33', prefer_suffix='_bs') + 1)
    TLTA = _safe_divide(_get_col(merged, 'item57', prefer_suffix='_bs'), _get_col(merged, 'item33', prefer_suffix='_bs'))
    WCTA = _safe_divide(_get_col(merged, 'item1', prefer_suffix='_bs') - _get_col(merged, 'item34', prefer_suffix='_bs'), _get_col(merged, 'item33', prefer_suffix='_bs'))
    CLCA = _safe_divide(_get_col(merged, 'item34', prefer_suffix='_bs'), _get_col(merged, 'item1', prefer_suffix='_bs'))
    NITA = _safe_divide(_get_col(merged, 'item22', prefer_suffix='_pl'), _get_col(merged, 'item33', prefer_suffix='_bs'))
    
    # Simplified O-Score (full version requires more components)
    scores['ohlson_oscore'] = -1.32 - 0.407*SIZE + 6.03*TLTA - 1.43*WCTA + 0.076*CLCA - 1.72*NITA
    
    scores['clicode'] = merged['clicode'].values
    scores['repdate'] = merged['repdate'].values
    
    return scores


def extract_firm_features(firm_df):
    """Extract firm-specific features"""
    features = pd.DataFrame(index=firm_df.index)
    
    # Firm age (from founddate)
    current_year = datetime.now().year
    firm_df['founddate'] = pd.to_datetime(firm_df['founddate'], format='%Y%m%d', errors='coerce')
    features['firm_age'] = current_year - firm_df['founddate'].dt.year
    
    # Management quality indicators
    features['entlevel'] = firm_df['entlevel']
    features['techlevel'] = firm_df['techlevel']
    features['manlevel'] = firm_df['manlevel']
    features['marketort'] = firm_df['marketort']
    
    # Industry (will be one-hot encoded later)
    features['industry'] = firm_df['indkind1']
    
    # CEO/CFO characteristics
    features['ceo_age'] = current_year - firm_df['birthday_ceo']
    features['ceo_edu'] = firm_df['edulevel_ceo']
    features['cfo_age'] = current_year - firm_df['birthday_cfo']
    features['cfo_edu'] = firm_df['edulevel_cfo']
    
    # Business characteristics
    features['busiscale'] = firm_df['busiscale']
    features['economytyp'] = firm_df['economytyp']
    
    features['clicode'] = firm_df['clicode'].values
    
    return features


def extract_loan_features(cont_df):
    """Extract loan contract features"""
    features = pd.DataFrame(index=cont_df.index)
    
    # LC_01: Loan Amount
    features['loan_amount'] = cont_df['loansum']
    
    # LC_02: Loan term in days
    cont_df['begindate'] = pd.to_datetime(cont_df['begindate'], format='%Y%m%d', errors='coerce')
    cont_df['enddate'] = pd.to_datetime(cont_df['enddate'], format='%Y%m%d', errors='coerce')
    features['loan_term_days'] = (cont_df['enddate'] - cont_df['begindate']).dt.days
    
    # LC_03-LC_07: Loan characteristics
    features['repayway'] = cont_df['repayway']
    features['guarform'] = cont_df['guarform']
    features['guarway'] = cont_df['guarway']
    features['loantyp1'] = cont_df['loantyp1']
    features['loantyp2'] = cont_df['loantyp2']
    features['loankind'] = cont_df['loankind']
    
    # LC_08: Loan Interest Rate
    if 'baserate' in cont_df.columns and 'floatrange' in cont_df.columns:
        features['loan_interest_rate'] = cont_df['baserate'] * (1 + cont_df['floatrange'] / 100)
    else:
        features['loan_interest_rate'] = np.nan
    
    # LC_09: Annual Interest Expense
    if 'loansum_vch' in cont_df.columns and 'baserate' in cont_df.columns and 'floatrange' in cont_df.columns:
        features['annual_interest_expense'] = cont_df['loansum_vch'] * cont_df['baserate'] * (1 + cont_df['floatrange'] / 100) / 100
    else:
        features['annual_interest_expense'] = np.nan
    
    features['clicode'] = cont_df['clicode'].values
    features['contno'] = cont_df['contno'].values
    
    return features


def extract_deposit_features(deposit_df):
    """Extract bank relationship features from deposit data"""
    # Aggregate by client
    client_deposits = deposit_df.groupby('clicode').agg({
        'depositrest': ['mean', 'std', 'max', 'min'],
        'depositsum': 'sum',
        'drawsum': 'sum',
        'ordno': 'count'
    }).reset_index()
    
    # Flatten column names
    client_deposits.columns = ['clicode', 'deposit_mean', 'deposit_std', 'deposit_max', 
                               'deposit_min', 'deposit_total', 'draw_total', 'transaction_count']
    
    # Derived features
    client_deposits['deposit_volatility'] = _safe_divide(client_deposits['deposit_std'], client_deposits['deposit_mean'])
    client_deposits['net_deposit'] = client_deposits['deposit_total'] - client_deposits['draw_total']
    
    return client_deposits


def construct_trend_features(bs_df, pl_df):
    """Construct time-series trend features"""
    # Normalize repdate columns to datetime before processing
    bs_df = _normalize_repdate(bs_df.copy())
    pl_df = _normalize_repdate(pl_df.copy())
    
    # Sort by client and date
    bs_sorted = bs_df.sort_values(['clicode', 'repdate']).copy()
    pl_sorted = pl_df.sort_values(['clicode', 'repdate']).copy()
    
    # Item name mapping for more descriptive feature names
    item_map = {
        'item33': 'total_assets',
        'item57': 'total_liabilities',
        'item59': 'owner_equity',
        'item1': 'current_assets',
        'item34': 'current_liabilities',
        'item3': 'revenue',
        'item22': 'net_profit'
    }
    
    # TS_01-TS_10: Calculate year-over-year changes for balance sheet items
    bs_items = ['item33', 'item57', 'item59', 'item1', 'item34']  # Total assets, liabilities, equity, etc.
    
    for item in bs_items:
        if item in bs_sorted.columns:
            desc_name = item_map.get(item, item)
            bs_sorted[f'{desc_name}_{item}_yoy_change'] = bs_sorted.groupby('clicode')[item].pct_change()
            bs_sorted[f'{desc_name}_{item}_yoy_diff'] = bs_sorted.groupby('clicode')[item].diff()
    
    # TS_11-TS_14: Calculate year-over-year changes for profit & loss items
    pl_items = ['item3', 'item22']  # Revenue, Net Profit
    
    for item in pl_items:
        if item in pl_sorted.columns:
            desc_name = item_map.get(item, item)
            pl_sorted[f'{desc_name}_{item}_yoy_change'] = pl_sorted.groupby('clicode')[item].pct_change()
            pl_sorted[f'{desc_name}_{item}_yoy_diff'] = pl_sorted.groupby('clicode')[item].diff()
    
    # TS_15-TS_16: Rolling statistics for total assets
    if 'item33' in bs_sorted.columns:
        desc_name = item_map.get('item33', 'item33')
        bs_sorted[f'{desc_name}_item33_rolling_mean'] = bs_sorted.groupby('clicode')['item33'].rolling(window=4, min_periods=1).mean().reset_index(0, drop=True)
        bs_sorted[f'{desc_name}_item33_rolling_std'] = bs_sorted.groupby('clicode')['item33'].rolling(window=4, min_periods=1).std().reset_index(0, drop=True)
    
    # TS_17: Two-Year Negative Income Indicator
    if 'item22' in pl_sorted.columns:
        pl_sorted['is_negative'] = (pl_sorted['item22'] < 0).astype(int)
        grouped_pl = pl_sorted.groupby('clicode')
        pl_sorted['two_year_negative_income'] = (
            grouped_pl['is_negative'].rolling(window=2, min_periods=1).sum().reset_index(0, drop=True) >= 2
        ).astype(int)
        pl_sorted = pl_sorted.drop(columns=['is_negative'])
    
    # TS_18: Net Income Change Index (CHIN)
    if 'item22' in pl_sorted.columns:
        grouped_pl = pl_sorted.groupby('clicode')['item22']
        diff = grouped_pl.diff()
        abs_current = grouped_pl.transform(lambda x: x.abs())
        # Use transform for shift to ensure we get a Series
        abs_previous = grouped_pl.transform(lambda x: x.shift(1).abs())
        # All should be Series now, so arithmetic operations should work
        pl_sorted['net_income_change_index'] = _safe_divide(diff, abs_current + abs_previous)
    
    # TS_19: Sales Profit Margin Change Rate
    if 'item22' in pl_sorted.columns and 'item3' in pl_sorted.columns:
        # Calculate profit margin directly on columns
        pl_sorted['profit_margin'] = _safe_divide(pl_sorted['item22'], pl_sorted['item3'])
        # Calculate pct_change grouped by clicode
        grouped_pl = pl_sorted.groupby('clicode')
        pl_sorted['sales_profit_margin_change'] = grouped_pl['profit_margin'].pct_change()
        pl_sorted = pl_sorted.drop(columns=['profit_margin'])
    
    # TS_20: Accounts Receivable Turnover Change Rate
    # Need to merge bs and pl for this
    if 'item3' in pl_sorted.columns and 'item8' in bs_sorted.columns:
        # Ensure repdate is datetime before merging
        pl_subset = _normalize_repdate(pl_sorted[['clicode', 'repdate', 'item3']].copy())
        bs_subset = _normalize_repdate(bs_sorted[['clicode', 'repdate', 'item8']].copy())
        # Merge on clicode and repdate
        merged_ts = pd.merge(
            pl_subset,
            bs_subset,
            on=['clicode', 'repdate'],
            how='inner'
        )
        merged_ts = merged_ts.sort_values(['clicode', 'repdate'])
        # Calculate AR turnover directly on columns
        merged_ts['ar_turnover'] = _safe_divide(merged_ts['item3'], merged_ts['item8'])
        # Calculate pct_change grouped by clicode
        grouped_merged = merged_ts.groupby('clicode')
        merged_ts['ar_turnover_change'] = grouped_merged['ar_turnover'].pct_change()
        # Ensure repdate is datetime before merging back
        pl_sorted = _normalize_repdate(pl_sorted.copy())
        merged_ts_subset = _normalize_repdate(merged_ts[['clicode', 'repdate', 'ar_turnover_change']].copy())
        # Add to pl_sorted
        pl_sorted = pd.merge(pl_sorted, merged_ts_subset, 
                            on=['clicode', 'repdate'], how='left')
    
    # Collect all trend columns from bs_sorted
    bs_trend_cols = [col for col in bs_sorted.columns if '_yoy_' in col or '_rolling_' in col]
    bs_trend_df = bs_sorted[['clicode', 'repdate'] + bs_trend_cols].copy() if bs_trend_cols else pd.DataFrame(columns=['clicode', 'repdate'])
    
    # Collect all trend columns from pl_sorted
    pl_trend_cols = [col for col in pl_sorted.columns if '_yoy_' in col or 'negative_income' in col or 
                     'change_index' in col or 'margin_change' in col or 'turnover_change' in col]
    pl_trend_df = pl_sorted[['clicode', 'repdate'] + pl_trend_cols].copy() if pl_trend_cols else pd.DataFrame(columns=['clicode', 'repdate'])
    
    # Merge trend features
    if len(bs_trend_cols) > 0 and len(pl_trend_cols) > 0:
        # Ensure repdate is datetime in both dataframes before merging
        bs_trend_df = _normalize_repdate(bs_trend_df.copy())
        pl_trend_df = _normalize_repdate(pl_trend_df.copy())
        trend_features = pd.merge(bs_trend_df, pl_trend_df, on=['clicode', 'repdate'], how='outer')
    elif len(bs_trend_cols) > 0:
        trend_features = bs_trend_df
    elif len(pl_trend_cols) > 0:
        trend_features = pl_trend_df
    else:
        trend_features = pd.DataFrame(columns=['clicode', 'repdate'])
    
    return trend_features

