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
    
    # 1. Financial ratios from balance sheet and profit & loss
    logger.info("Constructing financial ratios...")
    financial_ratios = construct_financial_ratios(
        data_dict['balsheet'],
        data_dict['profit']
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
    logger.info("Extracting firm-specific features...")
    firm_features = extract_firm_features(data_dict['firm_info'])
    features_list.append(firm_features)
    
    # 5. Loan contract features
    logger.info("Extracting loan contract features...")
    loan_features = extract_loan_features(data_dict['cont_firm'])
    features_list.append(loan_features)
    
    # 6. Bank relationship features
    logger.info("Extracting bank relationship features...")
    deposit_features = extract_deposit_features(data_dict['deposit'])
    features_list.append(deposit_features)
    
    # 7. Time-series/trend features
    logger.info("Constructing time-series trend features...")
    trend_features = construct_trend_features(
        data_dict['balsheet'],
        data_dict['profit']
    )
    features_list.append(trend_features)
    
    # Combine all features
    logger.info("Combining all features...")
    all_features = pd.concat(features_list, axis=1)
    
    logger.info(f"Total features constructed: {all_features.shape[1]}")
    
    return all_features


def construct_liquidity_ratios(bs_df):
    """Construct liquidity ratios from balance sheet"""
    ratios = pd.DataFrame(index=bs_df.index)
    
    # Current Ratio
    ratios['current_ratio'] = bs_df['item1'] / (bs_df['item34'] + 1e-8)
    
    # Quick Ratio (Acid Test)
    ratios['quick_ratio'] = (bs_df['item1'] - bs_df['item11']) / (bs_df['item34'] + 1e-8)
    
    # Cash Ratio
    ratios['cash_ratio'] = bs_df['item2'] / (bs_df['item34'] + 1e-8)
    
    # Working Capital to Total Assets (Altman X1)
    ratios['wc_to_ta'] = (bs_df['item1'] - bs_df['item34']) / (bs_df['item33'] + 1e-8)
    
    return ratios


def construct_leverage_ratios(bs_df, pl_df):
    """Construct leverage/solvency ratios"""
    ratios = pd.DataFrame(index=bs_df.index)
    
    # Debt to Assets Ratio
    ratios['debt_to_assets'] = bs_df['item57'] / (bs_df['item33'] + 1e-8)
    
    # Equity Multiplier
    ratios['equity_multiplier'] = bs_df['item33'] / (bs_df['item59'] + 1e-8)
    
    # Long-term Debt Ratio
    ratios['lt_debt_ratio'] = bs_df['item50'] / (bs_df['item33'] + 1e-8)
    
    # Interest Coverage Ratio
    ratios['interest_coverage'] = pl_df['item14'] / (pl_df['item13'] + 1e-8)
    
    # Current Liabilities to Total Liabilities
    ratios['cl_to_tl'] = bs_df['item34'] / (bs_df['item57'] + 1e-8)
    
    return ratios


def construct_profitability_ratios(bs_df, pl_df):
    """Construct profitability ratios"""
    ratios = pd.DataFrame(index=bs_df.index)
    
    # Return on Assets (ROA)
    ratios['roa'] = pl_df['item22'] / (bs_df['item33'] + 1e-8)
    
    # Return on Equity (ROE)
    ratios['roe'] = pl_df['item22'] / (bs_df['item59'] + 1e-8)
    
    # Operating Profit Margin
    ratios['operating_margin'] = pl_df['item7'] / (pl_df['item3'] + 1e-8)
    
    # Net Profit Margin
    ratios['net_margin'] = pl_df['item22'] / (pl_df['item3'] + 1e-8)
    
    # Retained Earnings to Total Assets (Altman X2)
    ratios['re_to_ta'] = bs_df['item63'] / (bs_df['item33'] + 1e-8)
    
    # EBIT to Total Assets (Altman X3)
    ratios['ebit_to_ta'] = (pl_df['item14'] + pl_df['item13']) / (bs_df['item33'] + 1e-8)
    
    return ratios


def construct_efficiency_ratios(bs_df, pl_df):
    """Construct operating efficiency ratios"""
    ratios = pd.DataFrame(index=bs_df.index)
    
    # Total Assets Turnover (Altman X5)
    ratios['asset_turnover'] = pl_df['item3'] / (bs_df['item33'] + 1e-8)
    
    # Accounts Receivable Turnover
    ratios['ar_turnover'] = pl_df['item3'] / (bs_df['item8'] + 1e-8)
    
    # Inventory Turnover
    ratios['inventory_turnover'] = pl_df['item4'] / (bs_df['item11'] + 1e-8)
    
    return ratios


def construct_financial_ratios(bs_df, pl_df):
    """Combine all financial ratios"""
    # Merge on common keys (clicode, repdate)
    merged = pd.merge(bs_df, pl_df, on=['clicode', 'repdate'], how='inner', suffixes=('_bs', '_pl'))
    
    liquidity = construct_liquidity_ratios(merged)
    leverage = construct_leverage_ratios(merged, merged)
    profitability = construct_profitability_ratios(merged, merged)
    efficiency = construct_efficiency_ratios(merged, merged)
    
    all_ratios = pd.concat([liquidity, leverage, profitability, efficiency], axis=1)
    
    # Add identifiers
    all_ratios['clicode'] = merged['clicode'].values
    all_ratios['repdate'] = merged['repdate'].values
    
    return all_ratios


def construct_cashflow_ratios(cf_df, bs_df, pl_df):
    """Construct cash flow ratios"""
    # Merge dataframes
    merged = pd.merge(cf_df, bs_df, on=['clicode', 'repdate'], how='inner', suffixes=('_cf', '_bs'))
    merged = pd.merge(merged, pl_df, on=['clicode', 'repdate'], how='inner', suffixes=('', '_pl'))
    
    ratios = pd.DataFrame(index=merged.index)
    
    # Operating Cash Flow to Debt
    ratios['ocf_to_debt'] = merged['item15_cf'] / (merged['item57'] + 1e-8)
    
    # Operating Cash Flow to Revenue
    ratios['ocf_to_revenue'] = merged['item15_cf'] / (merged['item3'] + 1e-8)
    
    # Free Cash Flow to Total Assets
    ratios['fcf_to_ta'] = (merged['item15_cf'] - merged['item22']) / (merged['item33'] + 1e-8)
    
    # Cash Quality (Cash from operations / Revenue)
    ratios['cash_quality'] = merged['item1_cf'] / (merged['item3'] + 1e-8)
    
    ratios['clicode'] = merged['clicode'].values
    ratios['repdate'] = merged['repdate'].values
    
    return ratios


def construct_credit_scores(bs_df, pl_df):
    """Construct Altman Z-score and Ohlson O-score"""
    merged = pd.merge(bs_df, pl_df, on=['clicode', 'repdate'], how='inner', suffixes=('_bs', '_pl'))
    
    scores = pd.DataFrame(index=merged.index)
    
    # Altman Z-Score Components
    X1 = (merged['item1'] - merged['item34']) / (merged['item33'] + 1e-8)  # WC/TA
    X2 = merged['item63'] / (merged['item33'] + 1e-8)  # RE/TA
    X3 = (merged['item14'] + merged['item13']) / (merged['item33'] + 1e-8)  # EBIT/TA
    X4 = merged['item59'] / (merged['item57'] + 1e-8)  # Equity/Liabilities
    X5 = merged['item3'] / (merged['item33'] + 1e-8)  # Sales/TA
    
    # Altman Z'-Score (for private firms)
    scores['altman_zscore'] = 0.717*X1 + 0.847*X2 + 3.107*X3 + 0.420*X4 + 0.998*X5
    
    # Ohlson O-Score (simplified version)
    SIZE = np.log(merged['item33'] + 1)
    TLTA = merged['item57'] / (merged['item33'] + 1e-8)
    WCTA = (merged['item1'] - merged['item34']) / (merged['item33'] + 1e-8)
    CLCA = merged['item34'] / (merged['item1'] + 1e-8)
    NITA = merged['item22'] / (merged['item33'] + 1e-8)
    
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
    
    features['loan_amount'] = cont_df['loansum']
    
    # Loan term in days
    cont_df['begindate'] = pd.to_datetime(cont_df['begindate'], format='%Y%m%d', errors='coerce')
    cont_df['enddate'] = pd.to_datetime(cont_df['enddate'], format='%Y%m%d', errors='coerce')
    features['loan_term_days'] = (cont_df['enddate'] - cont_df['begindate']).dt.days
    
    # Loan characteristics
    features['repayway'] = cont_df['repayway']
    features['guarform'] = cont_df['guarform']
    features['guarway'] = cont_df['guarway']
    features['loantyp1'] = cont_df['loantyp1']
    features['loantyp2'] = cont_df['loantyp2']
    features['loankind'] = cont_df['loankind']
    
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
    client_deposits['deposit_volatility'] = client_deposits['deposit_std'] / (client_deposits['deposit_mean'] + 1e-8)
    client_deposits['net_deposit'] = client_deposits['deposit_total'] - client_deposits['draw_total']
    
    return client_deposits


def construct_trend_features(bs_df, pl_df):
    """Construct time-series trend features"""
    # Sort by client and date
    bs_sorted = bs_df.sort_values(['clicode', 'repdate'])
    pl_sorted = pl_df.sort_values(['clicode', 'repdate'])
    
    trend_features = pd.DataFrame()
    
    # Calculate year-over-year changes for key ratios
    key_items = ['item33', 'item57', 'item59', 'item1', 'item34']  # Total assets, liabilities, equity, etc.
    
    for item in key_items:
        if item in bs_sorted.columns:
            bs_sorted[f'{item}_yoy_change'] = bs_sorted.groupby('clicode')[item].pct_change()
            bs_sorted[f'{item}_yoy_diff'] = bs_sorted.groupby('clicode')[item].diff()
    
    # Select trend columns
    trend_cols = [col for col in bs_sorted.columns if '_yoy_' in col]
    trend_features = bs_sorted[['clicode', 'repdate'] + trend_cols].copy()
    
    return trend_features

