"""
Target variable construction module

Defines and constructs the default label for corporate loans based on:
- Loan repayment status
- Days past due
- Repayment amount vs. loan amount
"""

import pandas as pd
import numpy as np
import logging
import src.config as config

logger = logging.getLogger(__name__)


def construct_target_variable(cont_firm_df):
    """
    Construct default label for each loan contract
    
    Default definition options:
    1. Simple: If loansum > totrepay_vch at maturity → default
    2. Time-based: If repayment not complete within X days of enddate → default
    3. Threshold-based: If repaid < threshold% of loan amount → default
    
    Args:
        cont_firm_df: DataFrame containing loan contract information
        
    Returns:
        DataFrame: Original dataframe with added 'default' column (0/1)
    """
    logger.info("Constructing target variable (default label)...")
    
    df = cont_firm_df.copy()
    
    # Convert date columns to datetime
    df['begindate'] = pd.to_datetime(df['begindate'], format='%Y%m%d', errors='coerce')
    df['enddate'] = pd.to_datetime(df['enddate'], format='%Y%m%d', errors='coerce')
    
    # Calculate repayment ratio
    df['repayment_ratio'] = df['totrepay_vch'] / df['loansum']
    df['repayment_ratio'] = df['repayment_ratio'].fillna(0)
    
    # Calculate days past due (assuming current date is max enddate + buffer)
    # In practice, you would use actual current date
    max_enddate = df['enddate'].max()
    df['days_past_due'] = (max_enddate - df['enddate']).dt.days
    df['days_past_due'] = df['days_past_due'].clip(lower=0)
    
    # Construct default label using multiple criteria
    # Option 1: Repayment threshold
    default_by_repayment = (df['repayment_ratio'] < config.DEFAULT_REPAYMENT_THRESHOLD).astype(int)
    
    # Option 2: Days past due
    default_by_dpd = (df['days_past_due'] > config.DEFAULT_THRESHOLD_DAYS).astype(int)
    
    # Option 3: Combined logic (loan is default if repayment < threshold AND past due)
    df['default'] = ((df['repayment_ratio'] < config.DEFAULT_REPAYMENT_THRESHOLD) & 
                     (df['days_past_due'] > config.DEFAULT_THRESHOLD_DAYS)).astype(int)
    
    # Alternative: More lenient definition (OR instead of AND)
    # df['default'] = ((df['repayment_ratio'] < config.DEFAULT_REPAYMENT_THRESHOLD) | 
    #                  (df['days_past_due'] > config.DEFAULT_THRESHOLD_DAYS)).astype(int)
    
    # Log statistics
    default_rate = df['default'].mean()
    logger.info(f"Default rate: {default_rate:.2%}")
    logger.info(f"Total defaults: {df['default'].sum()} out of {len(df)} loans")
    logger.info(f"Default by repayment threshold: {default_by_repayment.sum()}")
    logger.info(f"Default by days past due: {default_by_dpd.sum()}")
    
    return df


def calculate_default_statistics(target_df):
    """
    Calculate and log default statistics
    
    Args:
        target_df: DataFrame with 'default' column
        
    Returns:
        dict: Dictionary of statistics
    """
    stats = {
        'total_loans': len(target_df),
        'defaults': target_df['default'].sum(),
        'non_defaults': (target_df['default'] == 0).sum(),
        'default_rate': target_df['default'].mean(),
        'default_by_loan_amount': target_df.groupby('default')['loansum'].agg(['sum', 'mean', 'count']).to_dict()
    }
    
    logger.info("\nDefault Statistics:")
    logger.info(f"  Total loans: {stats['total_loans']}")
    logger.info(f"  Defaults: {stats['defaults']} ({stats['default_rate']:.2%})")
    logger.info(f"  Non-defaults: {stats['non_defaults']}")
    
    return stats

