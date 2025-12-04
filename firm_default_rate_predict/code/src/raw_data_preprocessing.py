"""
Raw Data Preprocessing Module

This module handles preprocessing of raw data sources BEFORE feature construction:
1. Date standardization (convert all date columns to datetime)
2. Financial sanity checks (non-negative Total Assets, Liabilities, Revenue)
3. Winsorization of numerical variables (outlier capping)
4. Log transformation of Level variables (currency/size measures)

This preprocessing happens BEFORE feature engineering to ensure:
- Clean data for ratio calculations
- Proper handling of outliers before they propagate to ratios
- Log-transformed size variables for better interpretability
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple, List, Optional
from datetime import datetime
import src.config as config

logger = logging.getLogger(__name__)

# Define Level variables that should be log-transformed
LEVEL_VARIABLES_TO_LOG = {
    'balsheet': [
        'item33',  # Total Assets
        'item57',  # Total Liabilities
        'item59',  # Owner's Equity
        'item1',   # Current Assets
        'item34',  # Current Liabilities
        'item2',   # Cash
        'item8',   # Accounts Receivable
        'item11',  # Inventory
        'item50',  # Long-term Debt
    ],
    'profit': [
        'item3',   # Revenue / Sales
        'item13',  # Interest Expense
        'item14',  # Operating Profit (but can be negative, handle carefully)
    ],
    'cont_firm': [
        'loansum',  # Loan Amount
        'loansum_vch',  # Loan Amount (alternative column name)
    ],
    'deposit': [
        'depositrest',  # Deposit Balance
        'depositsum',  # Total Inflow
        'drawsum',     # Total Outflow
    ]
}

# Define date columns for each data source
DATE_COLUMNS = {
    'balsheet': 'repdate',
    'cashflow': 'repdate',
    'profit': 'repdate',
    'cont_firm': 'begindate',
    'deposit': 'date',  # Transaction date column
}

# Define financial sanity check rules
FINANCIAL_SANITY_RULES = {
    'balsheet': {
        'item33': {'min': 0, 'description': 'Total Assets cannot be negative or zero'},
        'item57': {'min': 0, 'description': 'Total Liabilities cannot be negative'},
    },
    'profit': {
        'item3': {'min': 0, 'description': 'Revenue cannot be negative'},
    }
}


class RawDataPreprocessor:
    """
    Preprocesses raw data sources before feature construction
    """
    
    def __init__(self,
                 winsorize_percentiles: Tuple[float, float] = (0.01, 0.99),
                 log_transform: bool = True,
                 sanity_check: bool = True,
                 min_year: int = 1900,
                 max_year: int = None):
        """
        Initialize raw data preprocessor
        
        Args:
            winsorize_percentiles: Percentiles for winsorization (lower, upper)
            log_transform: Whether to apply log transformation to Level variables
            sanity_check: Whether to perform financial sanity checks
            min_year: Minimum valid year for dates
            max_year: Maximum valid year for dates (default: current year + 1)
        """
        self.winsorize_percentiles = winsorize_percentiles
        self.log_transform = log_transform
        self.sanity_check = sanity_check
        
        if max_year is None:
            max_year = datetime.now().year + 1
        self.min_year = min_year
        self.max_year = max_year
        
        self.preprocessing_stats = {}
    
    def preprocess_all(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Preprocess all data sources
        
        Args:
            data_dict: Dictionary of raw dataframes
            
        Returns:
            Dictionary of preprocessed dataframes
        """
        logger.info("=" * 80)
        logger.info("RAW DATA PREPROCESSING")
        logger.info("=" * 80)
        
        preprocessed_dict = {}
        
        for source_name, df in data_dict.items():
            logger.info(f"\nPreprocessing {source_name}...")
            preprocessed_df = self.preprocess_source(source_name, df)
            preprocessed_dict[source_name] = preprocessed_df
        
        logger.info("\n" + "=" * 80)
        logger.info("RAW DATA PREPROCESSING COMPLETED")
        logger.info("=" * 80)
        
        return preprocessed_dict
    
    def preprocess_source(self, source_name: str, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess a single data source
        
        Args:
            source_name: Name of the data source ('balsheet', 'profit', etc.)
            df: Raw dataframe
            
        Returns:
            Preprocessed dataframe
        """
        df_processed = df.copy()
        stats = {}
        
        # Step 1: Standardize dates
        if source_name in DATE_COLUMNS:
            date_col = DATE_COLUMNS[source_name]
            # For deposit, check actual column name (might be date, txdate, txndate, etc.)
            if source_name == 'deposit' and date_col not in df_processed.columns:
                # Try common variations
                for alt_col in ['date', 'txdate', 'txndate', 'transaction_date']:
                    if alt_col in df_processed.columns:
                        date_col = alt_col
                        break
            
            if date_col in df_processed.columns:
                logger.info(f"  Standardizing date column: {date_col}")
                df_processed, date_stats = self._standardize_dates(df_processed, date_col)
                stats['date_standardization'] = date_stats
            else:
                logger.warning(f"  Date column '{DATE_COLUMNS[source_name]}' not found in {source_name}. Available columns: {list(df_processed.columns)[:10]}")
        
        # Step 2: Financial sanity checks
        if self.sanity_check and source_name in FINANCIAL_SANITY_RULES:
            logger.info(f"  Performing financial sanity checks...")
            df_processed, sanity_stats = self._check_financial_sanity(df_processed, source_name)
            stats['sanity_checks'] = sanity_stats
        
        # Step 3: Winsorize numerical variables
        logger.info(f"  Winsorizing numerical variables...")
        df_processed, winsorize_stats = self._winsorize_numerical(df_processed, source_name)
        stats['winsorization'] = winsorize_stats
        
        # Step 4: Log transform Level variables
        if self.log_transform and source_name in LEVEL_VARIABLES_TO_LOG:
            logger.info(f"  Applying log transformation to Level variables...")
            df_processed, log_stats = self._log_transform_level_vars(df_processed, source_name)
            stats['log_transformation'] = log_stats
        
        self.preprocessing_stats[source_name] = stats
        return df_processed
    
    def _standardize_dates(self, df: pd.DataFrame, date_col: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Standardize date column to datetime objects
        
        Args:
            df: Dataframe
            date_col: Name of date column
            
        Returns:
            Tuple of (processed_df, stats_dict)
        """
        stats = {
            'original_type': str(df[date_col].dtype),
            'invalid_dates': 0,
            'future_dates': 0,
            'too_old_dates': 0,
        }
        
        # Convert to datetime
        if df[date_col].dtype == 'object' or df[date_col].dtype.name.startswith('int'):
            # Try common formats
            df[date_col] = pd.to_datetime(df[date_col], format='%Y%m%d', errors='coerce')
        else:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        
        # Check for invalid dates
        invalid_mask = df[date_col].isna()
        stats['invalid_dates'] = invalid_mask.sum()
        
        # Check for future dates
        if stats['invalid_dates'] < len(df):
            future_mask = df[date_col] > pd.Timestamp(f'{self.max_year}-12-31')
            stats['future_dates'] = future_mask.sum()
            df.loc[future_mask, date_col] = pd.NaT
        
        # Check for too old dates
        if stats['invalid_dates'] < len(df):
            old_mask = df[date_col] < pd.Timestamp(f'{self.min_year}-01-01')
            stats['too_old_dates'] = old_mask.sum()
            df.loc[old_mask, date_col] = pd.NaT
        
        logger.info(f"    Converted {date_col} to datetime")
        logger.info(f"    Invalid dates: {stats['invalid_dates']}, Future dates: {stats['future_dates']}, Too old: {stats['too_old_dates']}")
        
        return df, stats
    
    def _check_financial_sanity(self, df: pd.DataFrame, source_name: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Check financial data for accounting impossibilities
        
        Args:
            df: Dataframe
            source_name: Name of data source
            
        Returns:
            Tuple of (processed_df, stats_dict)
        """
        stats = {
            'columns_checked': [],
            'violations': {},
        }
        
        rules = FINANCIAL_SANITY_RULES.get(source_name, {})
        
        for col, rule in rules.items():
            if col in df.columns:
                stats['columns_checked'].append(col)
                min_val = rule['min']
                
                # Check for violations
                violation_mask = df[col] < min_val
                violation_count = violation_mask.sum()
                
                if violation_count > 0:
                    stats['violations'][col] = {
                        'count': violation_count,
                        'description': rule['description'],
                    }
                    # Mark violations as NaN (do not replace with 0)
                    df.loc[violation_mask, col] = np.nan
                    logger.info(f"    {col}: Marked {violation_count} violations as NaN ({rule['description']})")
                else:
                    logger.info(f"    {col}: No violations found")
        
        return df, stats
    
    def _winsorize_numerical(self, df: pd.DataFrame, source_name: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Winsorize numerical variables (cap outliers at percentiles)
        
        Args:
            df: Dataframe
            source_name: Name of data source
            
        Returns:
            Tuple of (processed_df, stats_dict)
        """
        stats = {
            'columns_winsorized': [],
            'winsorization_details': {},
        }
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        lower_pct, upper_pct = self.winsorize_percentiles
        
        for col in numeric_cols:
            # Skip if column has too many NaN
            if df[col].isnull().sum() / len(df) > 0.5:
                continue
            
            # Calculate percentiles
            non_null_data = df[col].dropna()
            if len(non_null_data) == 0:
                continue
            
            q_lower = non_null_data.quantile(lower_pct)
            q_upper = non_null_data.quantile(upper_pct)
            
            if pd.notna(q_lower) and pd.notna(q_upper):
                # Count outliers
                outliers_lower = (df[col] < q_lower).sum()
                outliers_upper = (df[col] > q_upper).sum()
                total_outliers = outliers_lower + outliers_upper
                
                if total_outliers > 0:
                    # Winsorize
                    df[col] = df[col].clip(lower=q_lower, upper=q_upper)
                    stats['columns_winsorized'].append(col)
                    stats['winsorization_details'][col] = {
                        'lower_bound': q_lower,
                        'upper_bound': q_upper,
                        'outliers_capped': total_outliers,
                    }
        
        logger.info(f"    Winsorized {len(stats['columns_winsorized'])} columns")
        return df, stats
    
    def _log_transform_level_vars(self, df: pd.DataFrame, source_name: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Apply log transformation to Level variables
        
        Args:
            df: Dataframe
            source_name: Name of data source
            
        Returns:
            Tuple of (processed_df, stats_dict)
        """
        stats = {
            'columns_transformed': [],
            'columns_skipped': [],
            'transformation_details': {},
        }
        
        vars_to_log = LEVEL_VARIABLES_TO_LOG.get(source_name, [])
        
        for var_name in vars_to_log:
            if var_name not in df.columns:
                continue
            
            col_data = df[var_name]
            
            # Check if column has sufficient non-null values
            non_null_count = col_data.notna().sum()
            if non_null_count == 0:
                stats['columns_skipped'].append(var_name)
                continue
            
            # For variables that can be negative (like Operating Profit), skip or use abs
            if var_name in ['item14']:  # Operating Profit can be negative
                # Skip negative values or use Log(Abs(x) + 1) * sign(x)
                # For now, skip log transformation for negative values
                negative_count = (col_data < 0).sum()
                if negative_count > 0:
                    logger.info(f"    {var_name}: Skipping log transform (has {negative_count} negative values)")
                    stats['columns_skipped'].append(var_name)
                    continue
            
            # Apply log(x + 1) transformation
            log_col_name = f'log_{var_name}'
            df[log_col_name] = np.log1p(df[var_name].clip(lower=0))  # log1p(x) = log(1+x), handles 0 correctly
            
            stats['columns_transformed'].append(var_name)
            stats['transformation_details'][var_name] = {
                'new_column': log_col_name,
                'non_null_count': non_null_count,
            }
            
            logger.info(f"    {var_name} -> {log_col_name} (log(x+1) transformation)")
        
        logger.info(f"    Log-transformed {len(stats['columns_transformed'])} columns")
        if stats['columns_skipped']:
            logger.info(f"    Skipped {len(stats['columns_skipped'])} columns")
        
        return df, stats
    
    def get_preprocessing_report(self) -> Dict:
        """
        Get summary of preprocessing statistics
        
        Returns:
            Dictionary of preprocessing statistics
        """
        return self.preprocessing_stats


def preprocess_raw_data(data_dict: Dict[str, pd.DataFrame],
                       winsorize_percentiles: Tuple[float, float] = (0.01, 0.99),
                       log_transform: bool = True,
                       sanity_check: bool = True) -> Tuple[Dict[str, pd.DataFrame], RawDataPreprocessor]:
    """
    Convenience function to preprocess all raw data sources
    
    Args:
        data_dict: Dictionary of raw dataframes
        winsorize_percentiles: Percentiles for winsorization
        log_transform: Whether to apply log transformation
        sanity_check: Whether to perform sanity checks
        
    Returns:
        Tuple of (preprocessed_data_dict, preprocessor)
    """
    preprocessor = RawDataPreprocessor(
        winsorize_percentiles=winsorize_percentiles,
        log_transform=log_transform,
        sanity_check=sanity_check
    )
    
    preprocessed_dict = preprocessor.preprocess_all(data_dict)
    
    return preprocessed_dict, preprocessor

