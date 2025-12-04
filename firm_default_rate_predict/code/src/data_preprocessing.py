"""
Data preprocessing module for Corporate Loan Default Rate Prediction

This module provides comprehensive data cleaning and preprocessing:
1. Abnormal column detection (completely empty, too many missing values)
2. Outlier treatment (winsorization at 1st and 99th percentiles)
3. Duplicate detection and handling
4. Comprehensive preprocessing report generation
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import src.config as config

logger = logging.getLogger(__name__)


def _load_feature_type_mapping() -> Dict[str, str]:
    """
    Load feature metadata and create mapping from actual feature names to feature_type.
    
    Returns:
        dict: Mapping from feature column name to feature_type ('N', 'C', or 'O')
    """
    try:
        metadata_path = config.BASE_DIR / 'transferrable_data' / 'features_metadata.csv'
        if not metadata_path.exists():
            logger.warning(f"Features metadata not found at {metadata_path}. "
                          "Will use default behavior (winsorize all numeric columns).")
            return {}
        
        metadata_df = pd.read_csv(metadata_path, encoding='utf-8')
        
        if 'feature_type' not in metadata_df.columns:
            logger.warning("feature_type column not found in metadata. "
                          "Will use default behavior (winsorize all numeric columns).")
            return {}
        
        # Create mapping from feature_id to feature_type
        feature_id_to_type = dict(zip(metadata_df['feature_id'], metadata_df['feature_type']))
        
        # Create mapping from actual feature names to feature_type
        # This mapping is based on the feature name patterns used in feature_engineering.py
        feature_name_mapping = {
            # Liquidity Ratios
            'current_ratio': 'LR_01', 'quick_ratio': 'LR_02', 'cash_ratio': 'LR_03',
            'wc_to_ta': 'LR_04', 'cash_to_ta': 'LR_05', 'quick_assets_to_ta': 'LR_06',
            'current_assets_to_ta': 'LR_07', 'cash_to_debt': 'LR_09',
            
            # Leverage/Solvency Ratios
            'debt_to_assets': 'LS_01', 'equity_multiplier': 'LS_02', 'lt_debt_ratio': 'LS_03',
            'interest_coverage': 'LS_04', 'cl_to_tl': 'LS_05', 'current_liabilities_to_ta': 'LS_06',
            'current_liabilities_to_ca': 'LS_07', 'negative_equity': 'LS_08',
            'equity_to_liabilities': 'LS_09', 'loan_amount_to_ta': 'LS_10',
            'interest_bearing_debt_ratio': 'LS_12', 'proposed_leverage_ratio': 'LS_13',
            'leverage_change': 'LS_14', 'new_loan_interest': 'LS_15',
            'total_interest_expense': 'LS_16', 'interest_coverage_capacity': 'LS_17',
            
            # Profitability Ratios
            'roa': 'PR_01', 'roe': 'PR_02', 'operating_margin': 'PR_03',
            'net_margin': 'PR_04', 're_to_ta': 'PR_05', 'ebit_to_ta': 'PR_06',
            'net_income_to_debt': 'PR_07', 'operating_profit_to_equity': 'PR_09',
            
            # Cash Flow Ratios
            'ocf_to_debt': 'CF_01', 'ocf_to_revenue': 'CF_02', 'fcf_to_ta': 'CF_03',
            'cash_quality': 'CF_04', 'ocf_to_ta': 'CF_05', 'ocf_to_equity': 'CF_06',
            
            # Operating Efficiency Ratios
            'asset_turnover': 'OE_01', 'ar_turnover': 'OE_02', 'inventory_turnover': 'OE_03',
            'cash_to_sales': 'OE_04', 'ar_to_sales': 'OE_05', 'inventory_to_sales': 'OE_06',
            'quick_assets_to_sales': 'OE_07', 'current_assets_to_sales': 'OE_08',
            'working_capital_to_sales': 'OE_09', 'net_worth_to_sales': 'OE_10',
            
            # Credit Scoring Models
            'altman_zscore': 'CS_01', 'ohlson_oscore': 'CS_02',
            
            # Firm-specific Features
            'firm_age': 'FS_01', 'entlevel': 'FS_02', 'techlevel': 'FS_03',
            'manlevel': 'FS_04', 'marketort': 'FS_05', 'industry': 'FS_06',
            'ceo_age': 'FS_07', 'ceo_edu': 'FS_08', 'cfo_age': 'FS_09',
            'cfo_edu': 'FS_10', 'busiscale': 'FS_11', 'economytyp': 'FS_12',
            
            # Loan Contract Features
            'loan_amount': 'LC_01', 'loan_term_days': 'LC_02', 'repayway': 'LC_03',
            'guarform': 'LC_04', 'guarway': 'LC_05', 'loantyp1': 'LC_06',
            'loantyp2': 'LC_07', 'loan_interest_rate': 'LC_08', 'annual_interest_expense': 'LC_09',
            
            # Bank Relationship Features
            'deposit_mean': 'BR_01', 'deposit_std': 'BR_02', 'deposit_max': 'BR_03',
            'deposit_total': 'BR_04', 'draw_total': 'BR_05', 'transaction_count': 'BR_06',
            'deposit_volatility': 'BR_07', 'net_deposit': 'BR_08',
            
            # Time-Series Features
            'item33_yoy_change': 'TS_01', 'item33_yoy_diff': 'TS_02',
            'item57_yoy_change': 'TS_03', 'item57_yoy_diff': 'TS_04',
            'item59_yoy_change': 'TS_05', 'item59_yoy_diff': 'TS_06',
            'item1_yoy_change': 'TS_07', 'item1_yoy_diff': 'TS_08',
            'item34_yoy_change': 'TS_09', 'item34_yoy_diff': 'TS_10',
            'item3_yoy_change': 'TS_11', 'item3_yoy_diff': 'TS_12',
            'item22_yoy_change': 'TS_13', 'item22_yoy_diff': 'TS_14',
            'item33_rolling_mean': 'TS_15', 'item33_rolling_std': 'TS_16',
            'two_year_negative_income': 'TS_17', 'net_income_change_index': 'TS_18',
            'sales_profit_margin_change': 'TS_19', 'ar_turnover_change': 'TS_20',
        }
        
        # Create final mapping: feature_name -> feature_type
        name_to_type = {}
        for feature_name, feature_id in feature_name_mapping.items():
            if feature_id in feature_id_to_type:
                name_to_type[feature_name] = feature_id_to_type[feature_id]
        
        logger.info(f"Loaded feature type mapping for {len(name_to_type)} features from metadata")
        return name_to_type
        
    except Exception as e:
        logger.warning(f"Error loading feature type mapping: {e}. "
                      "Will use default behavior (winsorize all numeric columns).")
        return {}


class DataPreprocessor:
    """
    Comprehensive data preprocessing class
    """
    
    def __init__(self, 
                 missing_threshold: float = 0.5,
                 winsorize_percentiles: Tuple[float, float] = (0.01, 0.99),
                 winsorize_suffix: str = '_winsorized',
                 duplicate_action: str = 'report'):
        """
        Initialize data preprocessor
        
        Args:
            missing_threshold: Threshold for removing columns with too many missing values (0-1)
            winsorize_percentiles: Percentiles for winsorization (lower, upper)
            winsorize_suffix: Suffix to add to winsorized column names
            duplicate_action: Action for duplicates ('report', 'drop', 'keep')
        """
        self.missing_threshold = missing_threshold
        self.winsorize_percentiles = winsorize_percentiles
        self.winsorize_suffix = winsorize_suffix
        self.duplicate_action = duplicate_action
        self.preprocessing_report = {}
        
    def preprocess(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Main preprocessing pipeline
        
        Args:
            X: Feature dataframe
            y: Optional target series (will be aligned with X after preprocessing)
            
        Returns:
            tuple: (processed_X, processed_y)
        """
        logger.info("=" * 80)
        logger.info("DATA PREPROCESSING PIPELINE")
        logger.info("=" * 80)
        
        original_cols = list(X.columns)
        original_set = set(original_cols)
        X_processed = X.copy()
        y_processed = y.copy() if y is not None else None
        
        # Step 1: Check for abnormal columns
        logger.info("\n[Step 1] Checking for abnormal columns...")
        abnormal_cols = self._detect_abnormal_columns(X_processed)
        self.preprocessing_report['abnormal_columns'] = abnormal_cols
        
        # Step 2: Remove abnormal columns
        if abnormal_cols['completely_empty'] or abnormal_cols['too_many_missing']:
            cols_to_remove = abnormal_cols['completely_empty'] + abnormal_cols['too_many_missing']
            logger.info(f"Removing {len(cols_to_remove)} abnormal columns")
            X_processed = X_processed.drop(columns=cols_to_remove)
        
        # Step 3: Handle infinite values
        logger.info("\n[Step 2] Handling infinite values...")
        inf_stats = self._handle_infinite_values(X_processed)
        self.preprocessing_report['infinite_values'] = inf_stats
        
        # Step 4: Winsorize outliers
        logger.info("\n[Step 3] Winsorizing outliers...")
        winsorize_stats = self._winsorize_outliers(X_processed)
        self.preprocessing_report['winsorization'] = winsorize_stats
        
        # Step 5: Check for duplicates
        logger.info("\n[Step 4] Checking for duplicates...")
        duplicate_stats = self._check_duplicates(X_processed, y_processed)
        self.preprocessing_report['duplicates'] = duplicate_stats
        
        # Step 6: Generate summary statistics
        logger.info("\n[Step 5] Generating summary statistics...")
        summary_stats = self._generate_summary_statistics(X_processed)
        self.preprocessing_report['summary_statistics'] = summary_stats
        
        logger.info("\n" + "=" * 80)
        logger.info("DATA PREPROCESSING COMPLETED")
        logger.info("=" * 80)
        final_cols = list(X_processed.columns)
        final_set = set(final_cols)
        removed_cols = original_set - final_set
        added_cols = final_set - original_set
        logger.info(f"Original shape: {X.shape}")
        logger.info(f"Processed shape: {X_processed.shape}")
        logger.info(f"Columns removed: {len(removed_cols)}")
        logger.info(f"Columns added: {len(added_cols)}")
        
        return X_processed, y_processed
    
    def check_data_availability(self, data_dict: Dict, target_df: pd.DataFrame) -> pd.DataFrame:
        """
        Check data availability for each loan contract (OPTIMIZED VERSION)
        
        For each loan contract, count how many records exist BEFORE the loan application date:
        - Balance sheet records
        - Cash flow records
        - Profit & loss records
        - Deposit/withdraw records
        - Previous loan contract records
        
        This optimized version uses vectorized operations and pre-indexing for scalability.
        
        Args:
            data_dict: Dictionary containing all data sources
                - 'balsheet': Balance sheet data
                - 'cashflow': Cash flow data
                - 'profit': Profit & loss data
                - 'deposit': Deposit transaction data
                - 'cont_firm': Loan contract data
            target_df: DataFrame with loan contracts (must have 'clicode', 'begindate', 'contno')
            
        Returns:
            DataFrame: Availability statistics for each loan contract
        """
        logger.info("=" * 80)
        logger.info("DATA AVAILABILITY CHECK (OPTIMIZED)")
        logger.info("=" * 80)
        logger.info("Preprocessing data sources for efficient lookup...")
        
        # Prepare target dataframe
        target = target_df.copy()
        if 'begindate' not in target.columns:
            logger.error("target_df must contain 'begindate' column")
            return pd.DataFrame()
        
        # Convert begindate to datetime and clicode to string (once)
        target['begindate'] = pd.to_datetime(target['begindate'], format='%Y%m%d', errors='coerce')
        target['clicode'] = target['clicode'].astype(str)
        target['contno'] = target.get('contno', target.index.astype(str))
        
        # Filter out invalid dates
        valid_target = target[target['begindate'].notna()].copy()
        logger.info(f"Processing {len(valid_target)} loan contracts (skipped {len(target) - len(valid_target)} with invalid dates)")
        
        # Pre-process and index all data sources by clicode (OPTIMIZATION: do this once)
        logger.info("Indexing data sources by client code...")
        
        # Helper function to prepare and index a data source
        def prepare_data_source(df, date_col='repdate', client_col='clicode'):
            """Prepare data source: convert types, filter valid dates, group by client"""
            if df is None or len(df) == 0:
                return None
            
            df_prep = df.copy()
            df_prep[client_col] = df_prep[client_col].astype(str)
            
            if date_col in df_prep.columns:
                df_prep[date_col] = pd.to_datetime(df_prep[date_col], format='%Y%m%d', errors='coerce')
                # Filter valid dates and group by client
                df_prep = df_prep[df_prep[date_col].notna()].copy()
                # Sort by date for efficient lookup
                df_prep = df_prep.sort_values([client_col, date_col])
                # Group by client for fast lookup
                grouped = df_prep.groupby(client_col)[date_col].apply(list).to_dict()
                return grouped
            else:
                # No date column: just count records per client
                client_counts = df_prep[client_col].value_counts().to_dict()
                return client_counts
        
        # Prepare all data sources (OPTIMIZATION: batch processing)
        balsheet_index = prepare_data_source(data_dict.get('balsheet'), 'repdate', 'clicode') if 'balsheet' in data_dict else None
        cashflow_index = prepare_data_source(data_dict.get('cashflow'), 'repdate', 'clicode') if 'cashflow' in data_dict else None
        profit_index = prepare_data_source(data_dict.get('profit'), 'repdate', 'clicode') if 'profit' in data_dict else None
        
        # Handle deposit (may have different date column name)
        deposit_df = data_dict.get('deposit')
        deposit_index = None
        deposit_has_dates = False
        if deposit_df is not None and len(deposit_df) > 0:
            date_cols = [col for col in deposit_df.columns if 'date' in col.lower()]
            if date_cols:
                deposit_index = prepare_data_source(deposit_df, date_cols[0], 'clicode')
                deposit_has_dates = True
            else:
                # No date column: count all records per client
                deposit_df_prep = deposit_df.copy()
                deposit_df_prep['clicode'] = deposit_df_prep['clicode'].astype(str)
                deposit_index = deposit_df_prep['clicode'].value_counts().to_dict()
                deposit_has_dates = False
        
        # Handle previous loans (need to exclude current loan)
        cont_firm_df = data_dict.get('cont_firm')
        previous_loans_index = None
        if cont_firm_df is not None and 'begindate' in cont_firm_df.columns:
            cont_firm_prep = cont_firm_df.copy()
            cont_firm_prep['clicode'] = cont_firm_prep['clicode'].astype(str)
            cont_firm_prep['begindate'] = pd.to_datetime(cont_firm_prep['begindate'], format='%Y%m%d', errors='coerce')
            cont_firm_prep = cont_firm_prep[cont_firm_prep['begindate'].notna()].copy()
            cont_firm_prep = cont_firm_prep.sort_values(['clicode', 'begindate'])
            # Group by client: store list of (begindate, contno) tuples
            if 'contno' in cont_firm_prep.columns:
                previous_loans_index = cont_firm_prep.groupby('clicode').apply(
                    lambda x: list(zip(x['begindate'], x['contno']))
                ).to_dict()
            else:
                previous_loans_index = cont_firm_prep.groupby('clicode')['begindate'].apply(list).to_dict()
        
        logger.info("Data sources indexed. Computing availability statistics...")
        
        # Vectorized counting function
        def count_records_before_date(date_list, cutoff_date):
            """Count records before cutoff_date using binary search (efficient for sorted lists)"""
            if date_list is None or len(date_list) == 0:
                return 0
            # Since list is sorted, use bisect for O(log n) search
            import bisect
            return bisect.bisect_left(date_list, cutoff_date)
        
        # Process all loans using vectorized operations (OPTIMIZATION: batch processing)
        def get_stats_for_loan(row):
            """Get availability stats for a single loan"""
            clicode = str(row['clicode'])
            loan_date = row['begindate']
            contno = row.get('contno', '')
            
            stats = {
                'contno': contno,
                'clicode': clicode,
                'loan_date': loan_date,
                'balsheet_records': 0,
                'cashflow_records': 0,
                'profit_records': 0,
                'deposit_records': 0,
                'previous_loans': 0
            }
            
            # Count balance sheet records
            if balsheet_index and clicode in balsheet_index:
                stats['balsheet_records'] = count_records_before_date(balsheet_index[clicode], loan_date)
            
            # Count cash flow records
            if cashflow_index and clicode in cashflow_index:
                stats['cashflow_records'] = count_records_before_date(cashflow_index[clicode], loan_date)
            
            # Count profit & loss records
            if profit_index and clicode in profit_index:
                stats['profit_records'] = count_records_before_date(profit_index[clicode], loan_date)
            
            # Count deposit records
            if deposit_index and clicode in deposit_index:
                if deposit_has_dates:
                    # Has dates: count before loan date
                    stats['deposit_records'] = count_records_before_date(deposit_index[clicode], loan_date)
                else:
                    # No dates: use total count
                    stats['deposit_records'] = deposit_index[clicode]
            
            # Count previous loans (exclude current loan)
            if previous_loans_index and clicode in previous_loans_index:
                loan_list = previous_loans_index[clicode]
                if len(loan_list) > 0 and isinstance(loan_list[0], tuple):
                    # Has contno: filter out current loan
                    previous = [(d, c) for d, c in loan_list if d < loan_date and c != contno]
                    stats['previous_loans'] = len(previous)
                elif len(loan_list) > 0:
                    # No contno: just count dates before loan
                    stats['previous_loans'] = count_records_before_date(loan_list, loan_date)
            
            return stats
        
        # Apply function to all loans (OPTIMIZATION: use apply instead of iterrows)
        logger.info("Computing availability for all loan contracts...")
        # Use progress indicator for large datasets
        if len(valid_target) > 1000:
            logger.info(f"Processing {len(valid_target)} loans (this may take a moment)...")
        
        # Apply with progress tracking for large datasets
        availability_stats = []
        batch_size = 1000
        for i in range(0, len(valid_target), batch_size):
            batch = valid_target.iloc[i:i+batch_size]
            batch_stats = batch.apply(get_stats_for_loan, axis=1).tolist()
            availability_stats.extend(batch_stats)
            if len(valid_target) > 1000 and (i + batch_size) % 5000 == 0:
                logger.info(f"  Processed {min(i + batch_size, len(valid_target))} / {len(valid_target)} loans...")
        
        # Convert to DataFrame
        availability_df = pd.DataFrame(availability_stats)
        logger.info(f"Completed availability check for {len(availability_df)} loan contracts")
        
        # Calculate summary statistics
        logger.info("\nData Availability Summary:")
        logger.info(f"  Total loan contracts analyzed: {len(availability_df)}")
        logger.info(f"\n  Records per loan contract (mean):")
        logger.info(f"    Balance sheet: {availability_df['balsheet_records'].mean():.1f}")
        logger.info(f"    Cash flow: {availability_df['cashflow_records'].mean():.1f}")
        logger.info(f"    Profit & loss: {availability_df['profit_records'].mean():.1f}")
        logger.info(f"    Deposit/withdraw: {availability_df['deposit_records'].mean():.1f}")
        logger.info(f"    Previous loans: {availability_df['previous_loans'].mean():.1f}")
        
        logger.info(f"\n  Loans with zero records:")
        logger.info(f"    Balance sheet: {(availability_df['balsheet_records'] == 0).sum()} ({(availability_df['balsheet_records'] == 0).mean():.1%})")
        logger.info(f"    Cash flow: {(availability_df['cashflow_records'] == 0).sum()} ({(availability_df['cashflow_records'] == 0).mean():.1%})")
        logger.info(f"    Profit & loss: {(availability_df['profit_records'] == 0).sum()} ({(availability_df['profit_records'] == 0).mean():.1%})")
        logger.info(f"    Deposit/withdraw: {(availability_df['deposit_records'] == 0).sum()} ({(availability_df['deposit_records'] == 0).mean():.1%})")
        logger.info(f"    Previous loans: {(availability_df['previous_loans'] == 0).sum()} ({(availability_df['previous_loans'] == 0).mean():.1%})")
        
        logger.info(f"\n  Loans with sufficient records (>=2):")
        logger.info(f"    Balance sheet: {(availability_df['balsheet_records'] >= 2).sum()} ({(availability_df['balsheet_records'] >= 2).mean():.1%})")
        logger.info(f"    Cash flow: {(availability_df['cashflow_records'] >= 2).sum()} ({(availability_df['cashflow_records'] >= 2).mean():.1%})")
        logger.info(f"    Profit & loss: {(availability_df['profit_records'] >= 2).sum()} ({(availability_df['profit_records'] >= 2).mean():.1%})")
        
        # Store in preprocessing report
        self.preprocessing_report['data_availability'] = {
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
        
        return availability_df
    
    def _detect_abnormal_columns(self, X: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Detect abnormal columns (completely empty or too many missing values)
        
        Returns:
            dict: Dictionary with lists of abnormal columns
        """
        abnormal_cols = {
            'completely_empty': [],
            'too_many_missing': []
        }
        
        for col in X.columns:
            missing_pct = X[col].isnull().sum() / len(X)
            
            # Completely empty
            if missing_pct == 1.0:
                abnormal_cols['completely_empty'].append(col)
                logger.warning(f"  Column '{col}': Completely empty (100% missing)")
            
            # Too many missing values
            elif missing_pct > self.missing_threshold:
                abnormal_cols['too_many_missing'].append(col)
                logger.warning(f"  Column '{col}': {missing_pct:.1%} missing (threshold: {self.missing_threshold:.1%})")
        
        logger.info(f"Found {len(abnormal_cols['completely_empty'])} completely empty columns")
        logger.info(f"Found {len(abnormal_cols['too_many_missing'])} columns with >{self.missing_threshold:.1%} missing")
        
        return abnormal_cols
    
    def _handle_infinite_values(self, X: pd.DataFrame) -> Dict:
        """
        Handle infinite values by replacing with NaN
        
        Returns:
            dict: Statistics about infinite values
        """
        stats = {
            'columns_with_inf': [],
            'total_inf_count': 0,
            'inf_by_column': {}
        }
        
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            inf_count = np.isinf(X[col]).sum()
            if inf_count > 0:
                stats['columns_with_inf'].append(col)
                stats['inf_by_column'][col] = {
                    'count': int(inf_count),
                    'pct': inf_count / len(X)
                }
                stats['total_inf_count'] += inf_count
                
                # Replace infinite with NaN
                X[col] = X[col].replace([np.inf, -np.inf], np.nan)
                logger.info(f"  Column '{col}': Replaced {inf_count} infinite values with NaN")
        
        logger.info(f"Total infinite values handled: {stats['total_inf_count']}")
        
        return stats
    
    def _winsorize_outliers(self, X: pd.DataFrame) -> Dict:
        """
        Winsorize outliers at specified percentiles
        
        Note: This method modifies X in-place by adding winsorized columns
        Only winsorizes numerical features (feature_type='N') based on metadata
        
        Returns:
            dict: Statistics about winsorization
        """
        stats = {
            'columns_winsorized': [],
            'columns_skipped_categorical': [],
            'winsorization_details': {}
        }
        
        # Load feature type mapping from metadata
        feature_type_mapping = _load_feature_type_mapping()
        
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        lower_pct, upper_pct = self.winsorize_percentiles
        
        skipped_categorical = []
        
        for col in numeric_cols:
            # Skip if column has too many NaN
            if X[col].isnull().sum() / len(X) > 0.5:
                continue
            
            # Skip if column already has winsorize suffix (avoid double winsorization)
            if self.winsorize_suffix in col:
                continue
            
            # Check feature type from metadata
            # Remove winsorized suffix if present for lookup
            base_col_name = col.replace(self.winsorize_suffix, '')
            
            # Check if this feature is categorical or other (should NOT be winsorized)
            if base_col_name in feature_type_mapping:
                feature_type = feature_type_mapping[base_col_name]
                if feature_type != 'N':
                    skipped_categorical.append(col)
                    stats['columns_skipped_categorical'].append(col)
                    logger.debug(f"  Skipping categorical/other column '{col}' (feature_type='{feature_type}') from winsorization")
                    continue
            
            # If not in metadata, check column name patterns for categorical indicators
            # This is a fallback for features not in metadata
            categorical_patterns = [
                '_edu',  # Education levels (ceo_edu, cfo_edu)
                'level',  # Any level indicator (entlevel, techlevel, manlevel)
                'way',  # Ways/methods (repayway, guarway)
                'form',  # Forms (guarform)
                'typ',  # Types (loantyp1, loantyp2, economytyp)
                'kind',  # Kinds (indkind)
                'scale',  # Scales (busiscale)
                'ort',  # Orientations (marketort)
                'industry',  # Industry codes
                'negative_equity',  # Binary indicator
                'two_year_negative_income',  # Binary indicator
            ]
            
            # Check if column name suggests categorical
            is_categorical_by_name = any(pattern in base_col_name.lower() for pattern in categorical_patterns)
            
            if is_categorical_by_name and base_col_name not in feature_type_mapping:
                # Additional check: if has very few unique values, likely categorical
                n_unique = X[col].nunique()
                n_non_null = X[col].notna().sum()
                
                if n_unique <= 10 and n_non_null > 0:
                    skipped_categorical.append(col)
                    stats['columns_skipped_categorical'].append(col)
                    logger.debug(f"  Skipping likely categorical column '{col}' (unique values: {n_unique}) from winsorization")
                    continue
            
            # Calculate percentiles
            q_lower = X[col].quantile(lower_pct)
            q_upper = X[col].quantile(upper_pct)
            
            if pd.isna(q_lower) or pd.isna(q_upper):
                continue
            
            # Count outliers before winsorization
            outliers_lower = (X[col] < q_lower).sum()
            outliers_upper = (X[col] > q_upper).sum()
            total_outliers = outliers_lower + outliers_upper
            
            if total_outliers > 0:
                # Create winsorized column with suffix
                winsorized_col_name = col + self.winsorize_suffix
                X[winsorized_col_name] = X[col].clip(lower=q_lower, upper=q_upper)
                
                stats['columns_winsorized'].append(col)
                stats['winsorization_details'][col] = {
                    'original_col': col,
                    'winsorized_col': winsorized_col_name,
                    'lower_bound': float(q_lower),
                    'upper_bound': float(q_upper),
                    'outliers_lower': int(outliers_lower),
                    'outliers_upper': int(outliers_upper),
                    'total_outliers': int(total_outliers),
                    'outlier_pct': total_outliers / len(X)
                }
                
                logger.info(f"  Column '{col}': Winsorized {total_outliers} outliers "
                          f"({total_outliers/len(X):.1%}) -> '{winsorized_col_name}'")
        
        logger.info(f"Winsorized {len(stats['columns_winsorized'])} numerical columns")
        if skipped_categorical:
            logger.info(f"Skipped {len(skipped_categorical)} categorical/other columns from winsorization")
        
        return stats
    
    def _check_duplicates(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Dict:
        """
        Check for duplicate rows
        
        Returns:
            dict: Statistics about duplicates
        """
        stats = {
            'total_duplicates': 0,
            'duplicate_indices': [],
            'duplicate_with_target': None
        }
        
        id_columns = {'contno', 'clicode', 'default', 'loan_id', 'client_id', 'target'}
        drop_cols = [col for col in id_columns if col in X.columns]
        feature_only = X.drop(columns=drop_cols, errors='ignore')
        if feature_only.shape[1] == 0:
            logger.info("No feature columns available for duplicate check; skipping.")
            return stats
        
        # Check duplicates in X (feature columns only)
        duplicates = feature_only.duplicated(keep=False)
        duplicate_count = duplicates.sum()
        stats['total_duplicates'] = int(duplicate_count)
        stats['duplicate_indices'] = feature_only[duplicates].index.tolist()
        
        if duplicate_count > 0:
            logger.info(
                "Found %d duplicate feature rows (identifier columns excluded; contno uniqueness is enforced upstream)",
                duplicate_count
            )
            
            # If target is provided, check duplicates with same target
            if y is not None:
                Xy = pd.concat([feature_only, y.rename('target')], axis=1)
                duplicates_with_target = Xy.duplicated(keep=False)
                duplicate_with_target_count = duplicates_with_target.sum()
                stats['duplicate_with_target'] = {
                    'count': int(duplicate_with_target_count),
                    'indices': Xy[duplicates_with_target].index.tolist()
                }
                logger.info(f"  Duplicates with same target: {duplicate_with_target_count}")
            
            # Handle duplicates based on action
            if self.duplicate_action == 'drop':
                X = X.drop_duplicates(keep='first')
                if y is not None:
                    y = y.loc[X.index]
                logger.info(f"  Dropped {duplicate_count - len(X)} duplicate rows")
        else:
            logger.info("No duplicate rows found")
        
        return stats
    
    def _generate_summary_statistics(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Generate comprehensive summary statistics for each column
        
        Returns:
            DataFrame: Summary statistics
        """
        summary_list = []
        
        for col in X.columns:
            col_data = X[col]
            
            stats = {
                'column': col,
                'dtype': str(col_data.dtype),
                'total_count': len(col_data),
                'non_null_count': col_data.notna().sum(),
                'null_count': col_data.isnull().sum(),
                'null_pct': col_data.isnull().sum() / len(col_data),
                'unique_count': col_data.nunique(),
                'duplicate_count': col_data.duplicated().sum()
            }
            
            # Numeric statistics
            if pd.api.types.is_numeric_dtype(col_data):
                non_null_data = col_data.dropna()
                if len(non_null_data) > 0:
                    stats.update({
                        'mean': non_null_data.mean(),
                        'median': non_null_data.median(),
                        'std': non_null_data.std(),
                        'min': non_null_data.min(),
                        'max': non_null_data.max(),
                        'q25': non_null_data.quantile(0.25),
                        'q75': non_null_data.quantile(0.75),
                        'q01': non_null_data.quantile(0.01),
                        'q99': non_null_data.quantile(0.99),
                        'infinite_count': np.isinf(non_null_data).sum() if len(non_null_data) > 0 else 0,
                        'zero_count': (non_null_data == 0).sum(),
                        'negative_count': (non_null_data < 0).sum()
                    })
                else:
                    stats.update({
                        'mean': np.nan, 'median': np.nan, 'std': np.nan,
                        'min': np.nan, 'max': np.nan, 'q25': np.nan, 'q75': np.nan,
                        'q01': np.nan, 'q99': np.nan, 'infinite_count': 0,
                        'zero_count': 0, 'negative_count': 0
                    })
            else:
                # Categorical statistics
                stats.update({
                    'most_frequent': col_data.mode().iloc[0] if len(col_data.mode()) > 0 else None,
                    'most_frequent_count': col_data.value_counts().iloc[0] if len(col_data.value_counts()) > 0 else 0
                })
            
            summary_list.append(stats)
        
        summary_df = pd.DataFrame(summary_list)
        logger.info(f"Generated summary statistics for {len(summary_df)} columns")
        
        return summary_df
    
    def generate_report(self, output_path: Optional[Path] = None) -> str:
        """
        Generate comprehensive preprocessing report
        
        Args:
            output_path: Optional path to save report
            
        Returns:
            str: Report text
        """
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("DATA PREPROCESSING REPORT")
        report_lines.append("=" * 80)
        
        # Abnormal columns
        if 'abnormal_columns' in self.preprocessing_report:
            abnormal = self.preprocessing_report['abnormal_columns']
            report_lines.append("\n1. ABNORMAL COLUMNS:")
            report_lines.append("-" * 80)
            report_lines.append(f"Completely empty columns: {len(abnormal['completely_empty'])}")
            if abnormal['completely_empty']:
                # Categorize empty columns by reason
                loan_interest_features = ['loan_interest_rate', 'annual_interest_expense', 
                                         'new_loan_interest', 'total_interest_expense', 'interest_coverage_capacity']
                age_features = ['ceo_age', 'cfo_age']
                
                loan_interest_empty = [col for col in abnormal['completely_empty'] if col in loan_interest_features]
                age_empty = [col for col in abnormal['completely_empty'] if col in age_features]
                other_empty = [col for col in abnormal['completely_empty'] 
                              if col not in loan_interest_features + age_features]
                
                if loan_interest_empty:
                    report_lines.append(f"\n  Loan Interest Features (empty because 'baserate'/'floatrange' columns missing in subsample):")
                    for col in loan_interest_empty:
                        report_lines.append(f"  - {col}")
                    report_lines.append("  Note: These features require 'baserate' and 'floatrange' columns from cont_firm.csv.")
                    report_lines.append("  In the full sample, these columns exist and features will be populated.")
                
                if age_empty:
                    report_lines.append(f"\n  Age Features (empty - checking data format):")
                    for col in age_empty:
                        report_lines.append(f"  - {col}")
                    report_lines.append("  Note: These features are calculated from 'birthday_ceo'/'birthday_cfo' in firm_info.csv.")
                    report_lines.append("  Please check if birthday columns exist and have valid date format.")
                
                if other_empty:
                    report_lines.append(f"\n  Other Empty Columns:")
                    for col in other_empty:
                        report_lines.append(f"  - {col}")
            
            report_lines.append(f"\nColumns with >{self.missing_threshold:.1%} missing: {len(abnormal['too_many_missing'])}")
            if abnormal['too_many_missing']:
                for col in abnormal['too_many_missing'][:20]:  # Show first 20
                    report_lines.append(f"  - {col}")
                if len(abnormal['too_many_missing']) > 20:
                    report_lines.append(f"  ... and {len(abnormal['too_many_missing']) - 20} more")
        
        # Infinite values
        if 'infinite_values' in self.preprocessing_report:
            inf_stats = self.preprocessing_report['infinite_values']
            report_lines.append("\n2. INFINITE VALUES:")
            report_lines.append("-" * 80)
            report_lines.append(f"Total infinite values: {inf_stats['total_inf_count']}")
            report_lines.append(f"Columns with infinite values: {len(inf_stats['columns_with_inf'])}")
            if inf_stats['columns_with_inf']:
                for col in inf_stats['columns_with_inf'][:10]:
                    detail = inf_stats['inf_by_column'][col]
                    report_lines.append(f"  - {col}: {detail['count']} ({detail['pct']:.1%})")
        
        # Winsorization
        if 'winsorization' in self.preprocessing_report:
            winsorize = self.preprocessing_report['winsorization']
            report_lines.append("\n3. WINSORIZATION:")
            report_lines.append("-" * 80)
            report_lines.append(f"Columns winsorized: {len(winsorize['columns_winsorized'])}")
            if winsorize['columns_winsorized']:
                for col in winsorize['columns_winsorized'][:10]:
                    detail = winsorize['winsorization_details'][col]
                    report_lines.append(f"  - {col} -> {detail['winsorized_col']}")
                    report_lines.append(f"    Bounds: [{detail['lower_bound']:.4e}, {detail['upper_bound']:.4e}]")
                    report_lines.append(f"    Outliers: {detail['total_outliers']} ({detail['outlier_pct']:.1%})")
            
            # Report skipped categorical columns
            if 'columns_skipped_categorical' in winsorize and winsorize['columns_skipped_categorical']:
                report_lines.append(f"\nCategorical/Other columns skipped from winsorization: {len(winsorize['columns_skipped_categorical'])}")
                report_lines.append("  (These are categorical/ordinal features (feature_type='C' or 'O') that should not be winsorized)")
                for col in winsorize['columns_skipped_categorical'][:20]:
                    report_lines.append(f"  - {col}")
                if len(winsorize['columns_skipped_categorical']) > 20:
                    report_lines.append(f"  ... and {len(winsorize['columns_skipped_categorical']) - 20} more")
        
        # Duplicates
        if 'duplicates' in self.preprocessing_report:
            dup_stats = self.preprocessing_report['duplicates']
            report_lines.append("\n4. DUPLICATES:")
            report_lines.append("-" * 80)
            report_lines.append(f"Total duplicate rows: {dup_stats['total_duplicates']}")
            if dup_stats['duplicate_with_target']:
                report_lines.append(f"Duplicates with same target: {dup_stats['duplicate_with_target']['count']}")
        
        # Summary statistics
        if 'summary_statistics' in self.preprocessing_report:
            summary_df = self.preprocessing_report['summary_statistics']
            report_lines.append("\n5. SUMMARY STATISTICS BY COLUMN:")
            report_lines.append("-" * 80)
            report_lines.append(f"\nTotal columns: {len(summary_df)}")
            report_lines.append("\nColumns with missing values:")
            missing_cols = summary_df[summary_df['null_count'] > 0].sort_values('null_pct', ascending=False)
            for _, row in missing_cols.head(20).iterrows():
                report_lines.append(f"  - {row['column']}: {row['null_count']} ({row['null_pct']:.1%}) missing")
            
            report_lines.append("\nNumeric columns summary:")
            numeric_summary = summary_df[pd.api.types.is_numeric_dtype(summary_df['dtype']) | 
                                         (summary_df['dtype'] == 'float64') | 
                                         (summary_df['dtype'] == 'int64')]
            if len(numeric_summary) > 0:
                report_lines.append(f"  Total numeric columns: {len(numeric_summary)}")
                report_lines.append(f"  Columns with outliers (extreme values): "
                                  f"{len(numeric_summary[(numeric_summary['q99'] - numeric_summary['q01']) > 0])}")
        
        # Data availability
        if 'data_availability' in self.preprocessing_report:
            avail = self.preprocessing_report['data_availability']
            report_lines.append("\n6. DATA AVAILABILITY CHECK:")
            report_lines.append("-" * 80)
            summary = avail['summary']
            report_lines.append(f"\nTotal loan contracts analyzed: {summary['total_loans']}")
            report_lines.append(f"\nMean records per loan contract:")
            report_lines.append(f"  Balance sheet: {summary['mean_balsheet']:.1f}")
            report_lines.append(f"  Cash flow: {summary['mean_cashflow']:.1f}")
            report_lines.append(f"  Profit & loss: {summary['mean_profit']:.1f}")
            report_lines.append(f"  Deposit/withdraw: {summary['mean_deposit']:.1f}")
            report_lines.append(f"  Previous loans: {summary['mean_previous_loans']:.1f}")
            
            report_lines.append(f"\nLoans with zero historical records:")
            report_lines.append(f"  Balance sheet: {summary['zero_balsheet']} ({summary['zero_balsheet']/summary['total_loans']:.1%})")
            report_lines.append(f"  Cash flow: {summary['zero_cashflow']} ({summary['zero_cashflow']/summary['total_loans']:.1%})")
            report_lines.append(f"  Profit & loss: {summary['zero_profit']} ({summary['zero_profit']/summary['total_loans']:.1%})")
            report_lines.append(f"  Deposit/withdraw: {summary['zero_deposit']} ({summary['zero_deposit']/summary['total_loans']:.1%})")
            report_lines.append(f"  Previous loans: {summary['zero_previous_loans']} ({summary['zero_previous_loans']/summary['total_loans']:.1%})")
            
            # Distribution of records
            avail_df = avail['availability_df']
            report_lines.append(f"\nDistribution of balance sheet records:")
            bs_dist = avail_df['balsheet_records'].value_counts().sort_index().head(10)
            for count, freq in bs_dist.items():
                report_lines.append(f"  {int(count)} records: {freq} loans ({freq/summary['total_loans']:.1%})")
        
        report_text = "\n".join(report_lines)
        
        # Save to file if path provided
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            logger.info(f"\nPreprocessing report saved to: {output_path}")
        
        return report_text


def check_data_availability_for_loans(data_dict: Dict, target_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience function to check data availability for loan contracts
    
    Args:
        data_dict: Dictionary containing all data sources
        target_df: DataFrame with loan contracts
        
    Returns:
        DataFrame: Availability statistics for each loan contract
    """
    preprocessor = DataPreprocessor()
    return preprocessor.check_data_availability(data_dict, target_df)


def preprocess_data(X: pd.DataFrame, 
                   y: Optional[pd.Series] = None,
                   missing_threshold: float = None,
                   winsorize: bool = True,
                   check_duplicates: bool = True) -> Tuple[pd.DataFrame, pd.Series, DataPreprocessor]:
    """
    Convenience function for data preprocessing
    
    Args:
        X: Feature dataframe
        y: Optional target series
        missing_threshold: Threshold for missing values (default from config)
        winsorize: Whether to winsorize outliers
        check_duplicates: Whether to check for duplicates
        
    Returns:
        tuple: (processed_X, processed_y, preprocessor)
    """
    if missing_threshold is None:
        missing_threshold = config.MISSING_VALUE_THRESHOLD
    
    preprocessor = DataPreprocessor(missing_threshold=missing_threshold)
    X_processed, y_processed = preprocessor.preprocess(X, y)
    
    return X_processed, y_processed, preprocessor

