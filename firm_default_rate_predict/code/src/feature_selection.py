"""
Feature selection module

Implements multiple feature selection methods:
1. Missing value analysis
2. Variance threshold filtering
3. Multicollinearity removal (VIF)
4. Univariate statistical tests (F-test for continuous, Chi-square for categorical)
5. Information Value (IV)
6. Statistical regression tests (OLS/Probit/Logit) - Prof.Su recommendation
7. Tree-based importance
8. L1 regularization (Lasso)
9. Recursive Feature Elimination (RFE)
10. Ensemble selection (combining multiple methods)
"""

import pandas as pd
import numpy as np
import logging
import warnings
import re

# Suppress all warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, chi2,
    RFECV, RFE
)
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import src.config as config

logger = logging.getLogger(__name__)

# Metadata-driven domain knowledge caches
_EXPECTED_SIGN_BY_ID = {}
_FEATURE_NAME_TO_ID = {}
_METADATA_MAPPING_LOADED = False

# Mapping from normalized feature column names to feature IDs in metadata
FEATURE_NAME_ALIASES = {
    # Liquidity
    'current_ratio': 'LR_01',
    'quick_ratio': 'LR_02',
    'cash_ratio': 'LR_03',
    'wc_to_ta': 'LR_04',
    'working_capital_to_total_assets': 'LR_04',
    'cash_to_ta': 'LR_05',
    'quick_assets_to_ta': 'LR_06',
    'current_assets_to_ta': 'LR_07',
    'cash_to_debt': 'LR_09',
    # Leverage / Solvency
    'debt_to_assets': 'LS_01',
    'equity_multiplier': 'LS_02',
    'lt_debt_ratio': 'LS_03',
    'interest_coverage': 'LS_04',
    'interest_coverage_ratio': 'LS_04',
    'cl_to_tl': 'LS_05',
    'current_liabilities_to_ta': 'LS_06',
    'current_liabilities_to_ca': 'LS_07',
    'negative_equity': 'LS_08',
    'equity_to_liabilities': 'LS_09',
    'loan_amount_to_ta': 'LS_10',
    'loan_amount_to_total_assets': 'LS_10',
    'interest_bearing_debt_ratio': 'LS_12',
    'proposed_leverage_ratio': 'LS_13',
    'leverage_change': 'LS_14',
    'new_loan_interest': 'LS_15',
    'total_interest_expense': 'LS_16',
    'interest_coverage_capacity': 'LS_17',
    # Profitability
    'roa': 'PR_01',
    'roe': 'PR_02',
    'operating_margin': 'PR_03',
    'net_margin': 'PR_04',
    're_to_ta': 'PR_05',
    'ebit_to_ta': 'PR_06',
    'net_income_to_debt': 'PR_07',
    'operating_profit_to_equity': 'PR_09',
    # Cash flow
    'ocf_to_debt': 'CF_01',
    'ocf_to_revenue': 'CF_02',
    'fcf_to_ta': 'CF_03',
    'cash_quality': 'CF_04',
    'ocf_to_ta': 'CF_05',
    'ocf_to_equity': 'CF_06',
    # Operating efficiency
    'asset_turnover': 'OE_01',
    'total_assets_turnover': 'OE_01',
    'ar_turnover': 'OE_02',
    'inventory_turnover': 'OE_03',
    'cash_to_sales': 'OE_04',
    'ar_to_sales': 'OE_05',
    'inventory_to_sales': 'OE_06',
    'quick_assets_to_sales': 'OE_07',
    'current_assets_to_sales': 'OE_08',
    'working_capital_to_sales': 'OE_09',
    'net_worth_to_sales': 'OE_10',
    # Credit scoring
    'altman_zscore': 'CS_01',
    'ohlson_oscore': 'CS_02',
    # Firm-specific
    'firm_age': 'FS_01',
    'entlevel': 'FS_02',
    'techlevel': 'FS_03',
    'manlevel': 'FS_04',
    'marketort': 'FS_05',
    'industry': 'FS_06',
    'indkind1': 'FS_06',
    'ceo_age': 'FS_07',
    'ceo_edu': 'FS_08',
    'cfo_age': 'FS_09',
    'cfo_edu': 'FS_10',
    'busiscale': 'FS_11',
    'economytyp': 'FS_12',
    # Loan contract
    'loan_amount': 'LC_01',
    'loansum': 'LC_01',
    'loan_term_days': 'LC_02',
    'repayway': 'LC_03',
    'guarform': 'LC_04',
    'guarway': 'LC_05',
    'loantyp1': 'LC_06',
    'loantyp2': 'LC_07',
    'loan_interest_rate': 'LC_08',
    'annual_interest_expense': 'LC_09',
    # Bank relationship
    'average_deposit_balance': 'BR_01',
    'avg_deposit_balance': 'BR_01',
    'deposit_mean': 'BR_01',
    'deposit_std': 'BR_02',
    'deposit_max': 'BR_03',
    'deposit_total': 'BR_04',
    'depositsum': 'BR_04',
    'draw_total': 'BR_05',
    'transaction_count': 'BR_06',
    'deposit_volatility': 'BR_07',
    'net_deposit': 'BR_08',
    # Time-series / trends
    'item33_yoy_change': 'TS_01',
    'total_assets_item33_yoy_change': 'TS_01',
    'item33_yoy_diff': 'TS_02',
    'total_assets_item33_yoy_diff': 'TS_02',
    'item57_yoy_change': 'TS_03',
    'total_liabilities_item57_yoy_change': 'TS_03',
    'item57_yoy_diff': 'TS_04',
    'total_liabilities_item57_yoy_diff': 'TS_04',
    'item59_yoy_change': 'TS_05',
    'owner_equity_item59_yoy_change': 'TS_05',
    'item59_yoy_diff': 'TS_06',
    'owner_equity_item59_yoy_diff': 'TS_06',
    'item1_yoy_change': 'TS_07',
    'current_assets_item1_yoy_change': 'TS_07',
    'item1_yoy_diff': 'TS_08',
    'current_assets_item1_yoy_diff': 'TS_08',
    'item34_yoy_change': 'TS_09',
    'current_liabilities_item34_yoy_change': 'TS_09',
    'item34_yoy_diff': 'TS_10',
    'current_liabilities_item34_yoy_diff': 'TS_10',
    'item3_yoy_change': 'TS_11',
    'revenue_item3_yoy_change': 'TS_11',
    'item3_yoy_diff': 'TS_12',
    'revenue_item3_yoy_diff': 'TS_12',
    'item22_yoy_change': 'TS_13',
    'net_profit_item22_yoy_change': 'TS_13',
    'item22_yoy_diff': 'TS_14',
    'net_profit_item22_yoy_diff': 'TS_14',
    'item33_rolling_mean': 'TS_15',
    'total_assets_item33_rolling_mean': 'TS_15',
    'item33_rolling_std': 'TS_16',
    'total_assets_item33_rolling_std': 'TS_16',
    'two_year_negative_income': 'TS_17',
    'net_income_change_index': 'TS_18',
    'sales_profit_margin_change': 'TS_19',
    'ar_turnover_change': 'TS_20',
}


def _normalize_feature_name(feature_name: str) -> str:
    """Normalize actual feature column names for metadata lookup."""
    if not isinstance(feature_name, str):
        return ''
    name = feature_name.lower().strip()
    winsor_suffix = config.PREPROCESSING_WINSORIZE_SUFFIX.lower()
    if winsor_suffix and name.endswith(winsor_suffix):
        name = name[:-len(winsor_suffix)]
    for extra_suffix in ['_scaled', '_standardized', '_encoded']:
        if name.endswith(extra_suffix):
            name = name[: -len(extra_suffix)]
    if name.startswith('log_'):
        name = name[4:]
    name = name.replace('-', '_')
    name = re.sub(r'__+', '_', name)
    return name.strip('_')


def _sanitize_metadata_name(name: str) -> str:
    """Convert metadata English names to normalized snake_case."""
    if not isinstance(name, str):
        return ''
    sanitized = name.lower()
    sanitized = re.sub(r'\([^)]*\)', '', sanitized)
    sanitized = sanitized.replace('/', ' ').replace('-', ' ')
    sanitized = sanitized.replace('&', ' and ')
    sanitized = sanitized.replace('%', ' percent ')
    sanitized = '_'.join(sanitized.split())
    sanitized = re.sub(r'__+', '_', sanitized)
    return sanitized.strip('_')


def _load_expected_sign_mapping():
    """Load metadata once to map feature IDs to expected sign and aliases."""
    global _EXPECTED_SIGN_BY_ID, _FEATURE_NAME_TO_ID, _METADATA_MAPPING_LOADED
    if _METADATA_MAPPING_LOADED:
        return
    metadata_path = config.BASE_DIR / 'transferrable_data' / 'features_metadata.csv'
    try:
        metadata_df = pd.read_csv(metadata_path)
    except FileNotFoundError:
        logger.warning(f"features_metadata.csv not found at {metadata_path}. Domain filter will fall back to heuristics.")
        _EXPECTED_SIGN_BY_ID = {}
        _FEATURE_NAME_TO_ID = FEATURE_NAME_ALIASES.copy()
        _METADATA_MAPPING_LOADED = True
        return
    except Exception as exc:
        logger.warning(f"Unable to load features_metadata.csv ({exc}). Domain filter will fall back to heuristics.")
        _EXPECTED_SIGN_BY_ID = {}
        _FEATURE_NAME_TO_ID = FEATURE_NAME_ALIASES.copy()
        _METADATA_MAPPING_LOADED = True
        return
    
    expected_signs = {}
    name_mapping = {}
    for _, row in metadata_df.iterrows():
        feature_id = row.get('feature_id')
        if not isinstance(feature_id, str):
            continue
        feature_id = feature_id.upper()
        raw_sign = str(row.get('expected_sign', 'unknown')).lower()
        expected_signs[feature_id] = raw_sign
        # Map by feature_id variations
        name_mapping[feature_id.lower()] = feature_id
        name_mapping[feature_id] = feature_id
        # Map by sanitized English name
        sanitized_name = _sanitize_metadata_name(row.get('feature_name_en', ''))
        if sanitized_name:
            name_mapping[sanitized_name] = feature_id
    # Add manual aliases (override sanitized mapping)
    for alias, fid in FEATURE_NAME_ALIASES.items():
        name_mapping[alias] = fid
    _EXPECTED_SIGN_BY_ID = expected_signs
    _FEATURE_NAME_TO_ID = name_mapping
    _METADATA_MAPPING_LOADED = True


def _get_expected_sign_from_metadata(feature_name: str) -> str:
    """
    Return 'positive', 'negative', or 'unknown' for a feature using metadata.
    """
    _load_expected_sign_mapping()
    normalized = _normalize_feature_name(feature_name)
    if not normalized:
        return 'unknown'
    feature_id = _FEATURE_NAME_TO_ID.get(normalized)
    if not feature_id and normalized.upper() in _EXPECTED_SIGN_BY_ID:
        feature_id = normalized.upper()
    if not feature_id:
        return 'unknown'
    expected = _EXPECTED_SIGN_BY_ID.get(feature_id, 'unknown')
    if expected == 'pos':
        return 'positive'
    if expected == 'neg':
        return 'negative'
    return 'unknown'


def _infer_direction_from_name(feature_name: str) -> str:
    """
    Fall-back heuristic for expected direction using keywords when metadata lookup fails.
    """
    feature_lower = feature_name.lower()
    risk_indicators = ['debt', 'leverage', 'liability', 'lt_debt', 'cl_to_tl',
                       'equity_multiplier', 'ohlson_oscore']
    protective_indicators = ['current_ratio', 'quick_ratio', 'cash_ratio', 'wc_to_ta',
                             'roa', 'roe', 'margin', 're_to_ta', 'ebit_to_ta',
                             'turnover', 'coverage', 'altman_zscore', 'ocf', 'fcf']
    
    if any(indicator in feature_lower for indicator in risk_indicators):
        return 'positive'
    if any(indicator in feature_lower for indicator in protective_indicators):
        return 'negative'
    return 'unknown'


def _get_expected_direction(feature_name: str) -> str:
    """
    Determine expected coefficient direction using metadata first, then heuristics.
    """
    metadata_direction = _get_expected_sign_from_metadata(feature_name)
    if metadata_direction != 'unknown':
        return metadata_direction
    return _infer_direction_from_name(feature_name)

# Try to import lightgbm (optional)
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except (ImportError, OSError) as e:
    LIGHTGBM_AVAILABLE = False
    logger.warning(f"LightGBM not available: {e}. Tree-based selection will use RandomForest only.")

# Try to import statsmodels for regression tests
try:
    # Suppress statsmodels warnings
    import warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import Probit, Logit
    # Suppress convergence warnings
    import statsmodels.tools.sm_exceptions as sm_exceptions
    warnings.filterwarnings('ignore', category=sm_exceptions.ConvergenceWarning)
    warnings.filterwarnings('ignore', category=sm_exceptions.HessianInversionWarning)
    
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logger.warning("statsmodels not available. OLS/Probit/Logit tests will be skipped.")


def analyze_missing_values(X):
    """
    Analyze missing values in features
    
    Args:
        X: Feature dataframe
        
    Returns:
        DataFrame: Missing value statistics
    """
    missing_stats = pd.DataFrame({
        'feature': X.columns,
        'missing_count': X.isnull().sum().values,
        'missing_pct': (X.isnull().sum() / len(X) * 100).values,
        'non_missing_count': X.notna().sum().values
    }).sort_values('missing_pct', ascending=False)
    
    logger.info(f"Missing value analysis:")
    logger.info(f"  Features with >50% missing: {(missing_stats['missing_pct'] > 50).sum()}")
    logger.info(f"  Features with >20% missing: {(missing_stats['missing_pct'] > 20).sum()}")
    logger.info(f"  Features with >10% missing: {(missing_stats['missing_pct'] > 10).sum()}")
    
    return missing_stats


def select_features(X, y, method='ensemble', top_k=None, feature_categories=None):
    """
    Main feature selection function with comprehensive pre-processing
    
    Args:
        X: Feature dataframe
        y: Target variable
        method: Selection method ('variance', 'vif', 'univariate', 'iv', 
                'tree', 'lasso', 'rfe', 'ensemble', 'statistical_regression')
        top_k: Number of features to select (default: config.MAX_FEATURES)
        feature_categories: Dict mapping feature names to categories (for statistical regression)
        
    Returns:
        list: List of selected feature names
    """
    if top_k is None:
        top_k = config.MAX_FEATURES
    
    logger.info(f"Selecting features using method: {method}")
    logger.info(f"Initial number of features: {X.shape[1]}")
    
    # Step 0: Remove original features that have winsorized versions (to avoid multicollinearity)
    winsorized_suffix = config.PREPROCESSING_WINSORIZE_SUFFIX
    original_cols = [col for col in X.columns if winsorized_suffix not in col]
    winsorized_cols = [col for col in X.columns if winsorized_suffix in col]
    
    if winsorized_cols:
        logger.info(f"\n[Step 0] Removing original features that have winsorized versions...")
        # Build mapping: original -> winsorized
        orig_to_winsorized = {}
        for win_col in winsorized_cols:
            if win_col.endswith(winsorized_suffix):
                orig_col = win_col[:-len(winsorized_suffix)]
                orig_to_winsorized[orig_col] = win_col
        
        # Remove original columns that have winsorized versions
        cols_to_remove = []
        for orig_col in original_cols:
            if orig_col in orig_to_winsorized:
                cols_to_remove.append(orig_col)
        
        if cols_to_remove:
            X = X.drop(columns=cols_to_remove)
            logger.info(f"Removed {len(cols_to_remove)} original features (using winsorized versions instead)")
            logger.info(f"Removed features: {cols_to_remove[:10]}{'...' if len(cols_to_remove) > 10 else ''}")
    
    # Step 1: Missing value analysis
    logger.info("\n[Step 1] Analyzing missing values...")
    missing_stats = analyze_missing_values(X)
    
    # Remove features with >50% missing
    high_missing_features = missing_stats[missing_stats['missing_pct'] > 50]['feature'].tolist()
    if high_missing_features:
        logger.info(f"Removing {len(high_missing_features)} features with >50% missing values")
        X = X.drop(columns=high_missing_features)
    
    # Step 2: Separate numeric and categorical columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    X_numeric = X[numeric_cols].copy()
    X_categorical = X[categorical_cols].copy()
    
    logger.info(f"Numeric features: {len(numeric_cols)}, Categorical features: {len(categorical_cols)}")
    
    # Step 3: Handle missing values (median for numeric, mode for categorical)
    logger.info("\n[Step 2] Handling missing values...")
    X_numeric = X_numeric.fillna(X_numeric.median())
    if len(categorical_cols) > 0:
        X_categorical = X_categorical.fillna(X_categorical.mode().iloc[0])
    
    # Combine back
    X_processed = pd.concat([X_numeric, X_categorical], axis=1)
    
    # Step 4: Apply selection method
    if method == 'variance':
        selected = variance_threshold_selection(X_numeric, y)
    elif method == 'vif':
        selected = vif_selection(X_numeric, y)
    elif method == 'univariate':
        selected = univariate_selection(X_processed, y, top_k)
    elif method == 'iv':
        selected = iv_selection(X_numeric, y, top_k)
    elif method == 'statistical_regression':
        selected = statistical_regression_selection(X_processed, y, feature_categories, top_k)
    elif method == 'tree':
        selected = tree_based_selection(X_numeric, y, top_k)
    elif method == 'lasso':
        selected = lasso_selection(X_numeric, y)
    elif method == 'rfe':
        selected = rfe_selection(X_numeric, y, top_k)
    elif method == 'ensemble':
        selected = ensemble_selection(X_processed, y, top_k)
    else:
        raise ValueError(f"Unknown selection method: {method}")
    
    logger.info(f"Selected {len(selected)} features")
    
    return selected


def variance_threshold_selection(X, y, threshold=0.01):
    """Remove low-variance features"""
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X)
    selected = X.columns[selector.get_support()].tolist()
    logger.info(f"Variance threshold selection: {len(selected)} features")
    return selected


def vif_selection(X, y, threshold=10):
    """
    Remove features with high Variance Inflation Factor (multicollinearity)
    
    Note: Requires statsmodels
    """
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        
        vif_data = pd.DataFrame()
        vif_data["feature"] = X.columns
        vif_data["VIF"] = [variance_inflation_factor(X.values, i) 
                           for i in range(X.shape[1])]
        
        selected = vif_data[vif_data["VIF"] < threshold]["feature"].tolist()
        logger.info(f"VIF selection (threshold={threshold}): {len(selected)} features")
        return selected
    except ImportError:
        logger.warning("statsmodels not available, skipping VIF selection")
        return X.columns.tolist()


def univariate_selection(X, y, k):
    """
    Select top k features using univariate statistical tests
    - F-test for continuous features
    - Chi-square test for categorical features
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    selected_features = []
    scores_list = []
    
    # F-test for numeric features
    if len(numeric_cols) > 0:
        X_numeric = X[numeric_cols].fillna(X[numeric_cols].median())
        selector_numeric = SelectKBest(f_classif, k=min(k, len(numeric_cols)))
        selector_numeric.fit(X_numeric, y)
        
        numeric_scores = pd.DataFrame({
            'feature': numeric_cols,
            'score': selector_numeric.scores_,
            'pvalue': selector_numeric.pvalues_,
            'test_type': 'F-test'
        })
        scores_list.append(numeric_scores)
    
    # Chi-square test for categorical features
    if len(categorical_cols) > 0:
        X_categorical = X[categorical_cols].copy()
        # Encode categorical to numeric for chi2 test
        X_cat_encoded = pd.get_dummies(X_categorical, drop_first=True)
        if X_cat_encoded.shape[1] > 0:
            selector_cat = SelectKBest(chi2, k=min(k, X_cat_encoded.shape[1]))
            selector_cat.fit(X_cat_encoded, y)
            
            # Map back to original categorical features
            cat_scores = {}
            for i, orig_col in enumerate(categorical_cols):
                # Get max score among dummy variables for this categorical feature
                dummy_cols = [c for c in X_cat_encoded.columns if c.startswith(orig_col)]
                if dummy_cols:
                    dummy_indices = [X_cat_encoded.columns.get_loc(c) for c in dummy_cols]
                    max_score = max([selector_cat.scores_[idx] for idx in dummy_indices])
                    max_pvalue = min([selector_cat.pvalues_[idx] for idx in dummy_indices])
                    cat_scores[orig_col] = {'score': max_score, 'pvalue': max_pvalue}
            
            if cat_scores:
                categorical_scores = pd.DataFrame({
                    'feature': list(cat_scores.keys()),
                    'score': [cat_scores[k]['score'] for k in cat_scores.keys()],
                    'pvalue': [cat_scores[k]['pvalue'] for k in cat_scores.keys()],
                    'test_type': 'Chi-square'
                })
                scores_list.append(categorical_scores)
    
    # Combine and select top k
    if scores_list:
        all_scores = pd.concat(scores_list, ignore_index=True)
        all_scores = all_scores.sort_values('score', ascending=False)
        selected_features = all_scores.head(k)['feature'].tolist()
        
        logger.info(f"Univariate selection (top {k}): {len(selected_features)} features")
        logger.info(f"Top 5 features:\n{all_scores.head(5)[['feature', 'score', 'pvalue', 'test_type']]}")
    else:
        selected_features = []
    
    return selected_features


def calculate_iv(df, feature, target, bins=10):
    """
    Calculate Information Value for a single feature
    
    IV interpretation:
    < 0.02: Not predictive
    0.02-0.1: Weak
    0.1-0.3: Medium
    0.3-0.5: Strong
    > 0.5: Suspicious (check for leakage)
    """
    try:
        df_binned = df.copy()
        df_binned['bin'] = pd.qcut(df_binned[feature], bins, duplicates='drop')
        
        grouped = df_binned.groupby('bin', observed=False)[target].agg(['sum', 'count'])
        grouped['non_event'] = grouped['count'] - grouped['sum']
        
        total_events = grouped['sum'].sum()
        total_non_events = grouped['non_event'].sum()
        
        if total_events == 0 or total_non_events == 0:
            return 0
        
        grouped['event_pct'] = grouped['sum'] / total_events
        grouped['non_event_pct'] = grouped['non_event'] / total_non_events
        
        grouped['woe'] = np.log((grouped['non_event_pct'] + 1e-8) / (grouped['event_pct'] + 1e-8))
        grouped['iv'] = (grouped['non_event_pct'] - grouped['event_pct']) * grouped['woe']
        
        return grouped['iv'].sum()
    except:
        return 0


def iv_selection(X, y, top_k):
    """Select features based on Information Value"""
    iv_scores = {}
    
    for col in X.columns:
        iv = calculate_iv(pd.DataFrame({col: X[col], 'target': y}), col, 'target')
        iv_scores[col] = iv
    
    iv_df = pd.DataFrame({
        'feature': list(iv_scores.keys()),
        'iv': list(iv_scores.values())
    }).sort_values('iv', ascending=False)
    
    # Filter by IV threshold
    iv_df = iv_df[iv_df['iv'] >= config.IV_THRESHOLD]
    
    selected = iv_df.head(top_k)['feature'].tolist()
    
    logger.info(f"IV selection (threshold={config.IV_THRESHOLD}, top {top_k}): {len(selected)} features")
    logger.info(f"Top 5 IV scores:\n{iv_df.head(5)}")
    
    return selected


def tree_based_selection(X, y, top_k):
    """Select features using tree-based importance"""
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE, n_jobs=-1)
    rf.fit(X, y)
    rf_scores = dict(zip(X.columns, rf.feature_importances_))
    
    if LIGHTGBM_AVAILABLE:
        # LightGBM
        try:
            lgb_model = lgb.LGBMClassifier(n_estimators=100, random_state=config.RANDOM_STATE, verbose=-1)
            lgb_model.fit(X, y)
            lgb_scores = dict(zip(X.columns, lgb_model.feature_importances_))
            
            # Average importance
            avg_scores = pd.DataFrame({
                'feature': X.columns,
                'rf_importance': [rf_scores[col] for col in X.columns],
                'lgb_importance': [lgb_scores[col] for col in X.columns]
            })
            avg_scores['avg_importance'] = (avg_scores['rf_importance'] + avg_scores['lgb_importance']) / 2
        except Exception as e:
            logger.warning(f"LightGBM failed, using RandomForest only: {e}")
            avg_scores = pd.DataFrame({
                'feature': X.columns,
                'avg_importance': [rf_scores[col] for col in X.columns]
            })
    else:
        # Use RandomForest only
        avg_scores = pd.DataFrame({
            'feature': X.columns,
            'avg_importance': [rf_scores[col] for col in X.columns]
        })
    
    avg_scores = avg_scores.sort_values('avg_importance', ascending=False)
    selected = avg_scores.head(top_k)['feature'].tolist()
    
    logger.info(f"Tree-based selection (top {top_k}): {len(selected)} features")
    logger.info(f"Top 5 features:\n{avg_scores.head(5)[['feature', 'avg_importance']]}")
    
    return selected


def lasso_selection(X, y):
    """Select features using L1 regularization (Lasso)"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    lasso = LassoCV(cv=5, random_state=config.RANDOM_STATE, max_iter=1000)
    lasso.fit(X_scaled, y)
    
    selected = X.columns[lasso.coef_ != 0].tolist()
    
    logger.info(f"Lasso selection: {len(selected)} features")
    
    return selected


def rfe_selection(X, y, top_k):
    """Select features using Recursive Feature Elimination"""
    estimator = RandomForestClassifier(n_estimators=50, random_state=config.RANDOM_STATE, n_jobs=-1)
    rfe = RFE(estimator, n_features_to_select=min(top_k, X.shape[1]))
    rfe.fit(X, y)
    
    selected = X.columns[rfe.support_].tolist()
    
    logger.info(f"RFE selection (top {top_k}): {len(selected)} features")
    
    return selected


def statistical_regression_selection(X, y, feature_categories=None, top_k=None, detailed_results=None):
    """
    Enhanced statistical regression-based feature selection (Prof.Su recommendation)
    
    For each category (group with same prefix), run Logit regression and select features based on:
    1. Coefficient direction (make sense economically)
    2. Statistical significance (z-stats > 1.96 for p<0.05)
    3. Highest z-stats within category
    
    Args:
        X: Feature dataframe
        y: Target variable (default rate, 1=default, 0=no default)
        feature_categories: Dict mapping feature names to categories (if None, inferred from prefixes)
        top_k: Maximum total features to select (default: None, selects best per category)
        detailed_results: Dict to store detailed regression results for reporting
        
    Returns:
        tuple: (selected_features, detailed_results_dict)
    """
    if not STATSMODELS_AVAILABLE:
        logger.warning("statsmodels not available. Falling back to univariate selection.")
        return univariate_selection(X, y, top_k or config.MAX_FEATURES), {}
    
    logger.info("=" * 80)
    logger.info("STATISTICAL REGRESSION FEATURE SELECTION (Prof.Su Method)")
    logger.info("=" * 80)
    logger.info("Analyzing features by category groups...")
    
    total_features = X.columns.tolist()
    if len(X) > 0:
        missing_pct_map = ((X.isnull().sum() / len(X)) * 100).round(2).to_dict()
    else:
        missing_pct_map = {feat: np.nan for feat in total_features}
    
    # Prepare data - handle infinite values and extreme outliers
    X_numeric = X.select_dtypes(include=[np.number]).copy()
    
    # Check if data has already been preprocessed (has winsorized columns)
    winsorized_suffix = config.PREPROCESSING_WINSORIZE_SUFFIX
    has_winsorized = any(winsorized_suffix in col for col in X_numeric.columns)
    
    if has_winsorized:
        logger.info("Detected preprocessed data with winsorized columns. Using ONLY winsorized columns and removing original versions.")
        # Use ONLY winsorized columns, completely remove original versions to avoid multicollinearity
        original_cols = [col for col in X_numeric.columns if winsorized_suffix not in col]
        winsorized_cols = [col for col in X_numeric.columns if winsorized_suffix in col]
        
        # Build mapping: original -> winsorized
        orig_to_winsorized = {}
        for win_col in winsorized_cols:
            # Extract original column name by removing suffix
            if win_col.endswith(winsorized_suffix):
                orig_col = win_col[:-len(winsorized_suffix)]
                orig_to_winsorized[orig_col] = win_col
        
        # Use ONLY winsorized columns if they exist, otherwise keep original
        cols_to_use = []
        removed_original_count = 0
        
        for orig_col in original_cols:
            if orig_col in orig_to_winsorized:
                # Has winsorized version: use winsorized, skip original
                cols_to_use.append(orig_to_winsorized[orig_col])
                removed_original_count += 1
            else:
                # No winsorized version: keep original
                cols_to_use.append(orig_col)
        
        # Also include any winsorized columns that don't have original counterparts
        for win_col in winsorized_cols:
            if win_col not in cols_to_use:
                cols_to_use.append(win_col)
        
        X_numeric = X_numeric[cols_to_use].copy()
        logger.info(f"Using {len(cols_to_use)} features ({len([c for c in cols_to_use if winsorized_suffix in c])} winsorized, {len([c for c in cols_to_use if winsorized_suffix not in c])} original)")
        logger.info(f"Removed {removed_original_count} original features that have winsorized versions")
    else:
        logger.info("No preprocessed columns detected. Applying internal winsorization...")
    
    # Step 1: Replace infinite values with NaN
    X_numeric = X_numeric.replace([np.inf, -np.inf], np.nan)
    
    # Step 2: Winsorize extreme values only if data hasn't been preprocessed
    if not has_winsorized:
        logger.info("Winsorizing extreme values at 1st and 99th percentiles...")
        for col in X_numeric.columns:
            if X_numeric[col].notna().sum() > 0:
                q01 = X_numeric[col].quantile(0.01)
                q99 = X_numeric[col].quantile(0.99)
                if pd.notna(q01) and pd.notna(q99):
                    X_numeric[col] = X_numeric[col].clip(lower=q01, upper=q99)
    
    # Step 3: Fill remaining NaN with median
    for col in X_numeric.columns:
        if X_numeric[col].isnull().any():
            median_val = X_numeric[col].median()
            if pd.notna(median_val):
                X_numeric[col] = X_numeric[col].fillna(median_val)
            else:
                # If median is also NaN, fill with 0
                X_numeric[col] = X_numeric[col].fillna(0)
    
    # Step 4: Remove features with zero variance or constant values
    valid_features = []
    for col in X_numeric.columns:
        var_val = X_numeric[col].var()
        n_unique = X_numeric[col].nunique()
        if pd.notna(var_val) and var_val > 1e-10 and n_unique > 1:
            valid_features.append(col)
        else:
            logger.debug(f"Removing feature {col}: var={var_val}, unique={n_unique}")
    
    X_numeric = X_numeric[valid_features]
    logger.info(f"After cleaning: {len(valid_features)} valid features (removed {len(X.select_dtypes(include=[np.number]).columns) - len(valid_features)} features)")
    
    # Build category lookup for grouping and reporting
    if feature_categories is None:
        category_lookup_full = infer_feature_categories(total_features)
    else:
        category_lookup_full = dict(feature_categories)
    regression_feature_categories = {
        feat: category_lookup_full.get(feat, 'Other') for feat in X_numeric.columns
    }
    
    selected_features = []
    group_results = {}  # Store detailed results for each group
    domain_violation_summary = []
    regression_summary_map = {}
    
    # Group features by category
    category_features = {}
    for feature in X_numeric.columns:
        category = regression_feature_categories.get(feature, 'Other')
        if category not in category_features:
            category_features[category] = []
        category_features[category].append(feature)
    
    logger.info(f"\nFound {len(category_features)} feature category groups")
    logger.info(f"Groups: {list(category_features.keys())}")
    
    # For each category group, run regression and analyze
    for category, features in sorted(category_features.items()):
        if len(features) == 0:
            continue
        
        logger.info("\n" + "-" * 80)
        logger.info(f"GROUP: {category} ({len(features)} features)")
        logger.info("-" * 80)
        logger.info(f"Features in group: {features}")
        selected_in_group = []
        domain_violation_records = []
        
        # Filter features that exist in cleaned X_numeric
        available_features = [f for f in features if f in X_numeric.columns]
        if len(available_features) == 0:
            logger.warning(f"  Skipping {category}: No valid features after cleaning")
            continue
        
        # Prepare data for this category
        X_cat = X_numeric[available_features].copy()
        
        # Check for sufficient variation
        if X_cat.var().sum() == 0 or X_cat.shape[1] == 0:
            logger.warning(f"  Skipping {category}: No variation in features")
            continue
        
        # STANDARDIZE features to avoid numerical instability
        # Features have vastly different scales (e.g., loan_amount ~1e7 vs ratios ~1e-2)
        # This causes Logit regression to fail or produce zero coefficients
        X_cat_std = X_cat.copy()
        for col in X_cat_std.columns:
            mean_val = X_cat_std[col].mean()
            std_val = X_cat_std[col].std()
            if pd.notna(std_val) and std_val > 1e-10:
                X_cat_std[col] = (X_cat_std[col] - mean_val) / std_val
            else:
                # If std is zero or NaN, keep original (shouldn't happen after cleaning)
                logger.debug(f"  Feature {col} has zero std, keeping original")
        
        # Add constant for regression
        X_cat_const = sm.add_constant(X_cat_std, has_constant='add')
        
        # Run Logit regression (appropriate for binary default prediction)
        try:
            logit_model = Logit(y, X_cat_const)
            logit_result = logit_model.fit(disp=0, method='bfgs', maxiter=200)
            
            # Extract regression results
            summary_table = logit_result.summary2().tables[1]
            
            # Build detailed results dataframe
            results_list = []
            for feat in available_features:  # Use available_features instead of features
                if feat in summary_table.index:
                    row = summary_table.loc[feat]
                    coef = row['Coef.']
                    z_stat = row['z'] if 'z' in row.index else row.get('t', np.nan)
                    pvalue = row['P>|z|'] if 'P>|z|' in row.index else row.get('P>|t|', np.nan)
                    std_err = row['Std.Err.'] if 'Std.Err.' in row.index else np.nan
                    
                    # Determine expected direction
                    expected_dir = _get_expected_direction(feat)
                    
                    # Check economic sense
                    if expected_dir == 'positive':
                        economic_sense = 'CORRECT' if coef > 0 else 'WRONG' if coef < 0 else 'NEUTRAL'
                        economic_note = f"Expected positive (risk indicator), got {coef:.4f}"
                        domain_pass = coef >= 0
                        domain_reason = "" if domain_pass else f"Expected positive but coefficient={coef:.4f}"
                    elif expected_dir == 'negative':
                        economic_sense = 'CORRECT' if coef < 0 else 'WRONG' if coef > 0 else 'NEUTRAL'
                        economic_note = f"Expected negative (protective), got {coef:.4f}"
                        domain_pass = coef <= 0
                        domain_reason = "" if domain_pass else f"Expected negative but coefficient={coef:.4f}"
                    else:
                        economic_sense = 'UNKNOWN'
                        economic_note = "Cannot determine expected direction"
                        domain_pass = True
                        domain_reason = ""
                    
                    # Check statistical significance
                    is_significant = abs(z_stat) > 1.96 and pvalue < 0.05
                    
                    results_list.append({
                        'feature': feat,
                        'coefficient': coef,
                        'z_statistic': z_stat,
                        'pvalue': pvalue,
                        'std_error': std_err,
                        'expected_direction': expected_dir,
                        'economic_sense': economic_sense,
                        'economic_note': economic_note,
                        'domain_pass': domain_pass,
                        'domain_reason': domain_reason,
                        'is_significant': is_significant,
                        'abs_z_stat': abs(z_stat)
                    })
                else:
                    # Feature was dropped from regression (likely due to perfect collinearity or zero variance)
                    # Check why it was dropped
                    feat_data = X_cat[feat]
                    var_val = feat_data.var()
                    n_unique = feat_data.nunique()
                    n_non_null = feat_data.notna().sum()
                    
                    logger.debug(f"Feature {feat} not in regression results. "
                               f"Var={var_val:.6f}, Unique={n_unique}, Non-null={n_non_null}")
                    
                    # Still add to results with zero/nan values to show it was dropped
                    results_list.append({
                        'feature': feat,
                        'coefficient': 0.0,
                        'z_statistic': np.nan,
                        'pvalue': np.nan,
                        'std_error': np.nan,
                        'expected_direction': _get_expected_direction(feat),
                        'economic_sense': 'UNKNOWN',
                        'economic_note': f"Dropped from regression (var={var_val:.6f}, unique={n_unique})",
                        'domain_pass': True,
                        'domain_reason': '',
                        'is_significant': False,
                        'abs_z_stat': 0.0
                    })
            
            coef_df = pd.DataFrame(results_list)
            coef_df = coef_df.sort_values('abs_z_stat', ascending=False)
            
            for _, summary_row in coef_df.iterrows():
                feature_name = summary_row['feature']
                regression_summary_map[feature_name] = {
                    'feature': feature_name,
                    'category': category,
                    'missing_pct': float(missing_pct_map.get(feature_name, np.nan)),
                    'pred_direction': summary_row['expected_direction'],
                    'coefficient': summary_row['coefficient'],
                    'z_stat': summary_row['z_statistic'],
                    'economic': summary_row['economic_sense'],
                    'significant': 'YES' if summary_row['is_significant'] else 'NO'
                }
            
            domain_enforced = not config.ALLOW_SIGN_EXCEPTIONS
            domain_violations = coef_df[
                (coef_df['expected_direction'].isin(['positive', 'negative'])) &
                (~coef_df['domain_pass'])
            ]
            if len(domain_violations) > 0:
                logger.info("  Domain filter violations detected:")
                for _, viol in domain_violations.iterrows():
                    reason = viol['domain_reason'] or f"Coefficient={viol['coefficient']:.4f}"
                    logger.info(f"    - {viol['feature']}: {reason}")
                    if domain_enforced:
                        logger.info("      -> Excluded (ALLOW_SIGN_EXCEPTIONS=False)")
                domain_violation_records = domain_violations[['feature', 'expected_direction', 'coefficient']].to_dict('records')
                for rec in domain_violation_records:
                    rec['category'] = category
                domain_violation_summary.extend(domain_violation_records)
            else:
                domain_violation_records = []
            
            selection_pool = coef_df.copy()
            if domain_enforced:
                selection_pool = selection_pool[selection_pool['domain_pass']]
                if len(domain_violations) > 0:
                    logger.info(f"  Domain filter removed {len(domain_violations)} feature(s) from selection pool.")
                if selection_pool.empty:
                    logger.info("  Domain filter removed all features in this group.")
            
            # Log detailed results
            logger.info(f"\nRegression Results for {category}:")
            logger.info(f"{'Feature':<25} {'Coef':>10} {'Z-stat':>10} {'P-value':>10} {'Economic':>12} {'Significant':>12}")
            logger.info("-" * 90)
            
            for _, row in coef_df.iterrows():
                econ_status = row['economic_sense']
                sig_status = 'YES' if row['is_significant'] else 'NO'
                logger.info(f"{row['feature']:<25} {row['coefficient']:>10.4f} {row['z_statistic']:>10.2f} "
                          f"{row['pvalue']:>10.4f} {econ_status:>12} {sig_status:>12}")
            
            # Select best features based on:
            # 1. Statistical significance (|z| > 1.96, p < 0.05)
            # 2. Economic sense (correct direction)
            # 3. Highest |z-stat| within category
            candidate_df = selection_pool
            best_candidates = candidate_df[
                (candidate_df['is_significant']) &
                (candidate_df['economic_sense'] == 'CORRECT')
            ].copy()
            
            # If no perfect candidates, relax to significant only (still respecting domain filter)
            if len(best_candidates) == 0 and not candidate_df.empty:
                logger.info(f"\n  No features with both significance AND correct economic direction")
                best_candidates = candidate_df[candidate_df['is_significant']].copy()
                logger.info(f"  Relaxing to significant features only: {len(best_candidates)} candidates")
            
            # Select top 1-2 features per category based on |z-stat|
            if len(best_candidates) > 0:
                n_select = min(2, len(best_candidates))
                selected_in_group = best_candidates.head(n_select)['feature'].tolist()
                selected_features.extend(selected_in_group)
                
                logger.info(f"\n  SELECTED from {category} ({n_select} features):")
                for feat in selected_in_group:
                    row = coef_df[coef_df['feature'] == feat].iloc[0]
                    logger.info(f"    ✓ {feat}")
                    logger.info(f"      Coef: {row['coefficient']:.4f}, Z-stat: {row['z_statistic']:.2f}, "
                              f"P-value: {row['pvalue']:.4f}")
                    logger.info(f"      Economic: {row['economic_note']}")
            else:
                if candidate_df.empty:
                    logger.info(f"\n  No features available for selection after domain filter.")
                else:
                    logger.info(f"\n  No significant features found in {category}")
            
            # Store detailed results
            group_results[category] = {
                'features': available_features,  # Store available features
                'regression_results': coef_df,
                'selected': selected_in_group,
                'model_summary': str(logit_result.summary()),
                'domain_removed': domain_violation_records
            }
            
        except Exception as e:
            logger.warning(f"\n  Error fitting Logit model for {category}: {e}")
            group_results[category] = {
                'features': available_features if 'available_features' in locals() else features,
                'error': str(e),
                'selected': [],
                'domain_removed': domain_violation_records
            }
    
    if domain_violation_summary:
        logger.info("\nDOMAIN FILTER SUMMARY (Violations):")
        for record in domain_violation_summary:
            coef_val = record.get('coefficient')
            coef_str = f"{coef_val:.4f}" if pd.notna(coef_val) else 'nan'
            logger.info(f"  - {record['feature']} ({record['category']}): expected {record['expected_direction']}, coef={coef_str}")
        if config.ALLOW_SIGN_EXCEPTIONS:
            logger.info("Domain filter configured with ALLOW_SIGN_EXCEPTIONS=True; violations logged but not enforced.")
        else:
            logger.info("Domain filter enforced (ALLOW_SIGN_EXCEPTIONS=False). Violating features were excluded from selection.")
    
    # Build unified summary (covers features excluded from regression too)
    for feature in total_features:
        if feature not in regression_summary_map:
            regression_summary_map[feature] = {
                'feature': feature,
                'category': category_lookup_full.get(feature, 'Other'),
                'missing_pct': float(missing_pct_map.get(feature, np.nan)),
                'pred_direction': _get_expected_direction(feature),
                'coefficient': np.nan,
                'z_stat': np.nan,
                'economic': 'NOT_EVALUATED',
                'significant': 'NO'
            }
    
    summary_df = pd.DataFrame(list(regression_summary_map.values()))
    summary_df['missing_pct'] = summary_df['missing_pct'].round(2)
    summary_df = summary_df.sort_values('feature').reset_index(drop=True)
    summary_cols = [
        'feature', 'category', 'missing_pct', 'pred_direction',
        'coefficient', 'z_stat', 'economic', 'significant'
    ]
    summary_df = summary_df[summary_cols]
    
    feature_analysis_dir = config.REPORTS_DIR / 'feature_analysis'
    feature_analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_path = feature_analysis_dir / f"feature_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    summary_df.to_csv(summary_path, index=False, encoding='utf-8')
    logger.info(f"Feature analysis summary saved to: {summary_path}")
    
    # Store detailed results if requested
    if detailed_results is not None:
        detailed_results.update(group_results)
        detailed_results['regression_summary'] = summary_df
        detailed_results['regression_summary_path'] = str(summary_path)
    
    logger.info("\n" + "=" * 80)
    logger.info(f"SELECTION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total features selected: {len(selected_features)}")
    logger.info(f"Selected features: {selected_features}")
    
    return selected_features, group_results


def infer_feature_categories(feature_names):
    """
    Infer feature categories from feature names
    
    Args:
        feature_names: List of feature names
        
    Returns:
        dict: Mapping of feature names to categories
    """
    category_mapping = {}
    
    for feat in feature_names:
        feat_lower = feat.lower()
        if feat.startswith('LR_') or 'liquidity' in feat_lower or 'current_ratio' in feat_lower or 'quick_ratio' in feat_lower:
            category_mapping[feat] = 'Liquidity Ratios'
        elif feat.startswith('LS_') or 'leverage' in feat_lower or 'debt' in feat_lower or 'solvency' in feat_lower:
            category_mapping[feat] = 'Leverage/Solvency Ratios'
        elif feat.startswith('PR_') or 'profitability' in feat_lower or 'roa' in feat_lower or 'roe' in feat_lower:
            category_mapping[feat] = 'Profitability Ratios'
        elif feat.startswith('CF_') or 'cashflow' in feat_lower or 'cash_flow' in feat_lower:
            category_mapping[feat] = 'Cash Flow Ratios'
        elif feat.startswith('OE_') or 'efficiency' in feat_lower or 'turnover' in feat_lower:
            category_mapping[feat] = 'Operating Efficiency Ratios'
        elif feat.startswith('CS_') or 'altman' in feat_lower or 'ohlson' in feat_lower:
            category_mapping[feat] = 'Credit Scoring Models'
        elif feat.startswith('FS_') or 'firm' in feat_lower or 'ceo' in feat_lower or 'cfo' in feat_lower:
            category_mapping[feat] = 'Firm-specific Features'
        elif feat.startswith('LC_') or 'loan' in feat_lower:
            category_mapping[feat] = 'Loan Contract Features'
        elif feat.startswith('BR_') or 'deposit' in feat_lower or 'bank' in feat_lower:
            category_mapping[feat] = 'Bank Relationship Features'
        elif feat.startswith('TS_') or 'change' in feat_lower or 'yoy' in feat_lower or 'trend' in feat_lower:
            category_mapping[feat] = 'Time-Series Features'
        else:
            category_mapping[feat] = 'Other'
    
    return category_mapping


def ensemble_selection(X, y, top_k):
    """
    Ensemble feature selection combining multiple methods
    
    Combines:
    - Information Value
    - Tree-based importance
    - Univariate statistical tests (F-test + Chi-square)
    - Correlation with target
    """
    logger.info("Running ensemble feature selection...")
    
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    # Method 1: IV scores (only for numeric)
    iv_scores = {}
    for col in numeric_cols:
        iv_scores[col] = calculate_iv(pd.DataFrame({col: X[col], 'target': y}), col, 'target')
    
    # Method 2: Tree importance
    X_numeric = X[numeric_cols].fillna(X[numeric_cols].median())
    rf = RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE, n_jobs=-1)
    rf.fit(X_numeric, y)
    rf_scores = dict(zip(numeric_cols, rf.feature_importances_))
    
    # Method 3: Correlation with target (only for numeric)
    corr_scores = {}
    for col in numeric_cols:
        try:
            corr_scores[col] = abs(X[col].corr(y))
        except:
            corr_scores[col] = 0
    
    # Method 4: Univariate F-test
    selector = SelectKBest(f_classif, k=min(top_k * 2, len(numeric_cols)))
    selector.fit(X_numeric, y)
    univariate_scores = dict(zip(numeric_cols, selector.scores_))
    
    # Normalize scores to [0, 1] and aggregate
    def normalize_scores(scores):
        scores_series = pd.Series(scores)
        if scores_series.max() - scores_series.min() == 0:
            return pd.Series([0.5] * len(scores_series), index=scores_series.index)
        return (scores_series - scores_series.min()) / (scores_series.max() - scores_series.min() + 1e-8)
    
    iv_norm = normalize_scores(iv_scores)
    rf_norm = normalize_scores(rf_scores)
    corr_norm = normalize_scores(corr_scores)
    uni_norm = normalize_scores(univariate_scores)
    
    # Average rank
    ranks = pd.DataFrame({
        'feature': numeric_cols,
        'iv_rank': iv_norm.rank(ascending=False),
        'rf_rank': rf_norm.rank(ascending=False),
        'corr_rank': corr_norm.rank(ascending=False),
        'uni_rank': uni_norm.rank(ascending=False)
    })
    ranks['avg_rank'] = ranks[['iv_rank', 'rf_rank', 'corr_rank', 'uni_rank']].mean(axis=1)
    ranks = ranks.sort_values('avg_rank')
    
    selected = ranks.head(top_k)['feature'].tolist()
    
    logger.info(f"Ensemble selection (top {top_k}): {len(selected)} features")
    logger.info(f"Top 10 features:\n{ranks.head(10)[['feature', 'avg_rank']]}")
    
    return selected

