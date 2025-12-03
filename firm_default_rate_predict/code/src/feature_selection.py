"""
Feature selection module

Implements multiple feature selection methods:
1. Variance threshold filtering
2. Multicollinearity removal (VIF)
3. Univariate statistical tests
4. Information Value (IV)
5. Tree-based importance
6. L1 regularization (Lasso)
7. Recursive Feature Elimination (RFE)
8. Ensemble selection (combining multiple methods)
"""

import pandas as pd
import numpy as np
import logging
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, chi2,
    RFECV, RFE
)
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import src.config as config

logger = logging.getLogger(__name__)


def select_features(X, y, method='ensemble', top_k=None):
    """
    Main feature selection function
    
    Args:
        X: Feature dataframe
        y: Target variable
        method: Selection method ('variance', 'vif', 'univariate', 'iv', 
                'tree', 'lasso', 'rfe', 'ensemble')
        top_k: Number of features to select (default: config.MAX_FEATURES)
        
    Returns:
        list: List of selected feature names
    """
    if top_k is None:
        top_k = config.MAX_FEATURES
    
    logger.info(f"Selecting features using method: {method}")
    logger.info(f"Initial number of features: {X.shape[1]}")
    
    # Remove non-numeric columns for selection
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X_numeric = X[numeric_cols].copy()
    
    # Handle missing values
    X_numeric = X_numeric.fillna(X_numeric.median())
    
    if method == 'variance':
        selected = variance_threshold_selection(X_numeric, y)
    elif method == 'vif':
        selected = vif_selection(X_numeric, y)
    elif method == 'univariate':
        selected = univariate_selection(X_numeric, y, top_k)
    elif method == 'iv':
        selected = iv_selection(X_numeric, y, top_k)
    elif method == 'tree':
        selected = tree_based_selection(X_numeric, y, top_k)
    elif method == 'lasso':
        selected = lasso_selection(X_numeric, y)
    elif method == 'rfe':
        selected = rfe_selection(X_numeric, y, top_k)
    elif method == 'ensemble':
        selected = ensemble_selection(X_numeric, y, top_k)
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
    """Select top k features using univariate statistical tests"""
    selector = SelectKBest(f_classif, k=min(k, X.shape[1]))
    selector.fit(X, y)
    
    selected = X.columns[selector.get_support()].tolist()
    
    # Get scores
    scores = pd.DataFrame({
        'feature': X.columns,
        'score': selector.scores_,
        'pvalue': selector.pvalues_
    }).sort_values('score', ascending=False)
    
    logger.info(f"Univariate selection (top {k}): {len(selected)} features")
    logger.info(f"Top 5 features: {scores.head(5)['feature'].tolist()}")
    
    return selected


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
        
        grouped = df_binned.groupby('bin')[target].agg(['sum', 'count'])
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
    
    # LightGBM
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


def ensemble_selection(X, y, top_k):
    """
    Ensemble feature selection combining multiple methods
    
    Combines:
    - Information Value
    - Tree-based importance
    - Univariate statistical tests
    - Correlation with target
    """
    logger.info("Running ensemble feature selection...")
    
    # Method 1: IV scores
    iv_scores = {}
    for col in X.columns:
        iv_scores[col] = calculate_iv(pd.DataFrame({col: X[col], 'target': y}), col, 'target')
    
    # Method 2: Tree importance
    rf = RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE, n_jobs=-1)
    rf.fit(X, y)
    rf_scores = dict(zip(X.columns, rf.feature_importances_))
    
    # Method 3: Correlation with target
    corr_scores = X.apply(lambda x: abs(x.corr(y))).to_dict()
    
    # Method 4: Univariate F-test
    selector = SelectKBest(f_classif, k=min(top_k * 2, X.shape[1]))
    selector.fit(X, y)
    univariate_scores = dict(zip(X.columns, selector.scores_))
    
    # Normalize scores to [0, 1] and aggregate
    def normalize_scores(scores):
        scores_series = pd.Series(scores)
        return (scores_series - scores_series.min()) / (scores_series.max() - scores_series.min() + 1e-8)
    
    iv_norm = normalize_scores(iv_scores)
    rf_norm = normalize_scores(rf_scores)
    corr_norm = normalize_scores(corr_scores)
    uni_norm = normalize_scores(univariate_scores)
    
    # Average rank
    ranks = pd.DataFrame({
        'feature': X.columns,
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

