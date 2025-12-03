"""
Model training and prediction module

Implements multiple machine learning models for default prediction:
- LightGBM
- XGBoost
- CatBoost
- Logistic Regression (baseline)
- Ensemble methods
"""

import pandas as pd
import numpy as np
import logging
import pickle
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import src.config as config

logger = logging.getLogger(__name__)


def train_models(X, y, models_to_train=None):
    """
    Train multiple models for default prediction
    
    Args:
        X: Feature dataframe
        y: Target variable
        models_to_train: List of model names to train (default: all)
        
    Returns:
        dict: Dictionary of trained models
    """
    logger.info("Starting model training...")
    
    if models_to_train is None:
        models_to_train = ['lgb', 'xgb', 'catboost', 'logistic']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    
    logger.info(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")
    logger.info(f"Training default rate: {y_train.mean():.2%}, Test default rate: {y_test.mean():.2%}")
    
    models = {}
    
    # Identify categorical features
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Train LightGBM
    if 'lgb' in models_to_train:
        logger.info("Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(**config.LIGHTGBM_PARAMS)
        lgb_model.fit(
            X_train, y_train,
            categorical_feature=categorical_features if categorical_features else 'auto',
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)]
        )
        models['lgb'] = lgb_model
        logger.info("LightGBM training completed")
    
    # Train XGBoost
    if 'xgb' in models_to_train:
        logger.info("Training XGBoost...")
        xgb_model = XGBClassifier(**config.XGBOOST_PARAMS)
        xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        models['xgb'] = xgb_model
        logger.info("XGBoost training completed")
    
    # Train CatBoost
    if 'catboost' in models_to_train:
        logger.info("Training CatBoost...")
        cat_model = CatBoostClassifier(**config.CATBOOST_PARAMS)
        cat_model.fit(
            X_train, y_train,
            cat_features=categorical_features,
            eval_set=(X_test, y_test),
            verbose=False
        )
        models['catboost'] = cat_model
        logger.info("CatBoost training completed")
    
    # Train Logistic Regression (baseline)
    if 'logistic' in models_to_train:
        logger.info("Training Logistic Regression...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        lr_model = LogisticRegression(
            class_weight=config.CLASS_WEIGHT,
            random_state=config.RANDOM_STATE,
            max_iter=1000
        )
        lr_model.fit(X_train_scaled, y_train)
        models['logistic'] = {'model': lr_model, 'scaler': scaler}
        logger.info("Logistic Regression training completed")
    
    # Save models
    save_models(models)
    
    return models


def predict(models, X, model_name=None):
    """
    Make predictions using trained models
    
    Args:
        models: Dictionary of trained models
        X: Feature dataframe
        model_name: Specific model to use (default: use all)
        
    Returns:
        dict: Dictionary of predictions for each model
    """
    predictions = {}
    
    if model_name:
        models_to_use = [model_name]
    else:
        models_to_use = models.keys()
    
    for name in models_to_use:
        if name == 'logistic':
            scaler = models[name]['scaler']
            X_scaled = scaler.transform(X)
            predictions[name] = models[name]['model'].predict_proba(X_scaled)[:, 1]
        else:
            predictions[name] = models[name].predict_proba(X)[:, 1]
    
    return predictions


def cross_validate_model(X, y, model_name='lgb', cv_folds=None):
    """
    Perform cross-validation for a specific model
    
    Args:
        X: Feature dataframe
        y: Target variable
        model_name: Model to evaluate
        cv_folds: Number of CV folds (default: config.CV_FOLDS)
        
    Returns:
        dict: Cross-validation results
    """
    if cv_folds is None:
        cv_folds = config.CV_FOLDS
    
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE)
    
    # Select model
    if model_name == 'lgb':
        model = lgb.LGBMClassifier(**config.LIGHTGBM_PARAMS)
    elif model_name == 'xgb':
        model = XGBClassifier(**config.XGBOOST_PARAMS)
    elif model_name == 'catboost':
        model = CatBoostClassifier(**config.CATBOOST_PARAMS)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    
    results = {
        'mean_auc': scores.mean(),
        'std_auc': scores.std(),
        'scores': scores.tolist()
    }
    
    logger.info(f"{model_name} CV Results: AUC = {results['mean_auc']:.4f} (+/- {results['std_auc']:.4f})")
    
    return results


def save_models(models, output_dir=None):
    """Save trained models to disk"""
    if output_dir is None:
        output_dir = config.MODELS_DIR
    
    for name, model in models.items():
        if name == 'logistic':
            # Save model and scaler separately
            with open(output_dir / f'{name}_model.pkl', 'wb') as f:
                pickle.dump(model['model'], f)
            with open(output_dir / f'{name}_scaler.pkl', 'wb') as f:
                pickle.dump(model['scaler'], f)
        else:
            with open(output_dir / f'{name}_model.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        logger.info(f"Saved {name} model to {output_dir / f'{name}_model.pkl'}")


def load_models(model_dir=None):
    """Load trained models from disk"""
    if model_dir is None:
        model_dir = config.MODELS_DIR
    
    models = {}
    
    # Try to load each model
    for name in ['lgb', 'xgb', 'catboost', 'logistic']:
        model_path = model_dir / f'{name}_model.pkl'
        if model_path.exists():
            with open(model_path, 'rb') as f:
                models[name] = pickle.load(f)
            
            # Load scaler for logistic regression
            if name == 'logistic':
                scaler_path = model_dir / f'{name}_scaler.pkl'
                if scaler_path.exists():
                    with open(scaler_path, 'rb') as f:
                        models[name] = {'model': models[name], 'scaler': pickle.load(f)}
            
            logger.info(f"Loaded {name} model from {model_path}")
    
    return models

