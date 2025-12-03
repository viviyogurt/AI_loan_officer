"""
Model evaluation module

Implements comprehensive evaluation metrics for credit risk models:
- AUC-ROC
- AUC-PR (Precision-Recall)
- KS Statistic (Kolmogorov-Smirnov)
- Gini Coefficient
- Precision, Recall, F1-Score
- Confusion Matrix
- Business metrics (Expected Loss, Loss Capture Rate)
"""

import pandas as pd
import numpy as np
import logging
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    confusion_matrix, classification_report, f1_score,
    precision_score, recall_score, roc_curve
)
from scipy.stats import ks_2samp
import src.config as config

logger = logging.getLogger(__name__)


def evaluate_models(models, X, y, threshold=0.5):
    """
    Evaluate all trained models
    
    Args:
        models: Dictionary of trained models
        X: Feature dataframe
        y: True labels
        threshold: Classification threshold (default: 0.5)
        
    Returns:
        dict: Evaluation results for each model
    """
    logger.info("Evaluating models...")
    
    results = {}
    
    for name, model in models.items():
        logger.info(f"\nEvaluating {name}...")
        
        # Get predictions
        if name == 'logistic':
            X_scaled = model['scaler'].transform(X)
            y_proba = model['model'].predict_proba(X_scaled)[:, 1]
        else:
            y_proba = model.predict_proba(X)[:, 1]
        
        y_pred = (y_proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = calculate_metrics(y, y_proba, y_pred)
        
        # Optimize threshold
        optimal_threshold = optimize_threshold(y, y_proba)
        metrics['optimal_threshold'] = optimal_threshold
        
        results[name] = metrics
        
        logger.info(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
        logger.info(f"  AUC-PR: {metrics['auc_pr']:.4f}")
        logger.info(f"  KS Statistic: {metrics['ks_statistic']:.4f}")
        logger.info(f"  Gini: {metrics['gini']:.4f}")
        logger.info(f"  Optimal Threshold: {optimal_threshold:.4f}")
    
    return results


def calculate_metrics(y_true, y_proba, y_pred):
    """
    Calculate comprehensive evaluation metrics
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        y_pred: Predicted labels (binary)
        
    Returns:
        dict: Dictionary of metrics
    """
    metrics = {}
    
    # AUC-ROC
    metrics['auc_roc'] = roc_auc_score(y_true, y_proba)
    
    # AUC-PR (better for imbalanced data)
    metrics['auc_pr'] = average_precision_score(y_true, y_proba)
    
    # KS Statistic
    metrics['ks_statistic'] = calculate_ks(y_true, y_proba)
    
    # Gini Coefficient
    metrics['gini'] = 2 * metrics['auc_roc'] - 1
    
    # Confusion Matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['confusion_matrix'] = {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    
    # Precision, Recall, F1
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
    
    # Type I and Type II Errors
    metrics['type_i_error'] = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Alarm Rate
    metrics['type_ii_error'] = fn / (fn + tp) if (fn + tp) > 0 else 0  # Miss Rate
    
    # Classification Report
    metrics['classification_report'] = classification_report(y_true, y_pred, output_dict=True)
    
    return metrics


def calculate_ks(y_true, y_proba):
    """
    Calculate Kolmogorov-Smirnov statistic
    
    KS statistic measures the maximum separation between the cumulative
    distribution functions of default and non-default probabilities.
    """
    default_proba = y_proba[y_true == 1]
    non_default_proba = y_proba[y_true == 0]
    
    if len(default_proba) == 0 or len(non_default_proba) == 0:
        return 0
    
    ks_stat, _ = ks_2samp(default_proba, non_default_proba)
    return ks_stat


def optimize_threshold(y_true, y_proba, metric='f1'):
    """
    Optimize classification threshold based on specified metric
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        metric: Metric to optimize ('f1', 'precision', 'recall', 'f1_precision_balance')
        
    Returns:
        float: Optimal threshold
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold = 0.5
    best_score = 0
    
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        
        if metric == 'f1':
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == 'precision':
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == 'recall':
            score = recall_score(y_true, y_pred, zero_division=0)
        elif metric == 'f1_precision_balance':
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            score = (prec + rec) / 2  # Balance between precision and recall
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        if score > best_score:
            best_score = score
            best_threshold = thresh
    
    return best_threshold


def calculate_business_metrics(y_true, y_proba, loan_amounts, lgd=0.45, threshold=0.5):
    """
    Calculate business-oriented metrics
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        loan_amounts: Loan amounts for each observation
        lgd: Loss Given Default (default: 45%)
        threshold: Classification threshold
        
    Returns:
        dict: Business metrics
    """
    y_pred = (y_proba >= threshold).astype(int)
    
    # Expected Loss
    expected_losses = y_proba * loan_amounts * lgd
    total_expected_loss = expected_losses.sum()
    
    # Actual Loss
    actual_losses = y_true * loan_amounts * lgd
    total_actual_loss = actual_losses.sum()
    
    # Loss Capture Rate (how much of actual loss we captured)
    captured_loss = (y_true * loan_amounts * (y_proba >= threshold) * lgd).sum()
    loss_capture_rate = captured_loss / total_actual_loss if total_actual_loss > 0 else 0
    
    # False positives cost (rejected good loans)
    false_positive_amount = ((y_pred == 1) & (y_true == 0) * loan_amounts).sum()
    
    metrics = {
        'total_expected_loss': total_expected_loss,
        'total_actual_loss': total_actual_loss,
        'loss_capture_rate': loss_capture_rate,
        'false_positive_amount': false_positive_amount,
        'expected_loss_per_loan': total_expected_loss / len(y_true),
        'actual_loss_per_loan': total_actual_loss / len(y_true)
    }
    
    return metrics


def plot_lift_chart(y_true, y_proba, n_bins=10):
    """
    Calculate lift chart data
    
    Lift shows how much better the model is compared to random selection
    """
    df = pd.DataFrame({'true': y_true, 'proba': y_proba})
    df['decile'] = pd.qcut(df['proba'], n_bins, labels=False, duplicates='drop')
    
    lift_data = df.groupby('decile').agg({
        'true': ['sum', 'count', 'mean']
    })
    lift_data.columns = ['defaults', 'total', 'default_rate']
    lift_data['lift'] = lift_data['default_rate'] / y_true.mean()
    lift_data['cumulative_lift'] = lift_data['lift'].cumsum()
    
    return lift_data

