"""
Visualization and reporting module

Generates comprehensive visualizations and reports for:
- Model performance metrics
- Feature importance
- ROC curves
- Precision-Recall curves
- Lift charts
- SHAP values
- Confusion matrices
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path
import src.config as config
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, roc_auc_score

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def generate_reports(models, evaluation_results, X, y=None):
    """
    Generate all visualization reports
    
    Args:
        models: Dictionary of trained models
        evaluation_results: Dictionary of evaluation results
        X: Feature dataframe
        y: True labels (optional, for SHAP plots)
    """
    logger.info("Generating visualization reports...")
    
    output_dir = config.REPORTS_DIR
    
    # 1. Model comparison plot
    plot_model_comparison(evaluation_results, output_dir)
    
    # 2. ROC curves
    plot_roc_curves(models, X, y, output_dir)
    
    # 3. Feature importance plots
    plot_feature_importance(models, X, output_dir)
    
    # 4. Confusion matrices
    plot_confusion_matrices(models, X, y, output_dir)
    
    logger.info(f"Reports saved to {output_dir}")


def plot_model_comparison(evaluation_results, output_dir):
    """Plot comparison of model performance metrics"""
    metrics = ['auc_roc', 'auc_pr', 'ks_statistic', 'gini', 'f1_score']
    
    model_names = list(evaluation_results.keys())
    metric_values = {metric: [evaluation_results[name][metric] for name in model_names] 
                     for metric in metrics}
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = metric_values[metric]
        bars = ax.bar(model_names, values, color=sns.color_palette("husl", len(model_names)))
        ax.set_title(f'{metric.upper().replace("_", " ")}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score')
        ax.set_ylim([0, 1])
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom')
    
    # Remove empty subplot
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("Model comparison plot saved")


def plot_roc_curves(models, X, y, output_dir):
    """Plot ROC curves for all models"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for name, model in models.items():
        if name == 'logistic':
            X_scaled = model['scaler'].transform(X)
            y_proba = model['model'].predict_proba(X_scaled)[:, 1]
        else:
            y_proba = model.predict_proba(X)[:, 1]
        
        fpr, tpr, _ = roc_curve(y, y_proba)
        auc = roc_auc_score(y, y_proba)
        
        ax.plot(fpr, tpr, label=f'{name.upper()} (AUC = {auc:.3f})', linewidth=2)
    
    ax.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.500)', linewidth=1)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("ROC curves plot saved")


def plot_feature_importance(models, X, output_dir, top_n=20):
    """Plot feature importance for tree-based models"""
    tree_models = ['lgb', 'xgb', 'catboost']
    
    fig, axes = plt.subplots(len(tree_models), 1, figsize=(12, 6 * len(tree_models)))
    if len(tree_models) == 1:
        axes = [axes]
    
    for idx, name in enumerate(tree_models):
        if name not in models:
            continue
        
        model = models[name]
        importance = model.feature_importances_
        
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        ax = axes[idx]
        bars = ax.barh(range(len(importance_df)), importance_df['importance'], 
                      color=sns.color_palette("husl", len(importance_df)))
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'])
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(f'{name.upper()} Feature Importance (Top {top_n})', 
                    fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("Feature importance plot saved")


def plot_confusion_matrices(models, X, y, output_dir, threshold=0.5):
    """Plot confusion matrices for all models"""
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
    
    if n_models == 1:
        axes = [axes]
    
    for idx, (name, model) in enumerate(models.items()):
        if name == 'logistic':
            X_scaled = model['scaler'].transform(X)
            y_proba = model['model'].predict_proba(X_scaled)[:, 1]
        else:
            y_proba = model.predict_proba(X)[:, 1]
        
        y_pred = (y_proba >= threshold).astype(int)
        cm = confusion_matrix(y, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['Non-Default', 'Default'],
                   yticklabels=['Non-Default', 'Default'])
        axes[idx].set_title(f'{name.upper()} Confusion Matrix', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=10)
        axes[idx].set_xlabel('Predicted Label', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("Confusion matrices plot saved")


def plot_shap_values(model, X, output_dir, model_name='lgb', top_n=20):
    """
    Plot SHAP values for model interpretability
    
    Requires shap library: pip install shap
    """
    try:
        import shap
        
        logger.info(f"Generating SHAP plots for {model_name}...")
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        
        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values[1], X, show=False, max_display=top_n)
        plt.title(f'{model_name.upper()} SHAP Summary Plot', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_dir / f'shap_summary_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature importance from SHAP
        shap_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': np.abs(shap_values[1]).mean(axis=0)
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(shap_importance)), shap_importance['importance'],
                color=sns.color_palette("husl", len(shap_importance)))
        plt.yticks(range(len(shap_importance)), shap_importance['feature'])
        plt.xlabel('Mean |SHAP Value|', fontsize=12)
        plt.title(f'{model_name.upper()} SHAP Feature Importance', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(output_dir / f'shap_importance_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"SHAP plots saved for {model_name}")
        
    except ImportError:
        logger.warning("SHAP library not installed. Skipping SHAP plots. Install with: pip install shap")
    except Exception as e:
        logger.error(f"Error generating SHAP plots: {e}")

