"""
Test script for data preprocessing module
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import load_data
from src.target_construction import construct_target_variable
from src.feature_engineering import construct_all_features
from src.data_preprocessing import preprocess_data, DataPreprocessor
import src.config as config
import pandas as pd
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Test data preprocessing pipeline"""
    logger.info("=" * 80)
    logger.info("TESTING DATA PREPROCESSING MODULE")
    logger.info("=" * 80)
    
    # Load data
    logger.info("\n[1] Loading data...")
    data_dict = load_data()
    
    # Construct features
    logger.info("\n[2] Constructing features...")
    features_df = construct_all_features(data_dict)
    logger.info(f"  Features shape: {features_df.shape}")
    
    # Construct target
    logger.info("\n[3] Constructing target...")
    target_df = construct_target_variable(data_dict['cont_firm'])
    
    # Merge features with target (simplified version)
    logger.info("\n[4] Merging features with target...")
    # Use a simple merge for testing
    if 'clicode' in features_df.columns and 'clicode' in target_df.columns:
        merged = pd.merge(
            features_df.groupby('clicode').first().reset_index(),
            target_df[['clicode', 'default']].groupby('clicode').first().reset_index(),
            on='clicode',
            how='inner'
        )
        exclude_cols = ['clicode', 'repdate']
        feature_cols = [c for c in merged.columns if c not in exclude_cols + ['default']]
        X = merged[feature_cols].copy()
        y = merged['default'].copy()
        logger.info(f"  Merged shape: {X.shape}")
    else:
        logger.error("Cannot merge: missing clicode column")
        return
    
    # Run preprocessing
    logger.info("\n[5] Running data preprocessing...")
    X_processed, y_processed, preprocessor = preprocess_data(
        X, 
        y,
        missing_threshold=config.PREPROCESSING_MISSING_THRESHOLD
    )
    
    # Generate report
    logger.info("\n[6] Generating preprocessing report...")
    report_path = config.PREPROCESSING_REPORTS_DIR / 'preprocessing_report.txt'
    report_text = preprocessor.generate_report(output_path=report_path)
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("PREPROCESSING SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Original features: {X.shape[1]}")
    logger.info(f"Processed features: {X_processed.shape[1]}")
    logger.info(f"Features removed: {X.shape[1] - X_processed.shape[1]}")
    logger.info(f"Winsorized columns: {len(preprocessor.preprocessing_report.get('winsorization', {}).get('columns_winsorized', []))}")
    logger.info(f"\nReport saved to: {report_path}")
    
    # Show sample of winsorized columns
    winsorized_cols = [col for col in X_processed.columns if config.PREPROCESSING_WINSORIZE_SUFFIX in col]
    if winsorized_cols:
        logger.info(f"\nSample winsorized columns (first 5):")
        for col in winsorized_cols[:5]:
            logger.info(f"  - {col}")
    
    logger.info("\n" + "=" * 80)
    logger.info("TEST COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)

if __name__ == "__main__":
    main()

