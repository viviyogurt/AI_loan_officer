"""
Main pipeline orchestrator for Corporate Loan Default Rate Prediction

This script coordinates the entire machine learning pipeline:
1. Data loading
2. Target variable construction
3. Feature engineering
4. Feature selection
5. Model training
6. Model evaluation
7. Visualization and reporting
"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import src.config as config
from src.data_loader import load_data
from src.target_construction import construct_target_variable
from src.feature_engineering import construct_all_features
from src.feature_selection import select_features
from src.model import train_models, predict
from src.evaluation import evaluate_models
from src.visualization import generate_reports

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("project_run_firm.log")
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Main pipeline execution"""
    logger.info("=" * 80)
    logger.info("Starting Corporate Loan Default Rate Prediction Pipeline")
    logger.info("=" * 80)
    
    try:
        # Step 1: Load Data
        logger.info("\n[Step 1] Loading data from all sources...")
        data_dict = load_data()
        logger.info(f"Loaded {len(data_dict)} data sources")
        
        # Step 2: Construct Target Variable
        logger.info("\n[Step 2] Constructing target variable (default label)...")
        target_df = construct_target_variable(data_dict['cont_firm'])
        logger.info(f"Target variable constructed: {target_df['default'].sum()} defaults out of {len(target_df)} loans")
        
        # Step 3: Feature Engineering
        logger.info("\n[Step 3] Engineering features (financial ratios, firm characteristics, etc.)...")
        features_df = construct_all_features(data_dict)
        logger.info(f"Generated {features_df.shape[1]} features")
        
        # Step 4: Merge features with target
        logger.info("\n[Step 4] Merging features with target variable...")
        # TODO: Implement merge logic based on clicode and time windows
        
        # Step 5: Feature Selection
        logger.info("\n[Step 5] Selecting most important features...")
        selected_features = select_features(features_df, target_df)
        logger.info(f"Selected {len(selected_features)} features")
        
        # Step 6: Model Training
        logger.info("\n[Step 6] Training models...")
        models = train_models(features_df[selected_features], target_df)
        logger.info("Model training completed")
        
        # Step 7: Model Evaluation
        logger.info("\n[Step 7] Evaluating models...")
        evaluation_results = evaluate_models(models, features_df[selected_features], target_df)
        logger.info("Model evaluation completed")
        
        # Step 8: Generate Reports
        logger.info("\n[Step 8] Generating visualization reports...")
        generate_reports(models, evaluation_results, features_df[selected_features])
        logger.info("Reports generated")
        
        logger.info("\n" + "=" * 80)
        logger.info("Pipeline completed successfully!")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

