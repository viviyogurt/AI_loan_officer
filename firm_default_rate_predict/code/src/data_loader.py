"""
Data loading module

Loads all data sources required for corporate loan default prediction:
- Balance sheet data
- Cash flow statements
- Profit & loss statements
- Loan contracts
- Firm information
- Deposit transactions
"""

import pandas as pd
import logging
import src.config as config

logger = logging.getLogger(__name__)


def load_data():
    """
    Load all data sources from CSV files
    
    Returns:
        dict: Dictionary containing all loaded dataframes with keys:
            - 'balsheet': Balance sheet data
            - 'cashflow': Cash flow statement data
            - 'profit': Profit & loss statement data
            - 'cont_firm': Loan contract data
            - 'firm_info': Firm information data
            - 'deposit': Deposit transaction data
    """
    data_dict = {}
    
    try:
        # Load Balance Sheet
        logger.info(f"Loading balance sheet data from {config.BALSHEET_PATH}")
        data_dict['balsheet'] = pd.read_csv(
            config.BALSHEET_PATH,
            encoding=config.DATA_ENCODING,
            low_memory=False
        )
        logger.info(f"Loaded {len(data_dict['balsheet'])} balance sheet records")
        
        # Load Cash Flow Statement
        logger.info(f"Loading cash flow data from {config.CASHFLOW_PATH}")
        data_dict['cashflow'] = pd.read_csv(
            config.CASHFLOW_PATH,
            encoding=config.DATA_ENCODING,
            low_memory=False
        )
        logger.info(f"Loaded {len(data_dict['cashflow'])} cash flow records")
        
        # Load Profit & Loss Statement
        logger.info(f"Loading profit & loss data from {config.PROFIT_PATH}")
        data_dict['profit'] = pd.read_csv(
            config.PROFIT_PATH,
            encoding=config.DATA_ENCODING,
            low_memory=False
        )
        logger.info(f"Loaded {len(data_dict['profit'])} profit & loss records")
        
        # Load Loan Contracts
        logger.info(f"Loading loan contract data from {config.CONT_FIRM_PATH}")
        data_dict['cont_firm'] = pd.read_csv(
            config.CONT_FIRM_PATH,
            encoding=config.DATA_ENCODING,
            low_memory=False
        )
        logger.info(f"Loaded {len(data_dict['cont_firm'])} loan contracts")
        
        # Load Firm Information
        logger.info(f"Loading firm information from {config.FIRM_INFO_PATH}")
        data_dict['firm_info'] = pd.read_csv(
            config.FIRM_INFO_PATH,
            encoding=config.DATA_ENCODING,
            low_memory=False
        )
        logger.info(f"Loaded {len(data_dict['firm_info'])} firm records")
        
        # Load Deposit Data
        logger.info(f"Loading deposit data from {config.DEPOSIT_PATH}")
        data_dict['deposit'] = pd.read_csv(
            config.DEPOSIT_PATH,
            encoding=config.DATA_ENCODING,
            low_memory=False
        )
        logger.info(f"Loaded {len(data_dict['deposit'])} deposit transactions")
        
        return data_dict
        
    except FileNotFoundError as e:
        logger.error(f"Data file not found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


def validate_data(data_dict):
    """
    Validate loaded data for completeness and quality
    
    Args:
        data_dict: Dictionary of dataframes
        
    Returns:
        bool: True if validation passes
    """
    required_keys = ['balsheet', 'cashflow', 'profit', 'cont_firm', 'firm_info', 'deposit']
    
    for key in required_keys:
        if key not in data_dict:
            logger.error(f"Missing required data source: {key}")
            return False
        if data_dict[key] is None or len(data_dict[key]) == 0:
            logger.error(f"Empty data source: {key}")
            return False
    
    logger.info("Data validation passed")
    return True

