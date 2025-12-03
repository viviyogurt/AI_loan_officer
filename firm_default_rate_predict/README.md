# Corporate Loan Default Rate Prediction

A comprehensive machine learning pipeline for predicting corporate loan defaults using financial ratios, firm characteristics, and loan contract information.

## Project Structure

```
firm_default_rate_predict/
├── code/
│   ├── main.py                    # Main pipeline orchestrator
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py              # Configuration
│   │   ├── data_loader.py         # Load all data sources
│   │   ├── target_construction.py # Define default label
│   │   ├── feature_engineering.py # Construct all ratios & features
│   │   ├── feature_selection.py   # Feature selection methods
│   │   ├── model.py               # Model training & prediction
│   │   ├── evaluation.py          # Model evaluation metrics
│   │   └── visualization.py       # Plots & reports
│   ├── notebooks/
│   │   ├── 01_EDA.ipynb           # Exploratory data analysis
│   │   ├── 02_Feature_Engineering.ipynb
│   │   ├── 03_Feature_Selection.ipynb
│   │   └── 04_Model_Training.ipynb
│   └── requirements.txt
├── data/
│   └── AI_training_firm_sample/
│       ├── balsheet_sample.csv
│       ├── cashflow_sample.csv
│       ├── cont_firm_sample.csv
│       ├── deposit_sample.csv
│       ├── firm_info_sample.csv
│       └── profit_sample.csv
├── output/
│   ├── features/                  # Generated feature files
│   ├── models/                    # Trained model files
│   └── reports/                   # Visualization reports
└── README.md
```

## Features

### Financial Ratios
- **Liquidity Ratios**: Current Ratio, Quick Ratio, Cash Ratio, Working Capital/TA
- **Leverage Ratios**: Debt/Assets, Equity Multiplier, Interest Coverage
- **Profitability Ratios**: ROA, ROE, Operating Margin, Net Margin
- **Efficiency Ratios**: Asset Turnover, AR Turnover, Inventory Turnover
- **Cash Flow Ratios**: OCF/Debt, OCF/Revenue, Free Cash Flow/TA

### Classic Credit Scoring Models
- **Altman Z-Score**: For bankruptcy prediction
- **Ohlson O-Score**: For default probability

### Additional Features
- Firm characteristics (age, industry, management quality)
- Loan contract features (amount, term, guarantee type)
- Bank relationship features (deposit patterns)
- Time-series trend features (year-over-year changes)

## Installation

1. Clone or navigate to the project directory:
```bash
cd /Users/yogurtemily/Downloads/Project-LoanOfficier/Code/remote/firm_default_rate_predict
```

2. Install dependencies:
```bash
pip install -r code/requirements.txt
```

## Usage

### Running the Full Pipeline

```bash
cd code
python main.py
```

The pipeline will:
1. Load all data sources
2. Construct target variable (default label)
3. Engineer features (financial ratios, etc.)
4. Select most important features
5. Train multiple models (LightGBM, XGBoost, CatBoost, Logistic Regression)
6. Evaluate models
7. Generate visualization reports

### Running Individual Components

You can also import and use individual modules:

```python
from src.data_loader import load_data
from src.feature_engineering import construct_all_features
from src.model import train_models

# Load data
data_dict = load_data()

# Construct features
features = construct_all_features(data_dict)

# Train models
models = train_models(X, y)
```

## Configuration

Edit `code/src/config.py` to customize:
- Default definition parameters
- Feature selection thresholds
- Model hyperparameters
- Output directories

## Model Evaluation Metrics

The pipeline evaluates models using:
- **AUC-ROC**: Area under ROC curve
- **AUC-PR**: Area under Precision-Recall curve (better for imbalanced data)
- **KS Statistic**: Kolmogorov-Smirnov statistic
- **Gini Coefficient**: 2 × AUC-ROC - 1
- **Precision, Recall, F1-Score**
- **Business Metrics**: Expected Loss, Loss Capture Rate

## Output

All outputs are saved to the `output/` directory:
- `output/models/`: Trained model files (.pkl)
- `output/reports/`: Visualization plots (ROC curves, feature importance, etc.)
- `output/features/`: Processed feature files

## Data Requirements

The pipeline expects the following CSV files in `data/AI_training_firm_sample/`:
- `balsheet_sample.csv`: Balance sheet data
- `cashflow_sample.csv`: Cash flow statement data
- `profit_sample.csv`: Profit & loss statement data
- `cont_firm_sample.csv`: Loan contract data
- `firm_info_sample.csv`: Firm information
- `deposit_sample.csv`: Deposit transaction data

## Notes

- The pipeline handles missing values and class imbalance automatically
- Feature selection uses ensemble methods combining IV, tree importance, and statistical tests
- Models are saved automatically for future use
- All visualizations are generated automatically

## References

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy.
- Ohlson, J. A. (1980). Financial ratios and the probabilistic prediction of bankruptcy.
- Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008). In search of distress risk.

