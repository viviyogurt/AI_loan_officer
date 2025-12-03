# Project 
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
│   ├── features/
│   ├── models/
│   └── reports/
└── README.md