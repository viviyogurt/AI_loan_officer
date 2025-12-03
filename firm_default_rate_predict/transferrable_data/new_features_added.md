# New Features Added to features_metadata.csv - From Literature

## Summary
- **Total Features Before**: 67
- **Total Features After**: 91
- **New Features Added**: 24

---

## New Features by Category

### 1. Liquidity Ratios (LR) - Added 4 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **LR_05** | 现金资产比 | Cash to Total Assets | `bs_df['item2'] / (bs_df['item33'] + 1e-8)` |
| **LR_06** | 速动资产比 | Quick Assets to Total Assets | `(bs_df['item1'] - bs_df['item11']) / (bs_df['item33'] + 1e-8)` |
| **LR_07** | 流动资产比 | Current Assets to Total Assets | `bs_df['item1'] / (bs_df['item33'] + 1e-8)` |
| **LR_09** | 现金负债比 | Cash to Total Debt | `bs_df['item2'] / (bs_df['item57'] + 1e-8)` |

**Source**: Beaver (1996) Group IV & Industry Section

---

### 2. Leverage/Solvency Ratios (LS) - Added 5 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **LS_06** | 流动负债资产比 | Current Liabilities to Total Assets | `bs_df['item34'] / (bs_df['item33'] + 1e-8)` |
| **LS_07** | 流动负债流动资产比 | Current Liabilities to Current Assets | `bs_df['item34'] / (bs_df['item1'] + 1e-8)` |
| **LS_08** | 负权益指标 | Negative Equity Indicator | `(bs_df['item57'] > bs_df['item33']).astype(int)` |
| **LS_09** | 权益负债比 | Equity to Total Liabilities | `bs_df['item59'] / (bs_df['item57'] + 1e-8)` |
| **LS_12** | 付息债务结构比 | Interest-bearing Debt Ratio | `(bs_df['item35'] + bs_df['item51']) / (bs_df['item57'] + 1e-8)` |

**Source**: 
- LS_06: Beaver (1996) Group III
- LS_07: Ohlson (1980) CLCA
- LS_08: Ohlson (1980) OENEG
- LS_09: Shumway (2001) ME/TL (book version)
- LS_12: Industry Section

---

### 3. Profitability Ratios (PR) - Added 2 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **PR_07** | 净利润负债比 | Net Income to Total Debt | `pl_df['item22'] / (bs_df['item57'] + 1e-8)` |
| **PR_09** | 主营业务利润权益比 | Operating Profit to Net Worth | `pl_df['item7'] / (bs_df['item59'] + 1e-8)` |

**Source**: 
- PR_07: Beaver (1996) Group II
- PR_09: Industry Section

---

### 4. Cash Flow Ratios (CF) - Added 2 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **CF_05** | 经营现金流资产比 | Operating Cash Flow to Total Assets | `cf_df['item15'] / (bs_df['item33'] + 1e-8)` |
| **CF_06** | 经营现金流权益比 | Operating Cash Flow to Net Worth | `cf_df['item15'] / (bs_df['item59'] + 1e-8)` |

**Source**: Beaver (1996) Group I

---

### 5. Operating Efficiency Ratios (OE) - Added 7 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **OE_04** | 现金收入比 | Cash to Sales | `bs_df['item2'] / (pl_df['item3'] + 1e-8)` |
| **OE_05** | 应收账款收入比 | Accounts Receivable to Sales | `bs_df['item8'] / (pl_df['item3'] + 1e-8)` |
| **OE_06** | 存货收入比 | Inventory to Sales | `bs_df['item11'] / (pl_df['item3'] + 1e-8)` |
| **OE_07** | 速动资产收入比 | Quick Assets to Sales | `(bs_df['item1'] - bs_df['item11']) / (pl_df['item3'] + 1e-8)` |
| **OE_08** | 流动资产收入比 | Current Assets to Sales | `bs_df['item1'] / (pl_df['item3'] + 1e-8)` |
| **OE_09** | 营运资本收入比 | Working Capital to Sales | `(bs_df['item1'] - bs_df['item34']) / (pl_df['item3'] + 1e-8)` |
| **OE_10** | 权益收入比 | Net Worth to Sales | `bs_df['item59'] / (pl_df['item3'] + 1e-8)` |

**Source**: Beaver (1996) Group VI

---

### 6. Time-Series/Change Features (TS) - Added 4 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **TS_17** | 连续两年负利润指标 | Two-Year Negative Income Indicator | `((pl_df.groupby('clicode')['item22'] < 0).rolling(2).sum() >= 2).astype(int)` |
| **TS_18** | 净利润变化指数 | Net Income Change Index (CHIN) | `(pl_df.groupby('clicode')['item22'].diff()) / (pl_df.groupby('clicode')['item22'].abs() + pl_df.groupby('clicode')['item22'].shift(1).abs() + 1e-8)` |
| **TS_19** | 销售利润率变化率 | Sales Profit Margin Change Rate | `(pl_df.groupby('clicode')['item22'] / pl_df.groupby('clicode')['item3']).pct_change()` |
| **TS_20** | 应收账款周转率变化率 | Accounts Receivable Turnover Change Rate | `(pl_df.groupby('clicode')['item3'] / bs_df.groupby('clicode')['item8']).pct_change()` |

**Source**: 
- TS_17: Ohlson (1980) INTWO
- TS_18: Ohlson (1980) CHIN
- TS_19: Industry Section
- TS_20: Industry Section

---

## Features NOT Added (Require Market/Stock Data)

The following features from literature review were **NOT added** because they require market/stock data that is not available in our dataset:

1. **Market Equity to Total Liabilities** (ME/TL) - Requires stock market data
2. **Net Income over Market Value of Total Assets** (NIMTA) - Requires market value
3. **Total Liabilities over Market Value of Total Assets** (TLMTA) - Requires market value
4. **Excess Return** (EXRET) - Requires stock return data
5. **Relative Size** (RSIZE) - Requires market equity data
6. **Stock Return Volatility** (SIGMA) - Requires stock return data
7. **Cash over Market Value of Total Assets** (CASHMTA) - Requires market value
8. **Market-to-Book Ratio** (MB) - Requires market value
9. **Log Price per Share** (PRICE) - Requires stock price data

---

## Features NOT Added (Require Complex Calculations)

The following features were **NOT added** because they require operational expenditure data that may not be readily available:

1. **Cash Interval** - Requires operational expenditure data
2. **Defensive Interval** - Requires operational expenditure data
3. **No-Credit Interval** - Requires operational expenditure data

---

## Updated Feature Count by Category

| Category | Before | After | Added |
|----------|--------|-------|-------|
| Liquidity Ratios | 4 | 8 | +4 |
| Leverage/Solvency Ratios | 5 | 10 | +5 |
| Profitability Ratios | 6 | 8 | +2 |
| Cash Flow Ratios | 4 | 6 | +2 |
| Operating Efficiency Ratios | 3 | 10 | +7 |
| Classic Credit Scoring Models | 2 | 2 | 0 |
| Firm-specific Features | 12 | 12 | 0 |
| Loan Contract Features | 7 | 7 | 0 |
| Bank Relationship Features | 8 | 8 | 0 |
| Time-Series/Change Features | 16 | 20 | +4 |
| **TOTAL** | **67** | **91** | **+24** |

---

## Notes

1. All new features are properly grouped with existing features using the same prefix (LR_, LS_, PR_, CF_, OE_, TS_)
2. Feature IDs follow sequential numbering within each category
3. All formulas include error handling (`+ 1e-8` to avoid division by zero)
4. Data sources and required fields are clearly documented
5. Features requiring market data were excluded as they cannot be constructed from available financial statements

# New Features Added to feature_metadata.csv - From Prof. Su

## Summary
- **New Features Added**: 8 features
- **Categories**: Loan Contract Features (2), Leverage/Solvency Ratios (6)

---

## New Features by Category

### 1. Loan Contract Features (LC) - Added 2 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **LC_08** | 贷款利率 | Loan Interest Rate | `cont_df['baserate'] * (1 + cont_df['floatrange'] / 100)` |
| **LC_09** | 年度利息支出 | Annual Interest Expense | `cont_df['loansum_vch'] * cont_df['baserate'] * (1 + cont_df['floatrange'] / 100) / 100` |

**Description**:
- **LC_08**: 计算贷款的实际年化利率，考虑基准利率和浮动幅度
- **LC_09**: 计算新贷款的年度利息支出，用于评估企业的还息负担

**Source**: Prof. Su's recommendation

---

### 2. Leverage/Solvency Ratios (LS) - Added 6 features

| Feature ID | Chinese Name | English Name | Formula |
|------------|--------------|--------------|---------|
| **LS_10** | 贷款金额资产比 | Loan Amount to Total Assets | `cont_df['loansum'] / (bs_df['item33'] + 1e-8)` |
| **LS_13** | 假设贷款后新杠杆率 | Proposed Leverage Ratio After Loan | `(bs_df['item57'] + cont_df['loansum']) / (bs_df['item33'] + cont_df['loansum'] + 1e-8)` |
| **LS_14** | 杠杆率变化 | Change in Leverage Ratio | `新杠杆率 - 当前杠杆率` |
| **LS_15** | 新增利息支出 | New Loan Interest Expense | `cont_df['loansum_vch'] * cont_df['baserate'] * (1 + cont_df['floatrange'] / 100) / 100` |
| **LS_16** | 总利息支出 | Total Interest Expense | `新增利息支出 + 现有利息支出` |
| **LS_17** | 还息能力 | Interest Coverage Capacity | `总利息支出 / 主营业务收入净额` |

**Description**:
- **LS_10**: 衡量贷款金额相对于企业总资产的比例，反映贷款对企业资产结构的影响
- **LS_13**: 假设贷款通过后，企业的新杠杆率 = (现有负债 + 贷款金额) / (现有资产 + 贷款金额)
- **LS_14**: 衡量贷款对企业杠杆率的增量影响，正值表示杠杆率上升
- **LS_15**: 新贷款产生的年度利息支出
- **LS_16**: 包含新贷款和现有贷款的总利息支出
- **LS_17**: 衡量企业用营业收入覆盖总利息支出的能力，值越小表示还息能力越强

**Business Logic**:
- 这些特征帮助评估：如果贷款通过，企业的财务杠杆和还息负担会增加多少
- 例如：一个亿的贷款可能使杠杆率从50%上升到80%，需要评估企业是否有足够的还息能力

**Source**: Prof. Su's recommendation

---

## Updated Feature Count

| Category | Before | After | Added |
|----------|--------|-------|-------|
| Loan Contract Features | 7 | 9 | +2 |
| Leverage/Solvency Ratios | 10 | 16 | +6 |
| **TOTAL (Prof. Su)** | **17** | **25** | **+8** |

---

## Notes

1. **数据字段说明**：
   - `baserate`: 基准利率（需要从贷款合同数据中获取）
   - `floatrange`: 浮动幅度（需要从贷款合同数据中获取）
   - `loansum_vch`: 贷款金额（已存在于cont_firm_sample.csv）
   - `loansum`: 贷款金额（已存在于cont_firm_sample.csv）

2. **特征重要性**：
   - 这些特征专门用于评估**贷款申请时的风险**，而不是历史违约风险
   - 帮助银行决策：如果批准这笔贷款，企业的财务风险会增加多少

3. **计算逻辑**：
   - 贷款利率 = 基准利率 × (1 + 浮动幅度/100)，这是年化利率
   - 年度利息支出 = 贷款金额 × 贷款利率 / 100
   - 新杠杆率考虑了贷款会增加资产和负债两方面

4. **还息能力评估**：
   - 还息能力 = (新增利息 + 现有利息) / 销售收入
   - 这个比率越低，说明企业用营业收入覆盖利息支出的能力越强
