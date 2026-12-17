# Time Series Forecasting: A Comparative Study of Statistical and Machine Learning Models

A compact experimental study comparing a **Seasonal Naive** baseline, a statistical **ARIMA** model, and a machine learning **XGBoost** regressor on hourly electricity-transformer oil temperature (`OT`) data from the **ETTh1** benchmark.

The project investigates two core questions:
1. **Horizon effect:** How does forecast horizon (`24` vs. `48` hours) affect forecasting error?
2. **Context window effect:** How does the amount of historical context (`24`, `48`, or `96` hours) affect model accuracy and runtime?

---


### 1. Dataset & Exploratory Analysis
- **Dataset:** `ETTh1.csv` from the [Electricity Transformer Temperature (ETT)](https://github.com/zhouhaoyi/ETDataset) benchmark.
- **Size & Range:** `17,420` hourly observations from `2016-07-01 00:00:00` to `2018-06-26 19:00:00`, `8` columns (`date`, `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT`), `0` missing values, and `0` duplicate rows.
- **Target Variable:** `OT` (Oil Temperature), univariate forecasting (`mean = 13.32`, `std = 8.57`, `min = -4.08`, `median = 11.40`, `max = 46.01`).
- **Stationarity Check (ADF Test on `OT`):** ADF statistic = `-3.4880`, p-value = `0.008302` (rejects the unit-root null hypothesis at the 5% significance level).

### 2. Train/Test Split
- **Train (80%):** `13,936` observations (through `2018-02-01 15:00:00`).
- **Test (20%):** `3,484` observations (starting `2018-02-01 16:00:00`).
- No shuffling is applied; every forecast block uses only observations available prior to that block.

### 3. Models & Experimental Setup
Evaluated across **non-overlapping test blocks** for horizons `H ∈ {24, 48}` hours and historical context windows `W ∈ {24, 48, 96}` hours:

- **Seasonal Naive:** Repeats the most recent 24-hour daily cycle (`SEASONAL_PERIOD = 24`).
- **ARIMA:** `ARIMA(order=(2, 1, 2), enforce_stationarity=False, enforce_invertibility=False)` fit on the most recent `W` hours before each test block.
- **XGBoost:** `XGBRegressor` (`n_estimators=250`, `max_depth=4`, `learning_rate=0.04`, `subsample=0.9`, `colsample_bytree=0.9`, `random_state=42`) trained on lagged windows of size `W` using up to `W × 20` recent observations, predicting `H` steps recursively.

**Evaluation Metrics:** Mean Absolute Error (`MAE`), Root Mean Squared Error (`RMSE`), and average forecast-block runtime (`seconds`).

---

## Results

Results are saved in [results/model_comparison.csv](results/model_comparison.csv).

### 24-Hour Forecast Horizon (`3,480` evaluated observations)

| Model | Window (h) | MAE | RMSE | Avg Block Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | **24** | **1.5180** | **2.1189** | 0.4076 |
| XGBoost | 96 | 1.5317 | 2.2045 | 1.1501 |
| XGBoost | 48 | 1.5808 | 2.2348 | 0.5956 |
| ARIMA | 96 | 1.7103 | 2.2868 | 0.0665 |
| Seasonal Naive | 24 / 48 / 96 | 1.7144 | 2.2374 | 0.00002 |
| ARIMA | 48 | 1.8336 | 2.4460 | 0.0678 |
| ARIMA | 24 | 7.1167 | 110.6241 | 0.0671 |

### 48-Hour Forecast Horizon (`3,456` evaluated observations)

| Model | Window (h) | MAE | RMSE | Avg Block Runtime (s) |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | **48** | **1.8953** | 2.5907 | 0.6164 |
| **XGBoost** | **24** | 1.8968 | **2.5508** | 0.3981 |
| XGBoost | 96 | 2.0081 | 2.7596 | 1.1597 |
| ARIMA | 96 | 2.0492 | 2.6471 | 0.0684 |
| Seasonal Naive | 24 / 48 / 96 | 2.0685 | 2.6711 | 0.00002 |
| ARIMA | 48 | 2.2183 | 2.8060 | 0.0540 |
| ARIMA | 24 | 7913.4183 | 202210.8964 | 0.0498 |

---

## Key Findings

1. **Best Overall Accuracy:** **XGBoost** achieved the lowest `MAE` and `RMSE` at both horizons (`MAE = 1.5180`, `RMSE = 2.1189` at 24h with a 24h window; `MAE = 1.8953` at 48h with a 48h window and `RMSE = 2.5508` with a 24h window).
2. **Effect of Forecast Horizon:** Increasing the horizon from `24` to `48` hours increased error across all models (e.g., best XGBoost `MAE` rose from `1.5180` to `1.8953`, and Seasonal Naive `MAE` rose from `1.7144` to `2.0685`), reflecting greater uncertainty and recursive error accumulation over longer horizons.
3. **Effect of Historical Window:**
   - **ARIMA** was highly sensitive to context length: a `24`-hour window was too short to stably estimate `ARIMA(2, 1, 2)` without stationarity/invertibility enforcement, leading to convergence warnings and extreme numerical blow-ups (`RMSE = 110.62` at 24h, `202,210.90` at 48h). Increasing the window to `96` hours stabilized ARIMA and allowed it to slightly beat Seasonal Naive on `MAE`.
   - **XGBoost** did not improve monotonically with larger windows; `24`-hour and `48`-hour windows outperformed the `96`-hour window, likely because larger lag feature vectors increase model complexity and recursive error propagation.
   - **Seasonal Naive** is invariant to the window parameter since it always repeats the last `24`-hour cycle.
4. **Accuracy vs. Runtime Trade-off:** **XGBoost** was the most accurate but also the slowest (`0.40–1.16 s` per block). **Seasonal Naive** ran virtually instantaneously (`~0.00002 s` per block) while remaining a strong baseline.

