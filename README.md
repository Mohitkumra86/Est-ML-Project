# Hybrid ARIMA-LSTM Based Air Quality Index Forecasting
## Around Refinery Zones — Indian Oil Corporation (IOCL)

**EST Mini Project**

---

## Objective
Forecast Air Quality Index (AQI) using historical multivariate pollutant data with a hybrid ARIMA-LSTM approach.

## Project Structure
```
Est ml project/
├── data/
│   ├── raw/              # Original unmodified datasets
│   │   └── city_day.csv  # CPCB air quality data (2015–2020)
│   └── processed/        # Cleaned & transformed data
├── notebooks/
│   └── AQI_Forecasting.ipynb   # Main analysis notebook
├── models/               # Saved ARIMA, LSTM & hybrid models
├── visualizations/       # Plots, charts, figures
├── src/                  # Modular Python source package
│   ├── __init__.py           # Public package exports
│   ├── preprocessing.py      # Data loading, Delhi filtering, CO=0 audit, causal imputation
│   ├── feature_engineering.py# Causal lags, shifted rolling stats, cyclical encodings, selection
│   ├── decomposition.py      # Annual (365d) and weekly (7d) STL decomposition
│   ├── arima_model.py        # ADF/KPSS tests, ARIMA/SARIMA grid search, Kalman fitting, residuals
│   ├── lstm_model.py         # PyTorch LSTMResidualModel, masked sequences, ablation, training
│   ├── hybrid_model.py       # Hybrid ARIMA+LSTM integration & Standalone LSTM baseline
│   ├── evaluation.py         # MAE, RMSE, R2, MAPE, win rates, 3-model comparison
│   └── visualization.py      # STL, ARIMA, LSTM, and Phase 5 comparison plots
├── reports/              # Final reports & documentation
└── README.md
```

## Dataset
- **Source:** Kaggle — "Air Quality Data in India (2015–2020)" by Rohan Rao
- **Origin:** Central Pollution Control Board (CPCB)
- **Records:** 29,531 rows × 16 columns
- **Coverage:** 26 Indian cities, daily frequency

## Selected Features
PM2.5, PM10, NO2, SO2, CO, O3 → AQI (target)

## Methodology
1. Data Preprocessing & EDA
2. ARIMA Model (linear component)
3. LSTM Model (non-linear residuals)
4. Hybrid ARIMA-LSTM Combination
5. Evaluation (MAE, RMSE, MAPE, R²)

## Requirements
```
numpy
pandas
matplotlib
seaborn
scikit-learn
statsmodels
tensorflow / keras
```
