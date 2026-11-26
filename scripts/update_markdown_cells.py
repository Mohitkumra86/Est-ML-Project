import json

with open('notebooks/AQI_Forecasting.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 59
cell_59_text = """---
## Section 25: Phase 4 Technical Audit & Validation Performance Report

### 1. LSTM Residual Modeling Performance (Validation Set, $n = 186$)

The LSTM residual model predicts $\\hat{e}_t$ (the ARIMA forecast error), **not** the final AQI value. The metrics below measure how well the LSTM captures residual structure, evaluated on the 186 validation dates covered by $L = 14$ windowing.

| Metric | Description | Value |
|---|---|---|
| **LSTM Residual MAE** | Mean absolute LSTM prediction error on ARIMA residuals | **24.201** AQI units |
| **LSTM Residual RMSE** | Root mean squared LSTM prediction error on ARIMA residuals | **39.787** AQI units |
| **Residual $R^2$ (Full Val, $n = 186$)** | Fraction of ARIMA residual variance explained by the LSTM | **0.3233** (32.33%) |

#### Reference: ARIMA Residual Statistics on the Same 186 Dates
For reference, the ARIMA out-of-sample residuals $e_t = y_t - \\hat{y}_t^{\\text{ARIMA}}$ on these same 186 validation dates have:
- **ARIMA Residual RMSE:** $\\sqrt{\\text{mean}(e_t^2)}$ = **48.381**
- **ARIMA Residual MAE:** $\\text{mean}(|e_t|)$ = **32.642**

The LSTM captures ~32.3% of the variance in $e_t$, reducing residual RMSE from 48.381 to 39.787.

---

### 2. Methodological & Leakage-Safety Audit Checklist
- [x] **Sequence Counts Verified:** Train = 1,208 (10 missing target dates excluded), Val = 186, Test = 187 sequences for $L = 14$.
- [x] **Temporal Causality Verified:** All 15 input features are lag$\\ge$1 or shifted-rolling or deterministic calendar quantities. Zero causality violations.
- [x] **Residual-Date-ARIMA Alignment Verified:** Residuals generated only on dates with valid observed AQI targets.
- [x] **Train-Only Scaler Fitting:** `StandardScaler` parameters match a fresh fit on training data only ($\\mu = -0.614, \\sigma = 52.014$).
- [x] **No Split Boundary Crossing:** Sequences of length $L = 14$ constructed strictly within split partitions.
- [x] **Test Partition Integrity Preserved:** Hyperparameter tuning conducted strictly on validation partition.
- [x] **No Cross-Partition Target Leakage:** Zero overlap between training, validation, and test sequence targets.
- [x] **Metrics Computed in AQI Units:** Validation metrics computed after `inverse_transform` to original AQI units.
"""

nb['cells'][59]['source'] = [line + '\n' for line in cell_59_text.strip().split('\n')]

# Cell 66
cell_66_text = """---
## Section 29: Final Results, Model Comparison & Honest Assessment

### 1. Three-Model Performance on Identical Dates

> **⚠️ Critical Distinction: Common-Date Comparison vs. Phase 3 Full-Period Metrics:**  
> The three models are compared below on **strictly identical common dates** ($n = 186$ for validation, $n = 187$ for test) following the 13-day receptive field burn-in ($L = 14$) required by the LSTM architectures.  
> The ARIMA metrics in this table ($\\text{Val RMSE} = 48.381, \\text{Test RMSE} = 37.399$) represent performance on these exact common dates, and must be distinguished from the Phase 3 full-period ARIMA baseline ($\\text{Val RMSE} = 47.916$ on $n=199$, $\\text{Test RMSE} = 38.389$ on $n=200$).

#### Validation Set ($n = 186$ common dates, 2019-06-12 to 2019-12-14)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 32.642 | 48.381 | 0.8559 | 16.82% |
| **Standalone LSTM** | **24.119** | **36.240** | **0.9191** | 13.03% |
| **Hybrid ARIMA-LSTM** | 24.201 | 39.787 | 0.9025 | **12.26%** |

#### Untouched Test Set ($n = 187$ common dates, 2019-12-28 to 2020-07-01)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 28.811 | 37.399 | 0.8533 | 17.27% |
| **Standalone LSTM** | **21.861** | **28.900** | **0.9124** | 13.89% |
| **Hybrid ARIMA-LSTM** | 22.200 | 30.292 | 0.9037 | **13.45%** |

---

### 2. Key Finding: The Standalone Multivariate LSTM Decisively Outperforms Both Models on Untouched Test Data

> **⚠️ Honest Assessment:**  
> On the untouched test set, the **Standalone Multivariate LSTM** achieves the highest generalization accuracy across MAE, RMSE, and $R^2$:
> - **Standalone Multivariate LSTM** achieves the lowest RMSE of **28.900** (a **-22.73% error reduction** vs. ARIMA, and **-4.59%** vs. Hybrid) and lowest MAE of **21.861** (**-24.12% vs. ARIMA**), explaining **91.24%** of the variance in next-day AQI.
> - **Hybrid ARIMA-LSTM** achieves an RMSE of **30.292** (**-19.00% vs. ARIMA**) and an MAE of **22.200** (**-22.95% vs. ARIMA**), explaining **90.37%** of the variance and achieving the lowest MAPE (**13.45%**).
> - Both neural architectures vastly surpass the linear ARIMA baseline (RMSE 37.399, MAE 28.811).

#### Day-by-Day Accuracy Analysis:
- **Validation Set ($n=186$ common days):**
  - Standalone LSTM outperforms ARIMA on **116 out of 186 days (62.4%)**.
  - Hybrid ARIMA-LSTM outperforms ARIMA on **121 out of 186 days (65.1%)**.
  - Standalone LSTM has lower error than Hybrid on **91 out of 186 days (48.9%)**.
- **Test Set ($n=187$ common days):**
  - Standalone LSTM outperforms ARIMA on **116 out of 187 days (62.0%)**.
  - Hybrid ARIMA-LSTM outperforms ARIMA on **111 out of 187 days (59.4%)**.
  - Standalone LSTM has lower error than Hybrid on **95 out of 187 days (50.8%)**.

---

### 3. Recommendations
1. **Production Deployment:** Deploy the **Standalone Multivariate LSTM** for operational next-day air quality forecasting, given its end-to-end simplicity, lowest RMSE (28.900), lowest MAE (21.861), highest $R^2$ (0.9124), and absence of two-stage error cascading.
2. **Benchmark Interpretability:** Maintain **ARIMA(2,1,1)** as a parsimonious baseline during sensor telemetry dropouts.
3. **Academic Value:** The hybrid architecture demonstrates how neural residual modeling effectively compensates for linear autoregressive shortfalls during volatile seasonal transitions.
"""

nb['cells'][66]['source'] = [line + '\n' for line in cell_66_text.strip().split('\n')]

# Cell 67
cell_67_text = """---
# ==============================================================================
# SECTION 30: ACADEMIC CONCLUSIONS, LIMITATIONS, FUTURE SCOPE & REFERENCES
# ==============================================================================

## 1. Academic & Technical Conclusions

This research implemented a rigorous, leakage-safe empirical investigation into next-day Air Quality Index (AQI) forecasting, comparing classical statistical time-series modeling ($\\text{ARIMA}$), end-to-end deep recurrent architectures (**Standalone Multivariate LSTM**), and additive two-stage decomposition (**Hybrid ARIMA-LSTM**).

### Core Empirical Findings:
1. **The Standalone Multivariate LSTM is the Decisive Winner on Untouched Test Data:**  
   The Standalone Multivariate LSTM achieved the strongest generalization accuracy across RMSE, MAE, and $R^2$ on the untouched test period ($n = 187$ common dates):
   - **Standalone Multivariate LSTM:**
     - **RMSE:** $\\mathbf{28.900}$ AQI units ($\\mathbf{-22.73\\%}$ error reduction vs. ARIMA, $\\mathbf{-4.59\\%}$ vs. Hybrid)
     - **MAE:** $\\mathbf{21.861}$ AQI units ($\\mathbf{-24.12\\%}$ error reduction vs. ARIMA, lowest overall MAE)
     - **$R^2$:** $\\mathbf{0.9124}$ (explaining over $91.2\\%$ of total variance in daily AQI)
     - **MAPE:** $\\mathbf{13.89\\%}$
     - **Day-by-Day Win Rate:** Outperformed ARIMA on $116$ out of $187$ days ($62.0\\%$) and Hybrid on $95$ out of $187$ days ($50.8\\%$).
   - **Hybrid ARIMA-LSTM:**
     - **RMSE:** $\\mathbf{30.292}$ AQI units ($\\mathbf{-19.00\\%}$ error reduction vs. ARIMA)
     - **MAE:** $\\mathbf{22.200}$ AQI units ($\\mathbf{-22.95\\%}$ error reduction vs. ARIMA)
     - **$R^2$:** $\\mathbf{0.9037}$
     - **MAPE:** $\\mathbf{13.45\\%}$ (lowest overall MAPE)
     - **Day-by-Day Win Rate:** Outperformed ARIMA on $111$ out of $187$ days ($59.4\\%$).

2. **Validation and Comparative Dynamics:**  
   On the validation partition ($n = 186$):
   - Standalone LSTM achieved $\\text{RMSE} = 36.240$ (a $-25.09\\%$ reduction vs. ARIMA's $48.381$) and $R^2 = 0.9191$.
   - Hybrid model achieved $\\text{RMSE} = 39.787$ (a $-17.76\\%$ reduction vs. ARIMA) and $R^2 = 0.9025$.
   On the held-out test partition ($n = 187$):
   - Standalone LSTM outperforms Hybrid on RMSE ($28.900$ vs. $30.292$), MAE ($21.861$ vs. $22.200$), $R^2$ ($0.9124$ vs. $0.9037$), and daily win rate ($50.8\\%$).

3. **Methodological Post-Mortem on Model Dynamics:**  
   - **Direct Multivariate Ingestion:** The Standalone LSTM directly ingests 15 environmental features (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, rolling statistics) across its 14-day receptive field, learning complex non-linear photochemical mappings without depending on intermediate linear residuals.
   - **Single-Stage Optimization:** End-to-end gradient updates optimize the final forecast loss directly, avoiding the sequential error propagation inherent in two-stage residual decomposition.
   - **Structural Regime Break (COVID-19 Lockdown):** During the nationwide March–May 2020 lockdown (Mahato et al., 2020; Sharma et al., 2020), sharp declines in combustion markers were directly absorbed by the LSTM's multivariate feature channels.

4. **ARIMA(2,1,1) Remains an Exceptionally Parsimonious Operational Benchmark:**  
   With only 3 parameters estimated on univariate AQI data, $\\text{ARIMA}(2,1,1)$ achieved an out-of-sample test $R^2$ of $0.8533$ and RMSE of $37.399$ on common test dates (and $0.8605$ / $38.389$ on the full 200-day test period), proving to be an indispensable, robust fallback baseline for industrial monitoring systems during multi-pollutant sensor telemetry dropouts.

---

## 2. Comprehensive Scientific & Operational Limitations

To maintain academic rigor and intellectual honesty, the following constraints must be explicitly disclosed:

1. **Urban/Industrial CPCB Telemetry vs. Direct Refinery Fence-Line Data:**  
   The dataset comprises ambient observations from Delhi CPCB monitoring stations rather than dedicated fence-line optical or electrochemical sensors situated immediately along refinery battery limits. While Delhi encompasses substantial industrial activity (thermal power generation, brick kilns, manufacturing clusters, heavy freight corridors), pollutant dispersion patterns inside refinery zones differ due to specialized fugitive hydrocarbon leaks, flare stacks, and localized sulfur recovery units.
2. **Structural Break from the Global Pandemic:**  
   The test partition coincided with the March–May 2020 COVID-19 lockdown, during which significant empirical air quality shifts occurred across Indian cities (Mahato et al., 2020; Sharma et al., 2020). We frame this cautiously as an observed structural regime break in the time series rather than an isolated single-cause intervention, acknowledging that springtime meteorological dispersion also co-occurred. While this provided a stringent stress test of model robustness, it introduced distribution shift that challenged linear autoregressive persistence.
3. **Absence of Upper-Air Micro-Meteorological Covariates:**  
   The dataset lacked continuous boundary-layer meteorological variables, including planetary boundary-layer height (PBLH), vertical temperature inversion strength, atmospheric ventilation coefficients, mixing depth, and 3D wind velocity vectors. In refinery zones, ground-level concentrations are heavily dictated by whether stack plumes penetrate or become trapped beneath thermal inversion lids.
4. **1-Day Ahead Horizon Constraint:**  
   Forecasting was evaluated exclusively at a 1-day ahead horizon ($t+1$). Multi-step recursive forecasting ($t+3, t+7$) entails progressive error accumulation that would require sequence-to-sequence or direct multi-horizon forecasting frameworks.

---

## 3. Future Research & Development Directions

For subsequent operational deployment by environmental engineering units:

1. **Temporal Fusion Transformers (TFT) with Self-Attention:**  
   Deploying attention-based architectures would enable dynamic selection between linear trend features, cyclical seasonal harmonics, and multi-pollutant inputs while providing interpretable attention weights for refinery environmental compliance reporting.
2. **Coupling with Numerical Weather Prediction (NWP) & Dispersion Models:**  
   Integrating operational weather forecasts (e.g., WRF, ECMWF) and Gaussian/Eulerian dispersion models (AERMOD, CALPUFF) would provide physics-informed inductive bias, bridging statistical learning with atmospheric transport mechanics.
3. **Regime-Switching & Atmospheric Inversion Classifiers:**  
   Implementing a threshold autoregressive or Gaussian mixture regime-switching framework that dynamically transitions between calm/inversion regimes (where particulate accumulation dominates) and dispersive regimes (where advective transport clears the basin).
4. **Fence-Line Refinery Sensor Ingestion:**  
   Calibrating and transfer-learning the validated Standalone LSTM architecture on localized VOC (Volatile Organic Compounds), SO2, and TRS (Total Reduced Sulfur) optical sensors installed directly around refinery perimeters.

---

## 4. Formal Scholarly References

1. **Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M.** (2015). *Time Series Analysis: Forecasting and Control* (5th ed.). John Wiley & Sons.
2. **Central Pollution Control Board (CPCB).** (2014). *National Air Quality Index Report*. Ministry of Environment, Forest and Climate Change, Government of India, New Delhi.
3. **Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I.** (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics*, 6(1), 3–73.
4. **Hochreiter, S., & Schmidhuber, J.** (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
5. **Khashei, M., & Bijari, M.** (2010). An artificial neural network ($p, d, q$) model for timeseries forecasting. *Expert Systems with Applications*, 37(1), 479–489. https://doi.org/10.1016/j.eswa.2009.05.044
6. **Kwiatkowski, D., Phillips, P. C., Schmidt, P., & Shin, Y.** (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics*, 54(1-3), 159–178.
7. **Ljung, G. M., & Box, G. E. P.** (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303. https://doi.org/10.1093/biomet/65.2.297
8. **Rao, R.** (2020). *Air Quality Data in India (2015–2020)* [Data file and codebook]. Kaggle.
9. **Said, S. E., & Dickey, D. A.** (1984). Testing for unit roots in autoregressive-moving average models of unknown order. *Biometrika*, 71(3), 599–607.
10. **Zhang, G. P.** (2003). Time series forecasting using a hybrid ARIMA and neural network model. *Neurocomputing*, 50, 159–175. https://doi.org/10.1016/S0925-2312(01)00702-0
11. **Mahato, S., Pal, S., & Ghosh, K. G.** (2020). Effect of lockdown amid COVID-19 pandemic on air quality of the megacity Delhi, India. *Science of the Total Environment*, 730, 139086. https://doi.org/10.1016/j.scitotenv.2020.139086
12. **Sharma, S., Zhang, M., Anshika, Gao, J., Zhang, H., & Kota, S. H.** (2020). Effect of restricted emissions during COVID-19 on air quality in India. *Science of the Total Environment*, 728, 138878. https://doi.org/10.1016/j.scitotenv.2020.138878
"""

nb['cells'][67]['source'] = [line + '\n' for line in cell_67_text.strip().split('\n')]

# Save notebooks
for path in ['notebooks/AQI_Forecasting.ipynb', 'notebooks/AQI_Forecasting(2).ipynb', 'AQI_Forecasting(2).ipynb']:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

print('Updated and synced all notebooks successfully from script!')
