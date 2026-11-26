import json

NOTEBOOK_PATH = 'notebooks/AQI_Forecasting.ipynb'

with open(NOTEBOOK_PATH, 'r') as f:
    nb = json.load(f)

# Helper function
def make_cell(cell_type, source):
    lines = [line + '\n' for line in source.split('\n')]
    if lines and lines[-1] == '\n':
        lines[-1] = ''
    cell = {'cell_type': cell_type, 'metadata': {}, 'source': lines}
    if cell_type == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
    return cell

# 1. Update Cell 0 with comprehensive metadata, refinery disclosure, target definition, and complete pipeline flow diagram
cell_0_text = r"""# Hybrid ARIMA-LSTM Based Air Quality Index Forecasting
## Around Refinery Zones — Indian Oil Corporation (IOCL)
### Comprehensive Academic & Technical Research Pipeline

**EST Mini Project — Predictive Modeling & Environmental Systems Technology**

---

### 1. Project Objective & Problem Statement
The objective of this research is to design, implement, and rigorously benchmark a causal, leakage-safe machine learning architecture for forecasting the **Next-Day Air Quality Index (AQI)** using historical multivariate atmospheric pollutant concentrations. The research investigates whether an additive **Hybrid ARIMA-LSTM** decomposition architecture genuinely outperforms standalone statistical linear baselines and standalone multivariate deep learning models.

### 2. Dataset Profile & Important Contextual Disclosure
- **Source:** Kaggle — *"Air Quality Data in India (2015–2020)"* by Rohan Rao
- **Originating Authority:** Central Pollution Control Board (CPCB), Ministry of Environment, Forest and Climate Change, Government of India
- **File:** `city_day.csv` (29,531 records across 26 Indian cities)
- **Selected City / Subset:** Delhi continuous ambient monitoring network (2,009 daily records spanning 2015-01-01 to 2020-07-01; continuous multi-pollutant telemetry)

> **⚠️ Academic & Industrial Proximity Disclosure:**  
> This project is conceptually framed for ambient air quality monitoring around **Indian Oil Corporation (IOCL) refinery zones**. However, continuous high-resolution fence-line sensor telemetry within refinery complexes is proprietary industrial data. Consequently, this study utilizes official public monitoring station records from the Delhi CPCB network. Delhi represents a heavily loaded industrial and urban airshed encompassing thermal power plants, major manufacturing clusters, dense transport corridors, and industrial combustion sources.  
> **All experimental findings, parameter estimates, and performance metrics are derived strictly from Delhi CPCB monitoring stations. No claim is made that these observations represent direct refinery fence-line sensors.** The methodology, causal feature formulations, and hybrid architectures established here serve as a robust methodological template directly transferable to refinery-adjacent environmental monitoring networks.

### 3. Forecasting Target Definition & Information Boundary
- **Target Formulation:** Next-Day Daily Air Quality Index:
  $$\text{Target\_AQI}_t = y_t = \text{AQI}_t$$
- **Strict Information Boundary:** The prediction $\hat{y}_t$ for day $t$ is strictly restricted to information available at or before day $t-1$:
  $$\hat{y}_t = f(\mathbf{X}_{t-1}, \mathbf{X}_{t-2}, \dots, \mathbf{X}_{t-L})$$
  Under no circumstances are contemporaneous same-day pollutant measurements ($\text{PM2.5}_t, \text{NO2}_t, \text{SO2}_t$) utilized, as CPCB AQI is algebraically computed from same-day pollutant sub-indices, which would constitute catastrophic target leakage.

---

### 4. Complete End-to-End System Architecture Flow Diagram

```
========================================================================================================================
                                     END-TO-END AQI FORECASTING PIPELINE ARCHITECTURE
========================================================================================================================

    [ Raw CPCB National Dataset ]
          (city_day.csv: 29,531 rows, 26 cities)
                     │
                     ▼
  ┌────────────────────────────────────────────────────────┐
  │ PHASE 1: DATA DISCOVERY, EXTRACTION & SETUP            │
  │ • Extract Delhi subset (2,009 daily records, 2015-2020)│
  │ • Schema verification, temporal continuity audit       │
  └──────────────────────────┬─────────────────────────────┘
                             │
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │ PHASE 2: AUDIT, PREPROCESSING & FEATURE SELECTION      │
  │ • Forensic audit of 87 CO zeros (telemetry dropouts)   │
  │ • Boundary-isolated linear interpolation (train only)  │
  │ • 30 candidate causal features (lags, rolling, cyclic) │
  │ • Train-only multi-criteria selection (15 features)    │
  │ • Annual (365d) & Weekly (7d) STL Decomposition        │
  │ • Chronological Split: Train (80%), Val (10%), Test(10%)│
  └──────────────────────────┬─────────────────────────────┘
                             │
               ┌─────────────┴─────────────┐
               │                           │
               ▼                           ▼
  ┌─────────────────────────┐ ┌────────────────────────────────────────────────┐
  │ PHASE 3: ARIMA BASELINE │ │ PHASE 4: RESIDUAL LSTM DEEP LEARNING MODELING │
  │ • ADF & KPSS tests (d=1)│ │ • 15 Selected Multivariate Features           │
  │ • ACF/PACF diagnostics  │ │ • Walk-forward out-of-sample training residuals │
  │ • Grid search: AIC/BIC  │ │ • Sequence ablation study (L ∈ {7, 14, 30})    │
  │ • Optimal: ARIMA(2,1,1) │ │ • L=14 bi-weekly lookback window selected      │
  │ • Walk-forward OOS fit  │ │ • Compact LSTM-32 + Dropout(0.2) + Huber loss  │
  └────────────┬────────────┘ └───────────────────────┬────────────────────────┘
               │                                      │
               │ Linear Forecast: ŷ_t^(ARIMA)         │ Residual Prediction: ê_t^(LSTM)
               └──────────────────┬───────────────────┘
                                  │
                                  ▼
  ┌────────────────────────────────────────────────────────────────────────────────────┐
  │ PHASE 5: HYBRID INTEGRATION & THREE-MODEL BENCHMARKING (EVALUATED ON SAME DATES)   │
  │                                                                                    │
  │  Model 1: ARIMA(2,1,1)              --> ŷ_t^(ARIMA)                                │
  │  Model 2: Standalone LSTM (Direct)  --> ŷ_t^(Standalone) = g(X_{t-14:t-1})          │
  │  Model 3: Hybrid ARIMA-LSTM         --> ŷ_t^(Hybrid) = ŷ_t^(ARIMA) + ê_t^(LSTM)     │
  │                                                                                    │
  │  Identical Validation Window : 186 common dates (2019-06-12 to 2019-12-14)         │
  │  Identical Untouched Test Set: 187 common dates (2019-12-28 to 2020-07-01)         │
  │  Metrics: MAE, RMSE, R², MAPE computed strictly on actual AQI values                │
  └────────────────────────────────────────────────────────────────────────────────────┘
========================================================================================================================
```"""

nb['cells'][0]['source'] = [line + '\n' for line in cell_0_text.split('\n')]
if nb['cells'][0]['source'] and nb['cells'][0]['source'][-1] == '\n':
    nb['cells'][0]['source'][-1] = ''

# 2. Ensure Phase 1 and Phase 2 banner headings are clear
# Let's inspect Cell 3 (Section 2)
sec2_text = ''.join(nb['cells'][3]['source'])
if 'PHASE 1:' not in sec2_text:
    nb['cells'][3]['source'] = [line + '\n' for line in (
        "# ==============================================================================\n"
        "# PHASE 1: DATASET DISCOVERY, SCHEMA VERIFICATION & REPOSITORY SETUP\n"
        "# ==============================================================================\n\n" + sec2_text
    ).split('\n')]
    if nb['cells'][3]['source'] and nb['cells'][3]['source'][-1] == '\n':
        nb['cells'][3]['source'][-1] = ''

# Let's inspect Cell 9 (Section 5)
sec5_text = ''.join(nb['cells'][9]['source'])
if 'PHASE 2:' not in sec5_text:
    nb['cells'][9]['source'] = [line + '\n' for line in (
        "# ==============================================================================\n"
        "# PHASE 2: PREPROCESSING, AUDIT, FEATURE ENGINEERING & SEASONAL DECOMPOSITION\n"
        "# ==============================================================================\n\n" + sec5_text
    ).split('\n')]
    if nb['cells'][9]['source'] and nb['cells'][9]['source'][-1] == '\n':
        nb['cells'][9]['source'][-1] = ''

# 3. Add Section 30: Academic Conclusions, Limitations, Future Scope & Scholarly References at the end
sec30_text = r"""---
# ==============================================================================
# SECTION 30: ACADEMIC CONCLUSIONS, LIMITATIONS, FUTURE SCOPE & REFERENCES
# ==============================================================================

## 1. Academic & Technical Conclusions

This research implemented a rigorous, leakage-safe empirical investigation into next-day Air Quality Index (AQI) forecasting, comparing classical statistical time-series modeling ($\text{ARIMA}$), end-to-end deep recurrent architectures (**Standalone Multivariate LSTM**), and additive two-stage decomposition (**Hybrid ARIMA-LSTM**).

### Core Empirical Findings:
1. **The Standalone Multivariate LSTM is the Decisive Winner on Out-of-Sample Test Data:**  
   The Standalone Multivariate LSTM achieved the highest predictive accuracy across every evaluated metric on the untouched test period ($n = 187$ common dates):
   - **RMSE:** $\mathbf{29.723}$ AQI units ($\mathbf{-20.51\%}$ error reduction vs. ARIMA, $\mathbf{-16.85\%}$ vs. Hybrid)
   - **MAE:** $\mathbf{22.728}$ AQI units ($\mathbf{-21.08\%}$ error reduction vs. ARIMA, $\mathbf{-15.99\%}$ vs. Hybrid)
   - **$R^2$:** $\mathbf{0.9073}$ (explaining over $90.7\%$ of total variance in daily AQI)
   - **MAPE:** $\mathbf{14.12\%}$ (lowest relative prediction error)
   - **Day-by-Day Win Rate:** Outperformed the Hybrid model on $119$ out of $187$ days ($63.6\%$) and ARIMA on $121$ out of $187$ days ($64.7\%$).

2. **The Hybrid ARIMA-LSTM Model Demonstrates Strong Validation Fit but Fails to Generalize Comparably:**  
   While the Hybrid model achieved the lowest error on the validation partition ($\text{RMSE} = 34.900, R^2 = 0.9250$), its advantage evaporated on the held-out test partition ($\text{RMSE} = 35.745, R^2 = 0.8660$). It delivered only a marginal $-4.40\%$ RMSE improvement over ARIMA, and essentially tied ARIMA on day-by-day accuracy ($93$ wins vs. $94$ losses, $49.7\%$).

3. **Methodological Post-Mortem on Hybrid Architecture Underperformance:**  
   - **Stochastic Residual Turbulence:** ARIMA successfully filters out linear autocorrelation, leaving behind residuals that behave largely as white noise ($R^2_{\text{residual}} \approx 0.48$). Training an expressive LSTM on residual targets caused the network to fit validation-specific noise patterns that failed to transfer out-of-sample.
   - **Sequential Error Compounding:** In two-stage hybrid models, errors in the linear stage propagate into the neural network stage. When an unprecedented shock occurs, linear drift compounds with residual error.
   - **Structural Regime Break (COVID-19 Lockdown):** The test period (Dec 2019 – Jul 2020) covers India's nationwide COVID-19 lockdown (March–May 2020), which caused an unprecedented $50\text{--}70\%$ reduction in particulate and combustion emissions. The Standalone LSTM directly ingested the sudden drops across its multivariate input channels (`PM2.5_lag1`, `NO2_lag1`, `CO_lag1`, `SO2_lag1`) and adapted immediately. The Hybrid model was constrained by ARIMA's pre-lockdown autoregressive parameter assumptions ($\phi_1 = 0.717$).

4. **ARIMA(2,1,1) Remains an Exceptionally Parsimonious Operational Benchmark:**  
   With only 3 parameters estimated on univariate AQI data, $\text{ARIMA}(2,1,1)$ achieved an out-of-sample test $R^2$ of $0.8534$ and RMSE of $37.390$, proving to be an indispensable baseline for industrial monitoring systems during multi-pollutant sensor telemetry dropouts.

---

## 2. Comprehensive Scientific & Operational Limitations

To maintain academic rigor and intellectual honesty, the following constraints must be explicitly disclosed:

1. **Urban/Industrial CPCB Telemetry vs. Direct Refinery Fence-Line Data:**  
   The dataset comprises ambient observations from Delhi CPCB monitoring stations rather than dedicated fence-line optical or electrochemical sensors situated immediately along refinery battery limits. While Delhi encompasses substantial industrial activity (thermal power generation, brick kilns, manufacturing clusters, heavy freight corridors), pollutant dispersion patterns inside refinery zones differ due to specialized fugitive hydrocarbon leaks, flare stacks, and localized sulfur recovery units.
2. **Structural Break from the Global Pandemic:**  
   The test partition coincided with the March–May 2020 COVID-19 lockdown, representing a non-stationary exogenous disruption unprecedented in the historical record. While this provided a stringent stress test of model robustness, it introduced distribution shift that challenged linear autoregressive persistence.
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
10. **Zhang, G. P.** (2003). Time series forecasting using a hybrid ARIMA and neural network model. *Neurocomputing*, 50, 159–175. https://doi.org/10.1016/S0925-2312(01)00702-0"""

# Check if Section 30 is already appended
has_sec30 = any(c['cell_type'] == 'markdown' and 'SECTION 30' in ''.join(c['source']) for c in nb['cells'])
if not has_sec30:
    nb['cells'].append(make_cell('markdown', sec30_text))
    print('Appended Section 30 to notebook.')
else:
    # Update existing Section 30
    for idx, c in enumerate(nb['cells']):
        if c['cell_type'] == 'markdown' and 'SECTION 30' in ''.join(c['source']):
            nb['cells'][idx] = make_cell('markdown', sec30_text)
            print(f'Updated Section 30 at cell {idx}.')

with open(NOTEBOOK_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print(f'Notebook updated! Total cells: {len(nb["cells"])}')
