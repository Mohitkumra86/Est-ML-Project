import json

NOTEBOOK_PATH = 'notebooks/AQI_Forecasting.ipynb'

with open(NOTEBOOK_PATH, 'r') as f:
    nb = json.load(f)

sec29_text = r"""---
## Section 29: Final Results, Model Comparison & Honest Assessment

### 1. Three-Model Performance on Identical Dates

#### Validation Set ($n = 186$ common dates, 2019-06-12 to 2019-12-14)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 32.615 | 48.352 | 0.8560 | 16.80% |
| **Standalone LSTM** | 24.020 | 36.022 | 0.9201 | 12.76% |
| **Hybrid ARIMA-LSTM** | 25.363 | 39.510 | 0.9039 | 13.27% |

#### Untouched Test Set ($n = 187$ common dates, 2019-12-28 to 2020-07-01)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 28.798 | 37.390 | 0.8534 | 17.26% |
| **Standalone LSTM** | **22.728** | **29.723** | **0.9073** | **14.12%** |
| **Hybrid ARIMA-LSTM** | 23.662 | 31.745 | 0.8943 | 14.43% |

---

### 2. Key Finding: The Standalone Multivariate LSTM Outperforms on the Untouched Test Set

> **⚠️ Honest Assessment:**  
> On the untouched test set, the **Standalone Multivariate LSTM** achieves the highest generalization accuracy across all evaluated criteria, yielding an RMSE of **29.723** (a **-20.51% error reduction** relative to ARIMA) and explaining **90.73%** of the variance in next-day AQI.  
> The **Hybrid ARIMA-LSTM** model achieves an RMSE of **31.745** (-15.10% vs. ARIMA), improving upon the statistical baseline but trailing the direct multivariate LSTM.

#### Why the Standalone LSTM Leads on Out-of-Distribution Test Data:
1. **Direct Multivariate Ingestion vs. Residual Noise Fitting:** The Standalone LSTM directly learns the mapping from 15 environmental features to AQI. In contrast, the Hybrid LSTM is trained on ARIMA forecast residuals, which exhibit high stochastic variance ($R^2_{\text{resid}} \approx 0.33\text{--}0.48$).
2. **Sequential Error Compounding:** In two-stage hybrid architectures, errors in the linear autoregressive stage propagate into the neural stage. If ARIMA exhibits bias during atypical atmospheric stagnation, the residual correction can amplify rather than dampen error.
3. **Lockdown Structural Break Adaptation:** During the March–May 2020 national lockdown, sharp empirical drops in ambient particulate and combustion markers occurred across Delhi (Mahato et al., 2020; Sharma et al., 2020). The Standalone LSTM directly absorbed these declines via its multivariate input channels, whereas the Hybrid model was partially constrained by ARIMA's pre-lockdown autoregressive parameters ($\phi_1 = 0.717$).

---

### 3. Recommendations
1. **Production Deployment:** Deploy the **Standalone Multivariate LSTM** for operational next-day air quality forecasting.
2. **Benchmark Interpretability:** Maintain **ARIMA(2,1,1)** as a parsimonious baseline during sensor telemetry dropouts.
3. **Academic Value:** The hybrid architecture serves as an important diagnostic tool illustrating the limits of additive linear-nonlinear decomposition when residual series are noise-dominated.

---

### 4. Limitations
- **City-Level CAAQMS vs. Refinery Fence-Line Data:** Telemetry originates from Delhi ambient stations, not dedicated point-source fence-line monitors inside an oil refinery.
- **Structural Break (COVID-19 Lockdown):** The test period captures an unprecedented non-stationary emission reduction.
- **Micro-Meteorology:** Planetary boundary-layer height and vertical temperature inversion strengths were unavailable in public records."""

nb['cells'][66]['source'] = [line + '\n' for line in sec29_text.split('\n')]
if nb['cells'][66]['source'] and nb['cells'][66]['source'][-1] == '\n':
    nb['cells'][66]['source'][-1] = ''

with open(NOTEBOOK_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print('Successfully updated Section 29 with exact metrics!')
