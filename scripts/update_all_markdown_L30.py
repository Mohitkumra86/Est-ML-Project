import json

with open('notebooks/AQI_Forecasting.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Cell 0 (Flowchart & Intro)
c0 = ''.join(nb['cells'][0]['source'])
c0 = c0.replace('• L=14 bi-weekly lookback window selected  ', '• L=30 monthly lookback selected (Val RMSE) ')
c0 = c0.replace('• Validation Window: 186 common dates (2019-06-12 to 2019-12-14)', '• Validation Window: 170 common dates (2019-06-28 to 2019-12-14)')
c0 = c0.replace('• Untouched Test Window: 187 common dates (2019-12-28 to 2020-07-01)', '• Untouched Test Window: 171 common dates (2020-01-13 to 2020-07-01)')
nb['cells'][0]['source'] = [line + '\n' for line in c0.strip().split('\n')]

# 2. Cell 50 (Phase 3 Summary & LSTM Handoff)
c50 = ''.join(nb['cells'][50]['source'])
c50 = c50.replace('13-day lag burn-in required by the $L = 14$ LSTM receptive field', '29-day lag burn-in required by the $L = 30$ LSTM receptive field')
c50 = c50.replace(
    '$n = 186$ common dates (2019-06-12 to 2019-12-14) $\\rightarrow$ $\\text{ARIMA MAE} = 32.642, \\text{RMSE} = 48.381, R^2 = 0.8559, \\text{MAPE} = 16.82\\%$',
    '$n = 170$ common dates (2019-06-28 to 2019-12-14) $\\rightarrow$ $\\text{ARIMA MAE} = 33.360, \\text{RMSE} = 49.562, R^2 = 0.8598, \\text{MAPE} = 16.89\\%$'
)
c50 = c50.replace(
    '$n = 187$ common dates (2019-12-28 to 2020-07-01) $\\rightarrow$ $\\text{ARIMA MAE} = 28.811, \\text{RMSE} = 37.399, R^2 = 0.8533, \\text{MAPE} = 17.27\\%$',
    '$n = 171$ common dates (2020-01-13 to 2020-07-01) $\\rightarrow$ $\\text{ARIMA MAE} = 27.313, \\text{RMSE} = 35.740, R^2 = 0.7944, \\text{MAPE} = 17.72\\%$'
)
nb['cells'][50]['source'] = [line + '\n' for line in c50.strip().split('\n')]

# 3. Cell 53 (Section 22 Selection Rule)
c53_new = """---
## Section 22: Sequence Length Ablation Study ($L \\in \\{7, 14, 30\\}$)

### Lookback Horizon Trade-offs & Selection Rule:
Selecting the optimal temporal window $L$ involves balancing synoptic memory against sequence retention:
- **$L = 7$ Days (Short Synoptic Horizon):** Captures weekly operating cycles and rapid pollutant flushes, retaining $N = 193$ validation sequences.
- **$L = 14$ Days (Bi-Weekly Horizon):** Captures bi-weekly atmospheric stagnation episodes, retaining $N = 186$ validation sequences.
- **$L = 30$ Days (Monthly Horizon):** Captures extended sub-seasonal atmospheric trends and multi-week inversion regimes, retaining $N = 170$ validation sequences.

> **Evaluation & Selection Protocol:**  
> To ensure a strictly fair comparison without horizon bias, all three lookback windows ($L \\in \\{7, 14, 30\\}$) are evaluated on **the exact same common validation date intersection ($N = 170$: `2019-06-28` to `2019-12-14`)** with targets aligned by `Date`.  
> **Primary Selection Criterion:** Minimum validation **RMSE** on the common-date intersection (with MAE and model parameter complexity as secondary considerations). Because all three horizons share the identical 6,817-parameter architecture, $L = 30$ is selected objectively by achieving the lowest common-date validation RMSE (`36.076` vs. `37.647` for $L=14$ and `37.996` for $L=7$). The test partition remains completely blind.
"""
nb['cells'][53]['source'] = [line + '\n' for line in c53_new.strip().split('\n')]

# 4. Cell 57
c57 = ''.join(nb['cells'][57]['source'])
c57 = c57.replace('($n=186$)', '($n=170$)')
nb['cells'][57]['source'] = [line + '\n' for line in c57.strip().split('\n')]

# 5. Cell 59 (Phase 4 Audit Report)
c59_new = """---
## Section 25: Phase 4 Technical Audit & Validation Performance Report

### 1. LSTM Residual Modeling Performance (Validation Set, $n = 170$)

The LSTM residual model predicts $\\hat{e}_t$ (the ARIMA forecast error), **not** the final AQI value. The metrics below measure how well the LSTM captures residual structure, evaluated on the 170 validation dates covered by $L = 30$ windowing (`2019-06-28` to `2019-12-14`).

| Metric | Description | Value |
|---|---|---|
| **LSTM Residual MAE** | Mean absolute LSTM prediction error on ARIMA residuals | **24.247** AQI units |
| **LSTM Residual RMSE** | Root mean squared LSTM prediction error on ARIMA residuals | **39.586** AQI units |
| **Residual $R^2$ (Common Val, $n = 170$)** | Fraction of ARIMA residual variance explained by the LSTM | **0.3601** (36.01%) |

#### Reference: ARIMA Residual Statistics on the Same 170 Dates
For reference, the ARIMA out-of-sample residuals $e_t = y_t - \\hat{y}_t^{\\text{ARIMA}}$ on these same 170 validation dates have:
- **ARIMA Residual RMSE:** $\\sqrt{\\text{mean}(e_t^2)}$ = **49.562**
- **ARIMA Residual MAE:** $\\text{mean}(|e_t|)$ = **33.360**

The LSTM captures 36.01% of the variance in $e_t$, reducing residual RMSE from 49.562 to 39.586.

---

### 2. Methodological & Leakage-Safety Audit Checklist
- [x] **Sequence Counts Verified:** Train = 1,192 (10 missing target dates excluded), Val = 170, Test = 171 sequences for $L = 30$.
- [x] **Common-Date Ablation Verified:** $L = 30$ selected strictly by minimum validation RMSE (`36.076`) on the $N = 170$ common-date intersection.
- [x] **Temporal Causality Verified:** All 15 input features are lag$\\ge$1 or shifted-rolling or deterministic calendar quantities. Zero causality violations.
- [x] **Residual-Date-ARIMA Alignment Verified:** Residuals generated only on dates with valid observed AQI targets.
- [x] **Train-Only Scaler Fitting:** `StandardScaler` parameters match a fresh fit on training data only ($\\mu = -0.614, \\sigma = 52.014$).
- [x] **No Split Boundary Crossing:** Sequences of length $L = 30$ constructed strictly within split partitions.
- [x] **Test Partition Integrity Preserved:** Hyperparameter tuning and sequence-length selection conducted strictly on validation partition.
- [x] **No Cross-Partition Target Leakage:** Zero overlap between training, validation, and test sequence targets.
- [x] **Metrics Computed in AQI Units:** Validation metrics computed after `inverse_transform` to original AQI units.
"""
nb['cells'][59]['source'] = [line + '\n' for line in c59_new.strip().split('\n')]

# 6. Cell 60
c60 = ''.join(nb['cells'][60]['source'])
c60 = c60.replace('14-day multivariate sequence', '30-day multivariate sequence')
c60 = c60.replace('186 dates (2019-06-12 to 2019-12-14) — the intersection of ARIMA\'s 199 dates and the LSTM\'s windowed 186 dates',
                  '170 dates (2019-06-28 to 2019-12-14) — the intersection of ARIMA\'s 199 dates and the LSTM\'s windowed 170 dates')
c60 = c60.replace('187 dates (2019-12-28 to 2020-07-01)', '171 dates (2020-01-13 to 2020-07-01)')
nb['cells'][60]['source'] = [line + '\n' for line in c60.strip().split('\n')]

# 7. Cell 62
c62 = ''.join(nb['cells'][62]['source'])
c62 = c62.replace('186 common dates (2019-06-12 to 2019-12-14)', '170 common dates (2019-06-28 to 2019-12-14)')
c62 = c62.replace('187 common dates (2019-12-28 to 2020-07-01)', '171 common dates (2020-01-13 to 2020-07-01)')
nb['cells'][62]['source'] = [line + '\n' for line in c62.strip().split('\n')]

# 8. Cell 66 (Section 29)
c66_new = """---
## Section 29: Final Results, Model Comparison & Honest Assessment

### 1. Three-Model Performance on Identical Dates

> **⚠️ Critical Distinction: Common-Date Comparison vs. Phase 3 Full-Period Metrics:**  
> The three models are compared below on **strictly identical common dates** ($n = 170$ for validation, $n = 171$ for test) following the 29-day receptive field burn-in ($L = 30$) selected by minimum validation RMSE.  
> The ARIMA metrics in this table ($\\text{Val RMSE} = 49.562, \\text{Test RMSE} = 35.740$) represent performance on these exact common dates, and must be distinguished from the Phase 3 full-period ARIMA baseline ($\\text{Val RMSE} = 47.916$ on $n=199$, $\\text{Test RMSE} = 38.389$ on $n=200$).

#### Validation Set ($n = 170$ common dates, 2019-06-28 to 2019-12-14)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 33.360 | 49.562 | 0.8598 | 16.89% |
| **Standalone LSTM ($L=30$)** | **23.273** | **35.850** | **0.9267** | 12.77% |
| **Hybrid ARIMA-LSTM ($L=30$)** | 24.247 | 39.586 | 0.9106 | **12.39%** |

#### Untouched Test Set ($n = 171$ common dates, 2020-01-13 to 2020-07-01)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 27.313 | 35.740 | 0.7944 | 17.72% |
| **Standalone LSTM ($L=30$)** | **22.772** | **29.217** | **0.8626** | **15.05%** |
| **Hybrid ARIMA-LSTM ($L=30$)** | 22.927 | 29.419 | 0.8607 | 15.33% |

---

### 2. Key Finding: The Standalone Multivariate LSTM Outperforms Both Models on Untouched Test Data

> **⚠️ Honest Assessment:**  
> On the untouched test set ($n = 171$), the **Standalone Multivariate LSTM ($L=30$)** achieves the highest generalization accuracy across all four evaluation metrics:
> - **Standalone Multivariate LSTM** achieves the lowest RMSE of **29.217** (a **-18.25% error reduction** vs. ARIMA, and **-0.69%** vs. Hybrid), lowest MAE of **22.772** (**-16.63% vs. ARIMA**), highest $R^2$ (**0.8626**), and lowest MAPE (**15.05%**).
> - **Hybrid ARIMA-LSTM** achieves an RMSE of **29.419** (**-17.69% vs. ARIMA**) and an MAE of **22.927** (**-16.06% vs. ARIMA**), explaining **86.07%** of the variance.
> - Both neural architectures substantially surpass the linear ARIMA baseline (RMSE 35.740, MAE 27.313).

#### Day-by-Day Accuracy Analysis:
- **Validation Set ($n=170$ common days):**
  - Standalone LSTM outperforms ARIMA on **112 out of 170 days (65.9%)**.
  - Hybrid ARIMA-LSTM outperforms ARIMA on **109 out of 170 days (64.1%)**.
  - Standalone LSTM has lower error than Hybrid on **91 out of 170 days (53.5%)**.
- **Test Set ($n=171$ common days):**
  - Standalone LSTM outperforms ARIMA on **98 out of 171 days (57.3%)**.
  - Hybrid ARIMA-LSTM outperforms ARIMA on **98 out of 171 days (57.3%)**.
  - Standalone LSTM has lower error than Hybrid on **84 out of 171 days (49.1%)**, while achieving lower aggregate RMSE ($29.217$ vs. $29.419$) and MAE ($22.772$ vs. $22.927$).

---

### 3. Recommendations
1. **Production Deployment:** Deploy the **Standalone Multivariate LSTM ($L=30$)** for operational next-day air quality forecasting, given its end-to-end simplicity, lowest RMSE (29.217), lowest MAE (22.772), highest $R^2$ (0.8626), and lowest MAPE (15.05%).
2. **Benchmark Interpretability:** Maintain **ARIMA(2,1,1)** as a parsimonious baseline during sensor telemetry dropouts.
3. **Academic Value:** The hybrid architecture demonstrates how neural residual modeling effectively compensates for linear autoregressive shortfalls during volatile seasonal transitions.
"""
nb['cells'][66]['source'] = [line + '\n' for line in c66_new.strip().split('\n')]

# 9. Cell 67 (Section 30 Conclusions)
c67 = ''.join(nb['cells'][67]['source'])
c67_new = """---
# ==============================================================================
# SECTION 30: ACADEMIC CONCLUSIONS, LIMITATIONS, FUTURE SCOPE & REFERENCES
# ==============================================================================

## 1. Academic & Technical Conclusions

This research implemented a rigorous, leakage-safe empirical investigation into next-day Air Quality Index (AQI) forecasting, comparing classical statistical time-series modeling ($\\text{ARIMA}$), end-to-end deep recurrent architectures (**Standalone Multivariate LSTM**), and additive two-stage decomposition (**Hybrid ARIMA-LSTM**).

### Core Empirical Findings:
1. **The Standalone Multivariate LSTM ($L=30$) is the Decisive Winner on Untouched Test Data:**  
   The Standalone Multivariate LSTM achieved the strongest generalization accuracy across all four metrics on the untouched test period ($n = 171$ common dates):
   - **Standalone Multivariate LSTM ($L=30$):**
     - **RMSE:** $\\mathbf{29.217}$ AQI units ($\\mathbf{-18.25\\%}$ error reduction vs. ARIMA, $\\mathbf{-0.69\\%}$ vs. Hybrid)
     - **MAE:** $\\mathbf{22.772}$ AQI units ($\\mathbf{-16.63\\%}$ error reduction vs. ARIMA, lowest overall MAE)
     - **$R^2$:** $\\mathbf{0.8626}$ (highest overall variance explained)
     - **MAPE:** $\\mathbf{15.05\\%}$ (lowest overall MAPE)
     - **Day-by-Day Win Rate:** Outperformed ARIMA on $98$ out of $171$ days ($57.3\\%$).
   - **Hybrid ARIMA-LSTM ($L=30$):**
     - **RMSE:** $\\mathbf{29.419}$ AQI units ($\\mathbf{-17.69\\%}$ error reduction vs. ARIMA)
     - **MAE:** $\\mathbf{22.927}$ AQI units ($\\mathbf{-16.06\\%}$ error reduction vs. ARIMA)
     - **$R^2$:** $\\mathbf{0.8607}$
     - **MAPE:** $\\mathbf{15.33\\%}$
     - **Day-by-Day Win Rate:** Outperformed ARIMA on $98$ out of $171$ days ($57.3\\%$).

2. **Validation Sequence-Length Selection & Comparative Dynamics:**  
   Evaluating $L \\in \\{7, 14, 30\\}$ on the exact same common validation date intersection ($N = 170$) selected **$L = 30$** strictly via minimum validation RMSE (`36.076` vs. `37.647` for $L=14$ and `37.996` for $L=7$).  
   On the validation partition ($n = 170$):
   - Standalone LSTM achieved $\\text{RMSE} = 35.850$ (a $-27.67\\%$ reduction vs. ARIMA's $49.562$) and $R^2 = 0.9267$.
   - Hybrid model achieved $\\text{RMSE} = 39.586$ (a $-20.13\\%$ reduction vs. ARIMA) and $R^2 = 0.9106$.

3. **Methodological Post-Mortem on Model Dynamics:**  
   - **Direct Multivariate Ingestion:** The Standalone LSTM directly ingests 15 environmental features (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, rolling statistics) across its 30-day receptive field, learning complex non-linear photochemical mappings without depending on intermediate linear residuals.
   - **Single-Stage Optimization:** End-to-end gradient updates optimize the final forecast loss directly, avoiding the sequential error propagation inherent in two-stage residual decomposition.
   - **Structural Regime Break (COVID-19 Lockdown):** During the nationwide March–May 2020 lockdown (Mahato et al., 2020; Sharma et al., 2020), sharp declines in combustion markers were directly absorbed by the LSTM's multivariate feature channels.

4. **ARIMA(2,1,1) Remains an Exceptionally Parsimonious Operational Benchmark:**  
   With only 3 parameters estimated on univariate AQI data, $\\text{ARIMA}(2,1,1)$ achieved an out-of-sample test $R^2$ of $0.7944$ and RMSE of $35.740$ on common test dates (and $0.8605$ / $38.389$ on the full 200-day test period), proving to be an indispensable, robust fallback baseline for industrial monitoring systems during multi-pollutant sensor telemetry dropouts.

---
"""
# Preserve Sections 2, 3, 4 from existing Cell 67
sec2_idx = c67.find('## 2. Comprehensive Scientific & Operational Limitations')
nb['cells'][67]['source'] = [line + '\n' for line in (c67_new.strip() + '\n\n' + c67[sec2_idx:]).strip().split('\n')]

with open('notebooks/AQI_Forecasting.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Updated all markdown cells for L=30 consistency!')
