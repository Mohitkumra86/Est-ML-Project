"""
fix_notebook_colab.py
=====================
Transforms AQI_Forecasting.ipynb into AQI_Forecasting_FIXED.ipynb by:

  1. Removing matplotlib.use('Agg') from Cell 2 and adding %matplotlib inline
  2. Replacing Cell 22 (Section 9 viz registry) with real 12-chart generation code
  3. Inserting a verification cell (Cell 23) after the new Section 9 code
  4. Adding plt.show() before every plt.close() in ALL code cells

Nothing else in the notebook is changed.
"""

import json, re, copy, os

SRC  = os.path.join(os.path.dirname(__file__), '..', 'notebooks', 'AQI_Forecasting.ipynb')
DEST = os.path.join(os.path.dirname(__file__), '..', 'notebooks', 'AQI_Forecasting_FIXED.ipynb')

# ── helpers ───────────────────────────────────────────────────────────────────

def lines_to_source(lines):
    """Join list of strings into notebook source (preserve trailing \n except last)."""
    if isinstance(lines, str):
        lines = lines.splitlines(keepends=True)
        # make sure last line has no extra newline if it was a plain string
    return lines


def make_code_cell(source_str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_str.splitlines(keepends=True),
    }


# ── NEW Section 9 code ───────────────────────────────────────────────────────

SECTION9_CODE = r'''# ── Section 9: Exploratory Visualizations & Distributional Audit ─────────────
# Generates all 12 EDA figures and saves them to SAVE_DIR.
# Variables expected from earlier cells:
#   delhi_raw      – raw Delhi dataframe (before imputation)
#   delhi_clean    – cleaned/imputed dataframe
#   pollutant_cols – ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI']
#   SAVE_DIR       – output directory path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os

# ── Helper ────────────────────────────────────────────────────────────────────
def _savefig(fname):
    path = os.path.join(SAVE_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f'  Saved → {fname}')


# ─── VIZ 01: Missing-value heatmap ───────────────────────────────────────────
print('Generating 01_missing_value_heatmap.png …')
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left: binary heatmap
miss_matrix = delhi_raw[pollutant_cols].isnull().astype(int)
sns.heatmap(miss_matrix.T, ax=axes[0], cmap='Blues', cbar=False,
            yticklabels=pollutant_cols, xticklabels=False)
axes[0].set_title('Missing-Value Matrix (blue = missing)')
axes[0].set_xlabel('Observations (chronological)')

# Right: bar chart of missing counts
miss_pct = delhi_raw[pollutant_cols].isnull().mean() * 100
axes[1].bar(pollutant_cols, miss_pct, color='steelblue')
axes[1].set_title('Missing % per Pollutant (raw data)')
axes[1].set_ylabel('Missing (%)')
axes[1].set_xlabel('Pollutant / AQI')
for ax in axes:
    ax.tick_params(axis='x', rotation=45)
fig.suptitle('Section 9 — Viz 01: Missing-Value Summary', fontsize=14, fontweight='bold')
plt.tight_layout()
_savefig('01_missing_value_heatmap.png')


# ─── VIZ 02: Temporal missing pattern ────────────────────────────────────────
print('Generating 02_temporal_missing_pattern.png …')
fig, ax = plt.subplots(figsize=(14, 4))

df_tmp = delhi_raw.copy()
df_tmp['year'] = df_tmp['Date'].dt.year
df_tmp['missing_any'] = df_tmp[pollutant_cols].isnull().any(axis=1)
annual_miss = df_tmp.groupby('year')['missing_any'].mean() * 100

ax.bar(annual_miss.index.astype(str), annual_miss.values, color='tomato', edgecolor='white')
ax.set_title('Temporal Distribution of Missing Observations (any pollutant)')
ax.set_ylabel('% of Days with ≥1 Missing Value')
ax.set_xlabel('Year')
ax.yaxis.grid(True, linestyle='--', alpha=0.5)
fig.suptitle('Section 9 — Viz 02: Temporal Missing Pattern', fontsize=14, fontweight='bold')
plt.tight_layout()
_savefig('02_temporal_missing_pattern.png')


# ─── VIZ 03: Outlier boxplots ─────────────────────────────────────────────────
print('Generating 03_outlier_boxplots.png …')
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
df_plot = delhi_raw[pollutant_cols].copy()
# treat CO==0 as telemetry dropout for display purposes
df_plot_co = df_plot.copy()
df_plot_co['CO'] = df_plot_co['CO'].replace(0, np.nan)

for idx, col in enumerate(pollutant_cols):
    data = df_plot_co[col].dropna()
    axes[idx].boxplot(data, whis=3.0, patch_artist=True,
                      boxprops=dict(facecolor='steelblue', alpha=0.6))
    axes[idx].set_title(col)
    axes[idx].set_ylabel('Concentration / AQI')
    q1, q3 = data.quantile(0.25), data.quantile(0.75)
    iqr = q3 - q1
    n_out = ((data < q1 - 3*iqr) | (data > q3 + 3*iqr)).sum()
    axes[idx].set_xlabel(f'3×IQR outliers: {n_out}')
axes[-1].axis('off')
fig.suptitle('Section 9 — Viz 03: Pollutant & AQI Outlier Inspection (3×IQR, CO=0 excluded)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
_savefig('03_outlier_boxplots.png')


# ─── VIZ 04: AQI leakage scatterplots ────────────────────────────────────────
print('Generating 04_aqi_leakage_scatterplots.png …')
input_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'O3']  # exclude CO (zero-inflation) and AQI itself
fig, axes = plt.subplots(1, len(input_cols), figsize=(18, 4), sharey=True)

for ax, col in zip(axes, input_cols):
    # Same-day correlation (leakage)
    ax.scatter(delhi_raw[col], delhi_raw['AQI'], alpha=0.3, s=12,
               color='tomato', label='Same-day (leakage)')
    # Lag-1 (causal — what a real forecaster sees)
    ax.scatter(delhi_raw[col].shift(1), delhi_raw['AQI'], alpha=0.3, s=12,
               color='steelblue', label='Lag-1 (causal)')
    ax.set_xlabel(col)
    ax.set_title(col)
    ax.legend(fontsize=7, loc='upper left')
axes[0].set_ylabel('AQI')
fig.suptitle('Section 9 — Viz 04: Same-Day vs Lag-1 Pollutant–AQI Scatter\n'
             '(Same-day = leakage diagnostic; Lag-1 = valid causal feature)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
_savefig('04_aqi_leakage_scatterplots.png')


# ─── VIZ 05: Missing before/after imputation ──────────────────────────────────
print('Generating 05_missing_before_after.png …')
miss_before = delhi_raw[pollutant_cols].isnull().mean() * 100
miss_after  = delhi_clean[pollutant_cols].isnull().mean() * 100

x = np.arange(len(pollutant_cols))
w = 0.35
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - w/2, miss_before, w, label='Before imputation', color='tomato')
ax.bar(x + w/2, miss_after,  w, label='After imputation',  color='steelblue')
ax.set_xticks(x)
ax.set_xticklabels(pollutant_cols)
ax.set_ylabel('Missing (%)')
ax.set_title('Missing % Before and After Causal Imputation')
ax.legend()
ax.yaxis.grid(True, linestyle='--', alpha=0.5)
fig.suptitle('Section 9 — Viz 05: Missing-Value Reduction', fontsize=14, fontweight='bold')
plt.tight_layout()
_savefig('05_missing_before_after.png')


# ─── VIZ 06: Distribution before/after (KDE) ─────────────────────────────────
print('Generating 06_distribution_before_after.png …')
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for idx, col in enumerate(pollutant_cols):
    before = delhi_raw[col].dropna()
    after  = delhi_clean[col].dropna()
    axes[idx].hist(before, bins=40, alpha=0.5, density=True,
                   color='tomato',    label='Before')
    axes[idx].hist(after,  bins=40, alpha=0.5, density=True,
                   color='steelblue', label='After')
    try:
        from scipy.stats import gaussian_kde
        for data, color in [(before, 'tomato'), (after, 'steelblue')]:
            if len(data) > 1:
                kde = gaussian_kde(data)
                xs  = np.linspace(data.min(), data.max(), 200)
                axes[idx].plot(xs, kde(xs), color=color, lw=1.5)
    except ImportError:
        pass
    axes[idx].set_title(col)
    axes[idx].legend(fontsize=8)
axes[-1].axis('off')
fig.suptitle('Section 9 — Viz 06: Distribution Preservation Before/After Imputation',
             fontsize=13, fontweight='bold')
plt.tight_layout()
_savefig('06_distribution_before_after.png')


# ─── VIZ 07: Cleaned pollutant histograms ────────────────────────────────────
print('Generating 07_pollutant_histograms_cleaned.png …')
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
colors = ['#2196F3','#4CAF50','#FF9800','#E91E63','#9C27B0','#00BCD4','#F44336']

for idx, (col, color) in enumerate(zip(pollutant_cols, colors)):
    data = delhi_clean[col].dropna()
    axes[idx].hist(data, bins=50, color=color, alpha=0.75, edgecolor='white')
    axes[idx].axvline(data.median(), color='black', lw=1.5, linestyle='--',
                      label=f'Median: {data.median():.1f}')
    axes[idx].set_title(col)
    axes[idx].set_xlabel('Concentration' if col != 'AQI' else 'AQI')
    axes[idx].legend(fontsize=8)
axes[-1].axis('off')
fig.suptitle('Section 9 — Viz 07: Cleaned Pollutant Concentration Histograms',
             fontsize=13, fontweight='bold')
plt.tight_layout()
_savefig('07_pollutant_histograms_cleaned.png')


# ─── VIZ 08: Full AQI time series with CPCB bands ───────────────────────────
print('Generating 08_aqi_timeseries_full.png …')
fig, ax = plt.subplots(figsize=(16, 5))

aqi_series = delhi_clean.set_index('Date')['AQI']
ax.plot(aqi_series.index, aqi_series.values, lw=0.9, color='#1565C0', alpha=0.85, label='Daily AQI')
ax.plot(aqi_series.index, aqi_series.rolling(30).mean().values,
        lw=2, color='darkred', label='30-day rolling mean')

# CPCB hazard bands
bands = [
    (0,   50,  '#66BB6A', 'Good (0–50)'),
    (51,  100, '#FFEE58', 'Satisfactory (51–100)'),
    (101, 200, '#FFA726', 'Moderate (101–200)'),
    (201, 300, '#EF5350', 'Poor (201–300)'),
    (301, 400, '#AB47BC', 'Very Poor (301–400)'),
    (401, aqi_series.max() * 1.05, '#7B1FA2', 'Severe (401+)'),
]
for lo, hi, color, label in bands:
    ax.axhspan(lo, hi, alpha=0.12, color=color, label=label)

ax.set_title('Full Delhi AQI Time Series with CPCB Hazard Bands (2015–2020)')
ax.set_xlabel('Date')
ax.set_ylabel('AQI')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.legend(fontsize=8, ncol=2, loc='upper left')
ax.set_xlim(aqi_series.index.min(), aqi_series.index.max())
fig.suptitle('Section 9 — Viz 08: AQI Time-Series with CPCB Bands',
             fontsize=14, fontweight='bold')
plt.tight_layout()
_savefig('08_aqi_timeseries_full.png')


# ─── VIZ 09: 6-panel pollutant time series ───────────────────────────────────
print('Generating 09_pollutant_timeseries.png …')
input_pollutants = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']
fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharex=True)
axes = axes.flatten()
colors9 = ['#1565C0','#2E7D32','#E65100','#6A1B9A','#00695C','#B71C1C']

for ax, col, color in zip(axes, input_pollutants, colors9):
    ts = delhi_clean.set_index('Date')[col]
    ax.plot(ts.index, ts.values, lw=0.6, alpha=0.6, color=color)
    ax.plot(ts.index, ts.rolling(30).mean().values, lw=2,
            color='black', label='30-day rolling mean')
    ax.set_title(col)
    ax.set_ylabel('Concentration')
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

fig.suptitle('Section 9 — Viz 09: Pollutant Time-Series with 30-Day Rolling Trend',
             fontsize=14, fontweight='bold')
plt.tight_layout()
_savefig('09_pollutant_timeseries.png')


# ─── VIZ 10: Correlation heatmap (cleaned) ───────────────────────────────────
print('Generating 10_correlation_heatmap_cleaned.png …')
fig, ax = plt.subplots(figsize=(9, 7))
corr_matrix = delhi_clean[pollutant_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5, ax=ax,
            vmin=-1, vmax=1, annot_kws={'size': 10})
ax.set_title('Inter-Pollutant Correlation Matrix (Cleaned Dataset)')
fig.suptitle('Section 9 — Viz 10: Cleaned Correlation Heatmap',
             fontsize=14, fontweight='bold')
plt.tight_layout()
_savefig('10_correlation_heatmap_cleaned.png')


# ─── VIZ 11: Monthly AQI boxplot ─────────────────────────────────────────────
print('Generating 11_monthly_aqi_boxplot.png …')
fig, ax = plt.subplots(figsize=(14, 5))
df_month = delhi_clean.copy()
df_month['Month'] = df_month['Date'].dt.month
month_names = ['Jan','Feb','Mar','Apr','May','Jun',
               'Jul','Aug','Sep','Oct','Nov','Dec']
groups = [df_month[df_month['Month'] == m]['AQI'].dropna().values
          for m in range(1, 13)]
bp = ax.boxplot(groups, patch_artist=True, notch=False, whis=1.5)

colors_m = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, 12))
for patch, color in zip(bp['boxes'], colors_m):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.set_xticklabels(month_names)
ax.set_ylabel('AQI')
ax.set_title('Monthly Seasonal Variation in AQI — Delhi (2015–2020)')
ax.yaxis.grid(True, linestyle='--', alpha=0.5)
fig.suptitle('Section 9 — Viz 11: Monthly AQI Seasonal Boxplot',
             fontsize=14, fontweight='bold')
plt.tight_layout()
_savefig('11_monthly_aqi_boxplot.png')


# ─── VIZ 12: Data quality dashboard ──────────────────────────────────────────
print('Generating 12_data_quality_dashboard.png …')
fig = plt.figure(figsize=(18, 10))
fig.suptitle('Section 9 — Viz 12: Comprehensive Data Quality Dashboard',
             fontsize=14, fontweight='bold', y=1.01)

# Panel A: missing % before imputation
ax1 = fig.add_subplot(2, 3, 1)
miss_pct_raw = delhi_raw[pollutant_cols].isnull().mean() * 100
ax1.barh(pollutant_cols, miss_pct_raw, color='tomato')
ax1.set_title('A. Missing % (Raw)')
ax1.set_xlabel('%')
ax1.axvline(0, color='black', lw=0.5)

# Panel B: missing % after imputation
ax2 = fig.add_subplot(2, 3, 2)
miss_pct_clean = delhi_clean[pollutant_cols].isnull().mean() * 100
ax2.barh(pollutant_cols, miss_pct_clean, color='steelblue')
ax2.set_title('B. Missing % (Cleaned)')
ax2.set_xlabel('%')

# Panel C: AQI distribution with CPCB categories
ax3 = fig.add_subplot(2, 3, 3)
aqi_vals = delhi_clean['AQI'].dropna()
ax3.hist(aqi_vals, bins=40, color='#1565C0', alpha=0.75)
for lo, hi, color, lbl in [(0,50,'#66BB6A','Good'),(51,100,'#FFEE58','Satisfactory'),
                             (101,200,'#FFA726','Moderate'),(201,300,'#EF5350','Poor'),
                             (301,400,'#AB47BC','Very Poor'),(401,1000,'#7B1FA2','Severe')]:
    ax3.axvspan(lo, min(hi, aqi_vals.max()*1.05), alpha=0.15, color=color, label=lbl)
ax3.set_title('C. AQI Distribution (CPCB Bands)')
ax3.set_xlabel('AQI')
ax3.legend(fontsize=7, ncol=2)

# Panel D: annual record count
ax4 = fig.add_subplot(2, 3, 4)
records_per_year = delhi_clean.groupby(delhi_clean['Date'].dt.year).size()
ax4.bar(records_per_year.index.astype(str), records_per_year.values, color='#43A047')
ax4.set_title('D. Records per Year')
ax4.set_ylabel('Count')
ax4.set_xlabel('Year')

# Panel E: Target_AQI NaN timeline
ax5 = fig.add_subplot(2, 3, 5)
target_missing = delhi_clean[['Date','Target_AQI']].copy()
target_missing['missing'] = target_missing['Target_AQI'].isnull().astype(int)
ax5.bar(target_missing['Date'], target_missing['missing'],
        color='crimson', width=1, alpha=0.8)
ax5.set_title('E. Target_AQI Missing Dates (NaN preserved)')
ax5.set_xlabel('Date')
ax5.set_ylabel('1 = Missing')
ax5.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

# Panel F: coefficient of variation per pollutant
ax6 = fig.add_subplot(2, 3, 6)
cv = (delhi_clean[pollutant_cols].std() / delhi_clean[pollutant_cols].mean() * 100)
ax6.bar(pollutant_cols, cv, color='#7E57C2')
ax6.set_title('F. Coefficient of Variation (%)')
ax6.set_ylabel('CV (%)')
ax6.tick_params(axis='x', rotation=45)

plt.tight_layout()
_savefig('12_data_quality_dashboard.png')

print('\n✅ All 12 EDA visualizations generated successfully.')
'''


# ── NEW verification cell ────────────────────────────────────────────────────

VERIFY_CODE = r'''# ── Section 9: EDA Visualization Verification ───────────────────────────────
expected_pngs = [
    '01_missing_value_heatmap.png',
    '02_temporal_missing_pattern.png',
    '03_outlier_boxplots.png',
    '04_aqi_leakage_scatterplots.png',
    '05_missing_before_after.png',
    '06_distribution_before_after.png',
    '07_pollutant_histograms_cleaned.png',
    '08_aqi_timeseries_full.png',
    '09_pollutant_timeseries.png',
    '10_correlation_heatmap_cleaned.png',
    '11_monthly_aqi_boxplot.png',
    '12_data_quality_dashboard.png',
]

print('Section 9 — Visualization File Check')
print('=' * 55)
all_ok = True
for png in expected_pngs:
    path   = os.path.join(SAVE_DIR, png)
    status = '✅ Present' if os.path.exists(path) else '❌ Missing'
    if not os.path.exists(path):
        all_ok = False
    print(f'  {status} | {png}')
print('=' * 55)
if all_ok:
    print('✅ All 12 EDA visualizations verified.')
else:
    print('⚠️  Some visualizations are missing — re-run the cell above.')
'''


# ── Main processing ───────────────────────────────────────────────────────────

def main():
    with open(SRC, encoding='utf-8') as f:
        nb = json.load(f)

    cells = nb['cells']
    print(f'Loaded {len(cells)} cells from {os.path.basename(SRC)}')

    # ── FIX 1: Cell 2 — remove matplotlib.use('Agg'), add %matplotlib inline ──
    cell2_src = ''.join(cells[2]['source'])
    assert 'matplotlib.use' in cell2_src, "Cell 2 doesn't contain matplotlib.use"

    # Remove the two Agg lines
    new_lines = []
    for line in cell2_src.splitlines(keepends=True):
        if line.strip() == 'import matplotlib':
            continue
        if 'matplotlib.use' in line:
            continue
        new_lines.append(line)

    # Prepend %matplotlib inline as first line
    new_lines = ['%matplotlib inline\n'] + new_lines
    cells[2]['source'] = new_lines
    print('  ✅ Cell 2: removed matplotlib.use("Agg"), added %matplotlib inline')

    # ── FIX 2: Cell 22 — replace registry with real generation code ───────────
    assert ''.join(cells[22]['source']).startswith('# Verify existing'), \
        'Cell 22 is not the expected viz registry — check cell index'
    cells[22]['source'] = SECTION9_CODE.splitlines(keepends=True)
    cells[22]['outputs'] = []
    cells[22]['execution_count'] = None
    print('  ✅ Cell 22: replaced registry with 12-chart generation code')

    # ── FIX 3: Insert verification cell at position 23 ────────────────────────
    verify_cell = make_code_cell(VERIFY_CODE)
    cells.insert(23, verify_cell)
    print('  ✅ Cell 23 (new): inserted EDA verification cell')

    # ── FIX 4: Add plt.show() before every plt.close() in ALL code cells ──────
    patched = 0
    for idx, cell in enumerate(cells):
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if 'plt.savefig' not in src and 'plt.close' not in src:
            continue

        new_src_lines = []
        changed = False
        for line in src.splitlines(keepends=True):
            stripped = line.rstrip('\n').rstrip('\r')
            # Detect lines that call plt.close() but are NOT already preceded by plt.show()
            if re.search(r'\bplt\.close\b', stripped):
                # Only insert plt.show() if the previous non-blank output line is not plt.show()
                # We track via flag
                indent = len(stripped) - len(stripped.lstrip())
                show_line = ' ' * indent + 'plt.show()\n'
                # Check last inserted line
                last_nonblank = next(
                    (l.rstrip() for l in reversed(new_src_lines) if l.strip()), '')
                if 'plt.show()' not in last_nonblank:
                    new_src_lines.append(show_line)
                    changed = True
            new_src_lines.append(line)

        if changed:
            cell['source'] = new_src_lines
            cell['outputs'] = []
            cell['execution_count'] = None
            patched += 1

    print(f'  ✅ Added plt.show() before plt.close() in {patched} cells')

    # ── Save ──────────────────────────────────────────────────────────────────
    nb['cells'] = cells
    with open(DEST, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f'\nSaved → {os.path.basename(DEST)}  ({len(cells)} cells)')


if __name__ == '__main__':
    main()
