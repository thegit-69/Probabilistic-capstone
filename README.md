# 🎬 StreamPulse: Intelligent A/B Testing Framework for OTT Platforms

An automated, probabilistic inferential statistics dashboard built with **Python**, **Streamlit**, **SciPy**, and **Plotly** to evaluate User Interface (UI) and User Experience (UX) optimizations on OTT media platforms.

---

## 📌 Features & Architecture

- 🧹 **Automated Data Cleaning & Normalization (`src/data_processor.py`)**:
  - Cleans messy labels in the `group` column (`con`, `con `, `a`, `A`, `exp`, `Exp`, `b`, `B`) into strict binary categories (`Control` vs `Variant`).
  - Standardizes `device_type` and fixes typos in `referral_source` (`seach` ➔ `Search`).
  - Statistical outlier removal on `session_time` using configurable mathematical rules (3-Sigma, 2-Sigma, Tukey's IQR 1.5x, 99th Percentile).
- 🔬 **Inferential Statistics Engine (`src/stats_engine.py`)**:
  - **Large Sample Difference in Proportions (Z-Test)** for Click-Through Rate (CTR).
  - **Welch's Two-Sample Difference in Means (t-test / Z-test)** for Session Watch Duration.
  - Statistical Power ($1 - \beta$) & Minimum Detectable Effect (MDE) calculations.
  - Granular hypothesis testing segmented by user device and acquisition channel.
  - Automated executive business verdict & decision logic generation.
- 📊 **Probabilistic Visualization Engine (`src/visualizer.py`)**:
  - Gaussian normal distribution under the null hypothesis ($H_0$) showing shaded critical rejection regions ($\pm Z_{\alpha/2}$) and observed test statistics.
  - Overlaid sampling distribution curves with 95% confidence intervals.
  - Kernel Density Estimation (KDE) and box plot diagnostics for session watch duration.
  - Cohort conversion rate comparison bar charts.
  - Daily longitudinal trend tracking.
- 🖥️ **Interactive Streamlit Web Dashboard (`app.py`)**:
  - Modern OTT dark aesthetic with glassmorphic cards and glowing status badges.
  - Side-by-side visual mockup comparison of Control UI (Traditional Layout) vs Variant UI (AI-driven Match & Dynamic Video Hero).
  - Real-time parameter controls ($\alpha$ level, hypothesis test direction, outlier strategy, cohort filters).
  - Data hygiene telemetry and cleaned dataset CSV exporter.

---

## 🚀 Getting Started

### 1. Requirements & Installation
Ensure Python 3.10+ is installed, then install dependencies:

```bash
pip install streamlit scipy statsmodels pandas numpy matplotlib seaborn plotly pytest
```

### 2. Running Automated Tests
Run the unit test suite to verify statistical calculations and data cleaning:

```bash
python -m pytest tests/test_engine.py -v
```

### 3. Launching the Web Dashboard
Start the interactive Streamlit dashboard:

```bash
streamlit run app.py
```
The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## 📐 Mathematical Formulation

### 1. Large Sample Test for Difference in Proportions (CTR)
For Control ($n_c, x_c$) and Variant ($n_v, x_v$):
$$\hat{p}_{\text{pool}} = \frac{x_c + x_v}{n_c + n_v}$$
$$SE = \sqrt{\hat{p}_{\text{pool}}(1 - \hat{p}_{\text{pool}})\left(\frac{1}{n_c} + \frac{1}{n_v}\right)}$$
$$Z = \frac{p_v - p_c}{SE}$$
$$\text{p-value} = 2 \cdot (1 - \Phi(|Z|))$$

### 2. Welch's Test for Difference in Means (Session Time)
$$SE_{\text{diff}} = \sqrt{\frac{s_c^2}{n_c} + \frac{s_v^2}{n_v}}$$
$$t = \frac{\bar{x}_v - \bar{x}_c}{SE_{\text{diff}}}$$
$$df = \frac{\left(\frac{s_c^2}{n_c} + \frac{s_v^2}{n_v}\right)^2}{\frac{(s_c^2/n_c)^2}{n_c - 1} + \frac{(s_v^2/n_v)^2}{n_v - 1}}$$

---

## 📁 Repository Structure

```
├── app.py                      # Main Streamlit dashboard application
├── prd.md                      # Product Requirements Document
├── ab_test_dataset.csv         # Raw OTT interaction dataset (200k+ rows)
├── assets/                     # UI Mockup images for Control and Variant
│   ├── control_ui.jpg
│   └── variant_ui.jpg
├── src/
│   ├── data_processor.py       # Data cleaning, normalization, outlier removal
│   ├── stats_engine.py         # Inferential statistics & decision engine
│   └── visualizer.py           # Gaussian plots, density plots, segment charts
└── tests/
    └── test_engine.py          # Pytest automated test suite
```
