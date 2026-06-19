# Nigeria External Debt, Institutional Quality, and Financial Sector Development Analysis (1996–2023)

This repository contains the complete, automated econometric analysis pipeline for the undergraduate thesis investigating the relationship between **External Debt**, **Institutional Quality (WGI)**, and **Financial Sector Development (FSD)** in Nigeria.

The research design, variables, model specification, and diagnostic tests are built to align directly with the methodology described in [Project_Chapters_1_2_3_Updated.pdf](Project_Chapters_1_2_3_Updated.pdf).

---

## Recommended Repository Name
**`nigeria-external-debt-fsd-analysis`**

---

## Project Overview

This project implements a modular Python-based econometric pipeline that:
1. **Fetches Real Data** directly from the World Bank API (World Development Indicators and Worldwide Governance Indicators).
2. **Preprocesses and Cleans** the time series (1996–2023), including linear interpolation for biennial governance indicators and mean-centering of the variables to reduce multicollinearity in the interaction term.
3. **Conducts Unit Root Tests** (Augmented Dickey-Fuller and Zivot-Andrews with endogenous structural breaks).
4. **Performs Cointegration Bounds Testing** using the Autoregressive Distributed Lag (ARDL) framework (Pesaran et al., 2001, Case 3).
5. **Estimates Long-Run Levels & Short-Run Dynamics** via the Unrestricted Error Correction Model (UECM).
6. **Validates Models** with a comprehensive suite of post-estimation diagnostic checks (Normality, Heteroskedasticity, Serial Correlation, ARCH, and Ramsey RESET).
7. **Runs Toda-Yamamoto Modified Granger Causality** to establish directional causality.
8. **Outputs Publication-Grade Visualizations** (historical trends, correlation matrix, CUSUM/CUSUMSQ parameter stability, and the interaction marginal effects plot).
9. **Compiles a Thesis-Ready Academic Report** directly into Markdown format.

---

## Directory Structure

```text
├── data/
│   └── nigeria_debt_data.csv       # The preprocessed real-world dataset
├── output/
│   ├── empirical_report.md          # Completed Chapter 4 empirical report
│   ├── variable_trends.png          # Chronological overlay plot
│   ├── correlation_matrix.png       # Correlation heatmap
│   ├── cusum_stability.png          # CUSUM parameter stability plot
│   ├── cusum_squares_stability.png  # CUSUMSQ parameter stability plot
│   └── interaction_marginal_effect.png # Debt-Institution marginal effects plot
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Centers variables & constructs interaction term
│   ├── unit_root.py                 # Runs ADF and Zivot-Andrews tests
│   ├── ardl_model.py                # Estimates ARDL model & Cointegration bounds test
│   ├── diagnostics.py               # Runs residual diagnostic tests
│   ├── robustness.py                # Performs OLS benchmark & Toda-Yamamoto causality
│   └── visualization.py             # Generates all professional plots
├── fetch_real_data.py               # World Bank and WGI API downloader script
├── run_analysis.py                  # Main orchestration script
├── Project_Chapters_1_2_3_Updated.pdf # Thesis Chapters 1–3
└── requirements.txt                 # Dependencies list
```

---

## Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/yourusername/nigeria-external-debt-fsd-analysis.git
   cd nigeria-external-debt-fsd-analysis
   ```

2. **Set Up a Virtual Environment** (optional but recommended):
   ```bash
   python -m venv env
   # On Windows:
   .\env\Scripts\activate
   # On macOS/Linux:
   source env/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: The pipeline has been optimized to run without external markdown formatting packages (like `tabulate`), relying on a custom lightweight table generator instead.*

---

## How to Run the Pipeline

### Step 1: Fetch the Real Dataset
Run the data fetching script. It makes live API calls to the World Bank to retrieve the official, real-world macroeconomic metrics and WGI indicators for Nigeria from 1996 to 2023:
```bash
python fetch_real_data.py
```
This script automatically:
* Retrieves Privat Credit (% of GDP), External Debt (DOD, current USD), GDP (current USD), Inflation (annual %), GDP per Capita (constant 2015 USD), and Trade Openness (% of GDP).
* Calculates the Debt-to-GDP ratio (`EXTD`).
* Interpolates missing years in Worldwide Governance Indicators (WGI) to build a composite institutional index (`INST`).
* Saves the results to `data/nigeria_debt_data.csv`.

### Step 2: Run the Econometric Analysis
Run the main analysis script to execute all models, run diagnostics, plot results, and compile the report:
```bash
python run_analysis.py
```

---

## Checking the Empirical Output

All outputs are automatically generated in the `output/` directory:

1. **Chapter 4 Thesis Report**:
   Read or copy the completed empirical report at **[output/empirical_report.md](output/empirical_report.md)**.
   This document is fully structured with standard academic sections (Stationarity, Cointegration, Long-Run, Short-Run ECM, post-estimation diagnostics, and Toda-Yamamoto causality tables) and can be easily converted to Word, PDF, or LaTeX.

2. **Diagnostic & Visual Analysis Plots**:
   * **`output/variable_trends.png`**: Inspect the historical macroeconomic trends.
   * **`output/correlation_matrix.png`**: Examine the correlation coefficients.
   * **`output/cusum_stability.png` & `output/cusum_squares_stability.png`**: Verify that model coefficients are stable within the 5% critical boundaries.
   * **`output/interaction_marginal_effect.png`**: This crucial plot illustrates the moderating role of institutions. It plots the marginal effect of External Debt on Financial Sector Development ($d(FSD)/d(EXTD)$) as a function of Institutional Quality ($INSTc$), showing the confidence intervals and highlighting the institutional threshold above which external debt starts to have a positive impact.
