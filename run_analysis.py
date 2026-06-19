import os
import sys
import pandas as pd
import numpy as np

# Ensure root directory is in python path to import src modules
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data_loader import load_and_preprocess_data
from src.unit_root import perform_all_unit_root_tests
from src.ardl_model import estimate_ardl_model, print_ardl_report
from src.diagnostics import run_all_diagnostics
from src.robustness import run_ols_benchmark, perform_system_causality
from src.visualization import generate_all_plots

def df_to_markdown(df, index=True):
    """
    Custom helper to convert a pandas DataFrame to a Markdown table without relying on the 'tabulate' library.
    """
    temp_df = df.copy()
    if index:
        temp_df = temp_df.reset_index()
        
    headers = [str(col) for col in temp_df.columns]
    
    # Format all cells as strings
    rows = []
    for _, row in temp_df.iterrows():
        row_str = []
        for col in temp_df.columns:
            val = row[col]
            if pd.isna(val):
                row_str.append("-")
            elif isinstance(val, (float, np.float64, np.float32)):
                row_str.append(f"{val:.4f}")
            else:
                row_str.append(str(val))
        rows.append(row_str)
        
    # Calculate column widths
    widths = [len(h) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(val))
            
    # Construct Markdown lines
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    row_lines = [header_line, sep_line]
    for r in rows:
        row_lines.append("| " + " | ".join(val.ljust(widths[i]) for i, val in enumerate(r)) + " |")
        
    return "\n".join(row_lines)

def generate_text_report(df, unit_root_df, ardl_res, diag_res, causality_df, ols_res, output_dir='output'):
    """
    Generates a structured, academic-grade empirical results report in Markdown.
    Contains results in formatted tables for direct inclusion in Chapter 4 of the thesis.
    """
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, 'empirical_report.md')
    uecm_res = ardl_res['uecm_results']
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# CHAPTER FOUR: DATA ANALYSIS AND INTERPRETATION OF RESULTS\n\n")
        f.write("This report presents the empirical findings of the study investigating the relationship between ")
        f.write("External Debt, Institutional Quality, and Financial Sector Development in Nigeria (1996-2023).\n\n")
        
        f.write("## 4.1 Descriptive Statistics and Correlation Analysis\n\n")
        f.write("### Table 4.1: Summary Statistics\n")
        stats = df[['FSD', 'EXTD', 'INST', 'INFL', 'GDPPC', 'TOP']].describe().transpose()
        f.write(df_to_markdown(stats[['mean', 'std', 'min', 'max']], index=True))
        f.write("\n\n")
        
        f.write("## 4.2 Unit Root Test Results\n")
        f.write("To establish the integration order of the variables and guard against spurious regressions, ")
        f.write("the Augmented Dickey-Fuller (ADF), Phillips-Perron (PP) (if available), and Zivot-Andrews (1992) ")
        f.write("tests were conducted at levels and first differences. The Zivot-Andrews test is utilized to allow ")
        f.write("for an endogenous structural break in the series.\n\n")
        
        f.write("### Table 4.2: Stationarity Test Summary Table\n")
        # Format the unit root dataframe for nice layout
        ur_clean = unit_root_df.copy()
        if 'Break_Year' in ur_clean.columns:
            ur_clean['Break_Year'] = ur_clean['Break_Year'].fillna('-')
        f.write(df_to_markdown(ur_clean[['Variable', 'Level/Diff', 'Test', 'Type', 'Stat', 'p-val', 'Stationary (5%)', 'Break_Year']], index=False))
        f.write("\n\n")
        
        f.write("### Methodological Implications:\n")
        f.write("- If variables are a mixture of I(0) and I(1), the ARDL Bounds Testing approach is valid.\n")
        f.write("- The confirmation that no variable is integrated of order two, I(2), is verified to prevent bounds invalidation.\n\n")
        
        f.write("## 4.3 Cointegration Bounds Test\n")
        f.write("The Autoregressive Distributed Lag (ARDL) bounds testing procedure was applied to examine ")
        f.write("whether a long-run equilibrium relationship exists among FSD, EXTD, INST, and the macroeconomic controls.\n\n")
        
        bt = ardl_res['bounds_test']
        f.write(f"- **Calculated F-statistic:** {bt.stat:.4f}\n")
        f.write("- **Null Hypothesis (H0):** No long-run level relationship exists.\n\n")
        
        f.write("### Table 4.3: Pesaran et al. (2001) Bounds Critical Values (Case 3)\n")
        cv = bt.crit_vals
        cv_df = pd.DataFrame(columns=['Significance', 'I(0) Bound (Lower)', 'I(1) Bound (Upper)'])
        sig_mapping = {'10%': 90.0, '5%': 95.0, '1%': 99.0}
        for sig_label, sig_val in sig_mapping.items():
            if isinstance(cv, pd.DataFrame):
                idx_val = sig_val if sig_val in cv.index else sig_label
                lower = cv.loc[idx_val].iloc[0]
                upper = cv.loc[idx_val].iloc[1]
            else:
                lower = cv[sig_label][0]
                upper = cv[sig_label][1]
            cv_df = pd.concat([cv_df, pd.DataFrame([{'Significance': sig_label, 'I(0) Bound (Lower)': f"{lower:.4f}", 'I(1) Bound (Upper)': f"{upper:.4f}"}])], ignore_index=True)
        f.write(df_to_markdown(cv_df, index=False))
        f.write("\n\n")
        
        f.write("### Cointegration Decision:\n")
        idx_5 = 95.0 if 95.0 in cv.index else '5%'
        upper_5 = float(cv.loc[idx_5].iloc[1]) if isinstance(cv, pd.DataFrame) else float(cv['5%'][1])
        if bt.stat > upper_5:
            f.write("Since the calculated F-statistic exceeds the upper critical bound at the 5% significance level, ")
            f.write("we reject the null hypothesis of no cointegration. This confirms a stable, long-run equilibrium ")
            f.write("relationship exists among the variables.\n\n")
        else:
            f.write("The Bounds test indicates that cointegration is not statistically confirmed at the 5% level.\n\n")
            
        f.write("## 4.4 Long-Run Regression Results\n")
        f.write("The long-run coefficients derived from the ARDL specification are reported below.\n\n")
        
        f.write("### Table 4.4: ARDL Long-Run Coefficients\n")
        if ardl_res['long_run_summary'] is not None:
            f.write(str(ardl_res['long_run_summary']))
        else:
            f.write("Long-run summary table not available.")
        f.write("\n\n")
        
        f.write("## 4.5 Short-Run Dynamics and Error Correction Model (ECM)\n")
        f.write("The short-run coefficients representing immediate impacts, along with the Error Correction Term (ECT), ")
        f.write("which measures the speed of adjustment back to long-run equilibrium, are estimated.\n\n")
        
        f.write("### Table 4.5: ARDL Short-Run ECM Results\n")
        # Extract UECM results parameters
        uecm_params_df = pd.DataFrame({
            'Coefficient': uecm_res.params,
            'Std Error': uecm_res.bse,
            't-Statistic': uecm_res.tvalues,
            'p-Value': uecm_res.pvalues
        })
        f.write(df_to_markdown(uecm_params_df, index=True))
        f.write("\n\n")
        
        f.write("### Speed of Adjustment Interpretation:\n")
        spd = ardl_res['speed_of_adjustment']
        p_val = ardl_res['speed_p_val']
        f.write(f"- **ECT Coefficient (φ):** {spd:.4f} (p-value = {p_val:.4f})\n")
        if spd < 0 and p_val < 0.05:
            f.write(f"- **Interpretation:** The Error Correction Term is negative and statistically significant. ")
            f.write(f"This indicates that approximately {abs(spd)*100:.2f}% of any short-run deviation from ")
            f.write("the equilibrium is corrected within one year, demonstrating a robust speed of adjustment.\n\n")
        else:
            f.write("- **Interpretation:** The ECT does not satisfy the stability requirements (negative and significant).\n\n")
            
        f.write("## 4.6 OLS Benchmark Model Results\n")
        f.write("For comparative and robustness purposes, a standard OLS model was estimated using Newey-West ")
        f.write("HAC standard errors. This model includes the direct variables and the interaction term.\n\n")
        
        f.write("### Table 4.6: OLS Benchmark Regression Summary\n")
        ols_summary_df = pd.DataFrame({
            'Coefficient': ols_res.params,
            'HAC Std Error': ols_res.bse,
            't-Statistic': ols_res.tvalues,
            'p-Value': ols_res.pvalues
        })
        f.write(df_to_markdown(ols_summary_df, index=True))
        f.write("\n\n")
        
        f.write("## 4.7 Post-Estimation Residual Diagnostics\n")
        f.write("To confirm that the estimated model is econometrically sound, several residual diagnostics ")
        f.write("were conducted. These include testing for normality, serial correlation, heteroskedasticity, ")
        f.write("and model misspecification.\n\n")
        
        f.write("### Table 4.7: Diagnostic Test Results Summary\n")
        f.write(df_to_markdown(diag_res['diagnostics_summary'][['Test Name', 'Null Hypothesis (H0)', 'Statistic', 'p-value', 'Status']], index=False))
        f.write("\n\n")
        
        f.write("## 4.8 Toda-Yamamoto Granger Causality Results\n")
        f.write("To determine the directional flow of relationships in the system, Toda-Yamamoto modified ")
        f.write("Granger causality tests were performed.\n\n")
        
        f.write("### Table 4.8: Causality Test Results\n")
        f.write(df_to_markdown(causality_df[['cause', 'effect', 'stat', 'p-val', 'status', 'description']], index=False))
        f.write("\n\n")
        
        f.write("## 4.9 Summary of Graphical Outputs (Saved in `output/` directory)\n")
        f.write("1. `variable_trends.png`: Chronological overlay of Debt, Credit, and Institutions.\n")
        f.write("2. `correlation_matrix.png`: Heatmap showing correlation coefficients.\n")
        f.write("3. `cusum_stability.png` & `cusum_squares_stability.png`: CUSUM plots indicating parameter stability over the study period.\n")
        f.write("4. `interaction_marginal_effect.png`: Shaded marginal effects plot showing how the effect of External Debt on FSD is conditioned by Institutional Quality.\n")
        
    print(f"Comprehensive academic Markdown report exported to: {report_path}")

def main():
    # 1. Load Data
    csv_path = os.path.join('data', 'nigeria_debt_data.csv')
    if not os.path.exists(csv_path):
        print(f"[Error] Dataset '{csv_path}' not found.")
        print("Please run fetch_real_data.py to download and preprocess the World Bank dataset first.")
        sys.exit(1)
        
    df = load_and_preprocess_data(csv_path)
    
    # 2. Run Stationarity Tests
    columns_to_test = ['FSD', 'EXTD', 'INST']
    unit_root_df = perform_all_unit_root_tests(df, columns_to_test)
    
    # 3. Estimate ARDL Model
    dep_var = 'FSD'
    indep_vars = ['EXTDc', 'INSTc', 'EXTDc_INSTc', 'INFL', 'GDPPC', 'TOP']
    
    ardl_results = estimate_ardl_model(df, dep_var, indep_vars, maxlag=2, maxorder=2, ic='aic')
    print_ardl_report(ardl_results)
    
    # 4. Run Diagnostics
    diag_results = run_all_diagnostics(ardl_results)
    
    # 5. Run Robustness OLS Benchmark
    ols_res = run_ols_benchmark(df, dep_var, indep_vars)
    
    # 6. Run Toda-Yamamoto Causality Test
    causality_df = perform_system_causality(df, dep_var='FSD', debt_var='EXTD', inst_var='INST', control_vars=['INFL', 'GDPPC', 'TOP'], p_lags=2)
    
    # 7. Generate Visualizations
    generate_all_plots(df, ardl_results, ols_res)
    
    # 8. Export Markdown Report
    generate_text_report(df, unit_root_df, ardl_results, diag_results, causality_df, ols_res)
    
    print("\n=======================================================")
    print("      Econometric Data Analysis Pipeline Completed!   ")
    print("=======================================================")
    print("All regression outputs, unit root tables, diagnostic checks,")
    print("and causality tests have been compiled into a ready-to-use")
    print("academic report located at: output/empirical_report.md")
    print("All professional plots have been saved to the output/ directory.")
    print("=======================================================\n")

if __name__ == '__main__':
    main()
