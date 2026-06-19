import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey,
    het_breuschpagan,
    het_arch,
    linear_reset
)
from statsmodels.stats.outliers_influence import variance_inflation_factor

def run_all_diagnostics(results_dict):
    """
    Runs comprehensive post-estimation diagnostic tests on the ARDL residuals.
    
    Parameters:
    -----------
    results_dict : dict
        Results dictionary returned by estimate_ardl_model.
        
    Returns:
    --------
    dict
        Dictionary of diagnostic results.
    """
    res = results_dict['ardl_results']
    uecm_res = results_dict['uecm_results']
    
    # Extract residuals from the estimated UECM model
    residuals = uecm_res.resid
    
    # 1. Jarque-Bera Normality Test
    jb_stat, jb_pval, skew, kurt = jarque_bera(residuals)
    
    # Get the UECM design matrix (which is the actual regression model fitted)
    # This allows us to run OLS-based diagnostic tests safely
    endog = uecm_res.model._y
    exog = uecm_res.model._x
    exog_names = uecm_res.model.exog_names
    
    # Fit OLS representation for diagnostics
    ols_model = sm.OLS(endog, exog)
    ols_res = ols_model.fit()
    
    # 2. Breusch-Godfrey LM Serial Correlation Test
    # Test for lag 1 and lag 2 serial correlation
    bg_stat_1, bg_pval_1, _, _ = acorr_breusch_godfrey(ols_res, nlags=1)
    bg_stat_2, bg_pval_2, _, _ = acorr_breusch_godfrey(ols_res, nlags=2)
    
    # 3. Breusch-Pagan-Godfrey Heteroskedasticity Test
    bp_stat, bp_pval, bp_fstat, bp_fpval = het_breuschpagan(residuals, exog)
    
    # 4. ARCH LM Test for Conditional Heteroskedasticity
    # For annual data, check ARCH(1)
    arch_stat, arch_pval, arch_fstat, arch_fpval = het_arch(residuals, maxlag=1)
    
    # 5. Ramsey RESET Specification Test
    # Tests if powers of fitted values are significant (neglected nonlinearity)
    try:
        # linear_reset uses chi-square by default
        reset_res = linear_reset(ols_res, power=3, use_f=True)
        reset_stat = reset_res.statistic
        reset_pval = reset_res.pvalue
    except Exception as e:
        reset_stat = np.nan
        reset_pval = np.nan
        print(f"[Warning] Ramsey RESET test failed: {e}")
        
    # 6. Multicollinearity: Variance Inflation Factor (VIF)
    vifs = []
    # Loop over columns of exog, ignoring the constant if present
    for i, name in enumerate(exog_names):
        if name.lower() in ['const', 'intercept']:
            vif_val = np.nan
        else:
            try:
                vif_val = variance_inflation_factor(exog, i)
            except Exception:
                vif_val = np.nan
        vifs.append({'Variable': name, 'VIF': vif_val})
    vif_df = pd.DataFrame(vifs).dropna().reset_index(drop=True)
    
    # Compile diagnostic statistics into a DataFrame
    diag_tests = [
        {
            'Test Name': 'Jarque-Bera (Normality)',
            'Null Hypothesis (H0)': 'Residuals are normally distributed',
            'Statistic': jb_stat,
            'p-value': jb_pval,
            'Status': 'Passed (No violation)' if jb_pval > 0.05 else 'Failed (Violation)'
        },
        {
            'Test Name': 'Breusch-Godfrey LM (Serial Corr, lag 1)',
            'Null Hypothesis (H0)': 'No serial correlation in residuals',
            'Statistic': bg_stat_1,
            'p-value': bg_pval_1,
            'Status': 'Passed (No violation)' if bg_pval_1 > 0.05 else 'Failed (Violation)'
        },
        {
            'Test Name': 'Breusch-Godfrey LM (Serial Corr, lag 2)',
            'Null Hypothesis (H0)': 'No serial correlation in residuals',
            'Statistic': bg_stat_2,
            'p-value': bg_pval_2,
            'Status': 'Passed (No violation)' if bg_pval_2 > 0.05 else 'Failed (Violation)'
        },
        {
            'Test Name': 'Breusch-Pagan-Godfrey (Hetero)',
            'Null Hypothesis (H0)': 'Residuals are homoskedastic (constant variance)',
            'Statistic': bp_stat,
            'p-value': bp_pval,
            'Status': 'Passed (No violation)' if bp_pval > 0.05 else 'Failed (Violation)'
        },
        {
            'Test Name': 'ARCH LM (Conditional Hetero)',
            'Null Hypothesis (H0)': 'No ARCH effects (volatility clustering)',
            'Statistic': arch_stat,
            'p-value': arch_pval,
            'Status': 'Passed (No violation)' if arch_pval > 0.05 else 'Failed (Violation)'
        },
        {
            'Test Name': 'Ramsey RESET (Specification)',
            'Null Hypothesis (H0)': 'Model is correctly specified (no omitted nonlinearity)',
            'Statistic': reset_stat,
            'p-value': reset_pval,
            'Status': 'Passed (No violation)' if reset_pval > 0.05 else 'Failed (Violation)'
        }
    ]
    diag_df = pd.DataFrame(diag_tests)
    
    # Print Diagnostics Table to console
    print("\n----------------------------------------------------------------------")
    print("                     POST-ESTIMATION DIAGNOSTICS                      ")
    print("----------------------------------------------------------------------")
    print(diag_df[['Test Name', 'Statistic', 'p-value', 'Status']])
    print("----------------------------------------------------------------------")
    
    # Print VIF summary
    print("\nVariance Inflation Factors (VIF) - Multicollinearity Check:")
    print(vif_df.to_string(index=False))
    print("----------------------------------------------------------------------\n")
    
    return {
        'diagnostics_summary': diag_df,
        'vif_table': vif_df,
        'skewness': skew,
        'kurtosis': kurt
    }

if __name__ == '__main__':
    # Quick test with real dataset
    import os
    from src.data_loader import load_and_preprocess_data
    from src.ardl_model import estimate_ardl_model
    
    csv_path = os.path.join('data', 'nigeria_debt_data.csv')
    if os.path.exists(csv_path):
        df = load_and_preprocess_data(csv_path)
        dep_var = 'FSD'
        indep_vars = ['EXTDc', 'INSTc', 'EXTDc_INSTc', 'INFL', 'GDPPC', 'TOP']
        
        results = estimate_ardl_model(df, dep_var, indep_vars)
        run_all_diagnostics(results)
    else:
        print("Please run fetch_real_data.py first.")
