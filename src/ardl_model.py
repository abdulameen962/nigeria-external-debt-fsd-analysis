import pandas as pd
import numpy as np
from statsmodels.tsa.ardl import ardl_select_order, ARDL

def estimate_ardl_model(df, dep_var, indep_vars, maxlag=2, maxorder=2, ic='aic'):
    """
    Estimates the ARDL model, selects the optimal lag order, 
    runs the Pesaran et al. (2001) bounds test, and extracts 
    both short-run and long-run relationships.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Preprocessed DataFrame.
    dep_var : str
        Name of the dependent variable.
    indep_vars : list of str
        List of explanatory variables (including centered terms and interaction).
    maxlag : int
        Maximum lag length for the dependent variable.
    maxorder : int or dict
        Maximum lag length for the independent variables.
    ic : str
        Information criterion for lag selection ('aic', 'bic').
        
    Returns:
    --------
    dict
        Dictionary containing fitted results, bounds test, and coefficients.
    """
    print("--------------------------------------------------")
    print(" Estimating Autoregressive Distributed Lag (ARDL) Model")
    print("--------------------------------------------------")
    
    # 1. Optimal Lag Selection
    # Statsmodels expects endog as a Series and exog as a DataFrame.
    # We copy them and apply a datetime index with frequency 'YS' to prevent
    # statsmodels from throwing exog_oos errors during fittedvalues/summary computation.
    endog = df[dep_var].copy()
    exog = df[indep_vars].copy()
    dt_index = pd.to_datetime(df.index, format='%Y')
    dt_index.freq = 'YS'
    endog.index = dt_index
    exog.index = dt_index
    
    # Find the optimal order
    # trend='c' corresponds to Case 3 of Pesaran et al. (2001) - unrestricted intercept, no trend
    sel_res = ardl_select_order(
        endog=endog,
        maxlag=maxlag,
        exog=exog,
        maxorder=maxorder,
        ic=ic,
        trend='c'
    )
    
    # 2. Fit the Optimal ARDL Model (Adjusting FSD lag to >= 1 for UECM compatibility)
    optimal_order = list(sel_res.model.ardl_order)
    adjusted_lags = False
    if optimal_order[0] == 0:
        optimal_order[0] = 1
        adjusted_lags = True

    print(f"Optimal ARDL Lag Selection (Criterion: {ic.upper()}):")
    if adjusted_lags:
        print(f"  - Dependent Variable ({dep_var}) Lags: 1 (Adjusted from 0 for bounds test compatibility)")
    else:
        print(f"  - Dependent Variable ({dep_var}) Lags: {optimal_order[0]}")
        
    for idx, var in enumerate(indep_vars):
        print(f"  - Exogenous Variable ({var}) Lags: {optimal_order[idx+1]}")
    print("")

    order_dict = {var: optimal_order[i+1] for i, var in enumerate(indep_vars)}
    model = ARDL(
        endog=endog,
        lags=optimal_order[0],
        exog=exog,
        order=order_dict,
        trend='c'
    )
    res = model.fit()
    
    # 3. Access the Unrestricted Error Correction Model (UECM)
    from statsmodels.tsa.ardl import UECM
    uecm_model = UECM.from_ardl(model)
    uecm_res = uecm_model.fit()
    
    # 4. Perform the Cointegration Bounds Test (Pesaran, Shin, and Smith, 2001)
    bounds_test = uecm_res.bounds_test(case=3)
    
    # 5. Extract Long-Run Coefficients (Cointegrating Relationship)
    # Statsmodels provides this via ci_summary() on the fitted UECM results
    try:
        lr_summary = uecm_res.ci_summary()
    except Exception as e:
        # Fallback if ci_summary fails
        print(f"[Warning] Failed to generate ci_summary: {e}")
        lr_summary = None
        
    # Extract speed of adjustment (coefficient of the lagged dependent variable in UECM)
    # The lagged dependent variable in UECM is typically named FSD_l1 or similar in params
    uecm_params = uecm_res.params
    uecm_pvalues = uecm_res.pvalues
    uecm_tvalues = uecm_res.tvalues
    uecm_bse = uecm_res.bse
    
    # Speed of adjustment is the coefficient on the lagged level of dep_var in the UECM
    # In statsmodels UECM, it is usually the first parameter after the constant, e.g., 'FSD.L1'
    dep_var_l1_name = f"{dep_var}.L1"
    if dep_var_l1_name in uecm_params:
        speed_of_adj = uecm_params[dep_var_l1_name]
        speed_p_val = uecm_pvalues[dep_var_l1_name]
        speed_t_val = uecm_tvalues[dep_var_l1_name]
    else:
        # Search for any parameter containing L1 and the dependent variable name
        matching = [name for name in uecm_params.index if 'L1' in name and dep_var in name]
        if matching:
            speed_of_adj = uecm_params[matching[0]]
            speed_p_val = uecm_pvalues[matching[0]]
            speed_t_val = uecm_tvalues[matching[0]]
        else:
            speed_of_adj = np.nan
            speed_p_val = np.nan
            speed_t_val = np.nan
            
    # Calculate R-squared and Adjusted R-squared manually from OLS residuals
    estimation_sample_y = endog.loc[res.resid.index]
    tss = ((estimation_sample_y - estimation_sample_y.mean()) ** 2).sum()
    rss = (res.resid ** 2).sum()
    r_squared = 1 - (rss / tss) if tss != 0 else np.nan
    
    n = len(res.resid)
    k = len(res.params)
    adj_r_squared = 1 - ((1 - r_squared) * (n - 1) / (n - k)) if (n - k) > 0 else np.nan

    print("ARDL estimation completed successfully.")
    
    # Return structured results
    return {
        'ardl_results': res,
        'uecm_results': uecm_res,
        'bounds_test': bounds_test,
        'long_run_summary': lr_summary,
        'speed_of_adjustment': speed_of_adj,
        'speed_p_val': speed_p_val,
        'speed_t_val': speed_t_val,
        'optimal_order': optimal_order,
        'r_squared': r_squared,
        'adj_r_squared': adj_r_squared,
        'aic': res.aic,
        'bic': res.bic
    }

def print_ardl_report(results_dict):
    """
    Prints a formatted, publication-grade academic report of the ARDL estimation.
    """
    res = results_dict['ardl_results']
    uecm_res = results_dict['uecm_results']
    bt = results_dict['bounds_test']
    
    print("\n======================================================================")
    print("                     ARDL EMPIRICAL MODEL REPORT                      ")
    print("======================================================================")
    print(f"Model Fit Summary:")
    print(f"  R-squared:         {results_dict['r_squared']:.4f}")
    print(f"  Adjusted R-squared: {results_dict['adj_r_squared']:.4f}")
    print(f"  Akaike Info Crit:  {results_dict['aic']:.4f}")
    print(f"  Schwarz Bayesian:  {results_dict['bic']:.4f}")
    print("----------------------------------------------------------------------")
    
    # 1. Bounds Test Table
    print("COINTEGRATION BOUNDS TEST (Pesaran et al., 2001)")
    print(f"  Test Case: Case 3 (Unrestricted Intercept, No Trend)")
    print(f"  Calculated F-statistic: {bt.stat:.4f}")
    
    # Extract critical values from bounds test object
    # statsmodels bounds test results has critical_values property which is a DataFrame
    cv = bt.crit_vals
    print("\n  Critical Value Bounds:")
    print("  Significance Level |  I(0) Bound (Lower)  |  I(1) Bound (Upper)")
    print("  -------------------|----------------------|--------------------")
    sig_mapping = {'10%': 90.0, '5%': 95.0, '1%': 99.0}
    for sig_label, sig_val in sig_mapping.items():
        if isinstance(cv, pd.DataFrame):
            idx_val = sig_val if sig_val in cv.index else sig_label
            lower = cv.loc[idx_val].iloc[0]
            upper = cv.loc[idx_val].iloc[1]
        else:
            lower = cv[sig_label][0]
            upper = cv[sig_label][1]
        print(f"         {sig_label:<11} |        {lower:.4f}        |       {upper:.4f}")
    
    # Check for cointegration
    # If F-stat > Upper Bound at 5%, reject null -> cointegrated
    idx_5 = 95.0 if 95.0 in cv.index else '5%'
    if isinstance(cv, pd.DataFrame):
        upper_5 = cv.loc[idx_5].iloc[1]
        lower_5 = cv.loc[idx_5].iloc[0]
    else:
        upper_5 = cv['5%'][1]
        lower_5 = cv['5%'][0]
        
    print("\n  Decision Rule:")
    if bt.stat > upper_5:
        print("  -> F-stat > I(1) Upper Bound at 5% significance: Cointegration exists.")
        print("     Reject the Null of No Cointegration. A long-run relationship is confirmed.")
    elif bt.stat < lower_5:
        print("  -> F-stat < I(0) Lower Bound at 5% significance: No cointegration.")
        print("     Accept the Null of No Cointegration.")
    else:
        print("  -> F-stat falls between I(0) and I(1) bounds at 5% significance: Inconclusive.")
        
    print("----------------------------------------------------------------------")
    
    # 2. Speed of Adjustment
    spd = results_dict['speed_of_adjustment']
    p_val = results_dict['speed_p_val']
    print("SPEED OF ADJUSTMENT (Error Correction Coefficient):")
    print(f"  ECT(t-1) coefficient (phi): {spd:.4f}")
    print(f"  t-statistic:              {results_dict['speed_t_val']:.4f}")
    print(f"  p-value:                  {p_val:.4f}")
    
    if not np.isnan(spd):
        if spd < 0 and p_val < 0.05:
            print("  -> The Error Correction Term is negative and statistically significant.")
            print(f"     This confirms the long-run stability. Speed of adjustment is {abs(spd)*100:.2f}% per year.")
        else:
            print("  -> WARNING: The ECT is either positive or statistically insignificant.")
            print("     This violates standard long-run equilibrium adjustment conditions.")
    print("----------------------------------------------------------------------")
    
    # 3. Long-run Coefficients
    print("LONG-RUN COEFFICIENTS (ci_summary):")
    if results_dict['long_run_summary'] is not None:
        print(results_dict['long_run_summary'])
    else:
        print("Long-run summary unavailable.")
    print("======================================================================\n")

if __name__ == '__main__':
    # Quick test with real dataset
    import os
    from src.data_loader import load_and_preprocess_data
    
    csv_path = os.path.join('data', 'nigeria_debt_data.csv')
    if os.path.exists(csv_path):
        df = load_and_preprocess_data(csv_path)
        dep_var = 'FSD'
        indep_vars = ['EXTDc', 'INSTc', 'EXTDc_INSTc', 'INFL', 'GDPPC', 'TOP']
        
        results = estimate_ardl_model(df, dep_var, indep_vars)
        print_ardl_report(results)
    else:
        print("Please run fetch_real_data.py first.")
