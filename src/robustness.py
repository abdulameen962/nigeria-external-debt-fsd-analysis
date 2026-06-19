import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.api import VAR

def run_ols_benchmark(df, dep_var, indep_vars):
    """
    Fits a standard OLS model as a baseline/benchmark.
    Uses Newey-West (HAC) robust standard errors to account for serial 
    correlation and heteroskedasticity.
    """
    print("--------------------------------------------------")
    print(" Estimating OLS Benchmark Model (with HAC Standard Errors)")
    print("--------------------------------------------------")
    
    y = df[dep_var]
    X = sm.add_constant(df[indep_vars])
    
    # Fit OLS model
    model = sm.OLS(y, X)
    # HAC correction (Newey-West) is critical for time-series OLS to avoid spurious significance
    results = model.fit(cov_type='HAC', cov_kwds={'maxlags': 1})
    
    print("OLS benchmark estimation completed.")
    return results

def run_toda_yamamoto_test(df, cause, effect, control_vars, p_lags, d_max=1):
    """
    Performs the Toda-Yamamoto (1995) modified Granger causality test.
    This test verifies the directional causality between a causing variable 
    and an effect variable, controlling for other macroeconomic variables, 
    in a VAR framework of lag (p + d_max).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset containing the variables.
    cause : str
        The variable hypothesized to cause the effect (e.g., 'EXTD').
    effect : str
        The variable being caused (e.g., 'FSD').
    control_vars : list of str
        Other variables in the system to control for (e.g., ['INST', 'INFL', 'GDPPC']).
    p_lags : int
        Optimal lag length selected for the VAR model (usually 1 or 2).
    d_max : int
        Maximum order of integration of the variables (usually 1 for macroeconomic data).
        
    Returns:
    --------
    dict
        Wald statistic, p-value, and test summary.
    """
    total_lags = p_lags + d_max
    all_vars = [effect, cause] + control_vars
    
    # Create lag variables
    lagged_data = pd.DataFrame(index=df.index)
    lagged_data[effect] = df[effect]
    
    # Generate lags for all variables in the VAR system
    lag_cols_to_test = []
    all_lag_cols = []
    
    for var in all_vars:
        for lag in range(1, total_lags + 1):
            col_name = f"{var}_lag_{lag}"
            lagged_data[col_name] = df[var].shift(lag)
            all_lag_cols.append(col_name)
            if var == cause and lag <= p_lags:
                lag_cols_to_test.append(col_name)
                
    # Drop rows with NaN due to lagging
    reg_df = lagged_data.dropna()
    
    # Dependent variable is the effect variable today
    y = reg_df[effect]
    # Independent variables are all lags of all variables in the system plus a constant
    X = sm.add_constant(reg_df[all_lag_cols])
    
    # Fit the OLS model for this specific VAR equation
    ols_model = sm.OLS(y, X)
    ols_res = ols_model.fit()
    
    # Construct the Wald restriction hypothesis string:
    # H0: cause_lag_1 = 0, cause_lag_2 = 0, ..., cause_lag_p = 0
    # Note we do NOT restrict the extra d_max lags (lags > p_lags)
    hypotheses = [f"{col} = 0" for col in lag_cols_to_test]
    hypothesis_str = ", ".join(hypotheses)
    
    # Run Wald test (using Chi-square distribution, use_f=False)
    wald_test = ols_res.wald_test(hypothesis_str, use_f=False)
    
    stat = float(wald_test.statistic.item())
    # wald_test.pvalue is sometimes returned as a 2D array, let's extract the float
    pval = float(wald_test.pvalue)
    
    status = "Reject H0 (Causality exists)" if pval < 0.05 else "Accept H0 (No Causality)"
    
    return {
        'cause': cause,
        'effect': effect,
        'stat': stat,
        'p-val': pval,
        'df': p_lags,
        'status': status,
        'description': f"Toda-Yamamoto Causality: {cause} -> {effect} (VAR order = {p_lags} + {d_max})"
    }

def perform_system_causality(df, dep_var, debt_var, inst_var, control_vars, p_lags=2, d_max=1):
    """
    Runs key Toda-Yamamoto causality directions of interest:
    1. EXTD -> FSD (Does debt cause financial development?)
    2. INST -> FSD (Does institutional quality cause financial development?)
    3. FSD -> EXTD (Does financial development cause debt accumulation?)
    """
    print("--------------------------------------------------")
    print(" Running Toda-Yamamoto Granger Causality Tests")
    print("--------------------------------------------------")
    
    results = []
    
    # 1. Debt -> FSD
    res1 = run_toda_yamamoto_test(df, cause=debt_var, effect=dep_var, 
                                  control_vars=[inst_var] + control_vars, p_lags=p_lags, d_max=d_max)
    results.append(res1)
    
    # 2. INST -> FSD
    res2 = run_toda_yamamoto_test(df, cause=inst_var, effect=dep_var, 
                                  control_vars=[debt_var] + control_vars, p_lags=p_lags, d_max=d_max)
    results.append(res2)
    
    # 3. FSD -> Debt (Feedback loop check)
    res3 = run_toda_yamamoto_test(df, cause=dep_var, effect=debt_var, 
                                  control_vars=[inst_var] + control_vars, p_lags=p_lags, d_max=d_max)
    results.append(res3)
    
    res_df = pd.DataFrame(results)
    
    print("Toda-Yamamoto tests completed.")
    print(res_df[['cause', 'effect', 'stat', 'p-val', 'status']])
    print("--------------------------------------------------\n")
    
    return res_df

if __name__ == '__main__':
    # Quick test with real dataset
    import os
    from src.data_loader import load_and_preprocess_data
    
    csv_path = os.path.join('data', 'nigeria_debt_data.csv')
    if os.path.exists(csv_path):
        df = load_and_preprocess_data(csv_path)
        
        # Test OLS
        ols_res = run_ols_benchmark(df, 'FSD', ['EXTDc', 'INSTc', 'EXTDc_INSTc', 'INFL', 'GDPPC', 'TOP'])
        print(ols_res.summary())
        
        # Test Toda-Yamamoto
        perform_system_causality(df, dep_var='FSD', debt_var='EXTD', inst_var='INST', control_vars=['INFL', 'GDPPC', 'TOP'])
    else:
        print("Please run fetch_real_data.py first.")
