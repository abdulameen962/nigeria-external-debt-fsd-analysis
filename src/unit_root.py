import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, zivot_andrews

# Try importing arch for Phillips-Perron, fall back gracefully if not present
try:
    from arch.unitroot import PhillipsPerron
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False

def run_adf_test(series, name, regression='c'):
    """
    Runs the Augmented Dickey-Fuller (ADF) test.
    """
    res = adfuller(series, regression=regression, autolag='AIC')
    return {
        'Variable': name,
        'Test': 'ADF',
        'Type': 'Constant' if regression == 'c' else 'Constant & Trend',
        'Stat': res[0],
        'p-val': res[1],
        'Lags': res[2],
        '1%': res[4]['1%'],
        '5%': res[4]['5%'],
        '10%': res[4]['10%'],
        'Stationary (5%)': 'Yes' if res[1] < 0.05 else 'No'
    }

def run_pp_test(series, name, trend='c'):
    """
    Runs the Phillips-Perron (PP) test using the arch package.
    """
    if not HAS_ARCH:
        return None
    # arch library expects trend as 'c' (constant) or 'ct' (constant and trend)
    pp = PhillipsPerron(series, trend=trend)
    return {
        'Variable': name,
        'Test': 'PP',
        'Type': 'Constant' if trend == 'c' else 'Constant & Trend',
        'Stat': pp.stat,
        'p-val': pp.pvalue,
        'Lags': pp.lags,
        '1%': pp.critical_values['1%'],
        '5%': pp.critical_values['5%'],
        '10%': pp.critical_values['10%'],
        'Stationary (5%)': 'Yes' if pp.pvalue < 0.05 else 'No'
    }

def run_za_test(series, name, regression='c'):
    """
    Runs the Zivot-Andrews unit root test with endogenous structural break.
    """
    res = None
    for ml in [None, 2, 1, 0]:
        try:
            if ml is None:
                res = zivot_andrews(series, regression=regression, autolag='AIC')
            else:
                res = zivot_andrews(series, regression=regression, maxlag=ml, autolag='AIC')
            break
        except (np.linalg.LinAlgError, ValueError) as e:
            if ml == 0:
                raise e
            continue
            
    break_year = series.index[res[4]]
    
    return {
        'Variable': name,
        'Test': 'Zivot-Andrews',
        'Type': 'Constant Break' if regression == 'c' else 'Trend Break' if regression == 't' else 'Constant & Trend Break',
        'Stat': res[0],
        'p-val': res[1],
        'Break_Index': res[4],
        'Break_Year': break_year,
        '1%': res[2]['1%'],
        '5%': res[2]['5%'],
        '10%': res[2]['10%'],
        'Stationary (5%)': 'Yes' if res[1] < 0.05 else 'No'
    }

def perform_all_unit_root_tests(df, columns):
    """
    Performs ADF, PP (if available), and Zivot-Andrews tests 
    at both Levels and First Differences.
    """
    results = []
    
    print("--------------------------------------------------")
    print(" Running Unit Root Tests (Levels & First Differences)")
    print("--------------------------------------------------")
    if not HAS_ARCH:
        print("[NOTE] 'arch' library not found. Phillips-Perron (PP) test will be skipped.")
        print("To enable PP, install it via: pip install arch\n")

    for col in columns:
        series_level = df[col].dropna()
        series_diff = df[col].diff().dropna()
        
        # --- LEVELS ---
        # ADF level
        results.append({**run_adf_test(series_level, col, 'c'), 'Level/Diff': 'Level'})
        results.append({**run_adf_test(series_level, col, 'ct'), 'Level/Diff': 'Level'})
        
        # PP level
        if HAS_ARCH:
            results.append({**run_pp_test(series_level, col, 'c'), 'Level/Diff': 'Level'})
            results.append({**run_pp_test(series_level, col, 'ct'), 'Level/Diff': 'Level'})
            
        # ZA level
        results.append({**run_za_test(series_level, col, 'c'), 'Level/Diff': 'Level'})
        results.append({**run_za_test(series_level, col, 'ct'), 'Level/Diff': 'Level'})
        
        # --- FIRST DIFFERENCES ---
        # ADF diff
        results.append({**run_adf_test(series_diff, f"d({col})", 'c'), 'Level/Diff': '1st Diff'})
        
        # PP diff
        if HAS_ARCH:
            results.append({**run_pp_test(series_diff, f"d({col})", 'c'), 'Level/Diff': '1st Diff'})
            
        # ZA diff
        results.append({**run_za_test(series_diff, f"d({col})", 'c'), 'Level/Diff': '1st Diff'})

    # Compile results to DataFrame
    res_df = pd.DataFrame(results)
    
    # Formatter for console output
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    
    return res_df

if __name__ == '__main__':
    # Quick test with real dataset
    import os
    from src.data_loader import load_and_preprocess_data
    
    csv_path = os.path.join('data', 'nigeria_debt_data.csv')
    if os.path.exists(csv_path):
        df = load_and_preprocess_data(csv_path)
        # Run tests on a couple of variables
        test_results = perform_all_unit_root_tests(df, ['FSD', 'EXTD'])
        print(test_results[['Variable', 'Level/Diff', 'Test', 'Type', 'Stat', 'p-val', 'Stationary (5%)', 'Break_Year']])
    else:
        print("Please run fetch_real_data.py first.")
