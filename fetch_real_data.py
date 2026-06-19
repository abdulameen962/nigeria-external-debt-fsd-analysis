import os
import urllib.request
import json
import pandas as pd
import numpy as np

def fetch_wb_data(indicator, country='NGA', start_year=1996, end_year=2023):
    """
    Downloads time-series data for a specific country and indicator from the World Bank API.
    """
    url = f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}?date={start_year}:{end_year}&format=json&per_page=1000"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=20) as response:
            res_json = json.loads(response.read().decode())
            if len(res_json) > 1 and isinstance(res_json[1], list):
                records = []
                for entry in res_json[1]:
                    val = entry['value']
                    records.append({
                        'Year': int(entry['date']),
                        indicator: float(val) if val is not None else np.nan
                    })
                return pd.DataFrame(records).sort_values('Year').reset_index(drop=True)
    except Exception as e:
        print(f"Error fetching indicator '{indicator}': {e}")
    return pd.DataFrame(columns=['Year', indicator])

def main():
    print("=================================================================")
    print("       Starting World Bank Data Fetch for Nigeria (1996-2023)    ")
    print("=================================================================\n")
    
    # Define indicators to fetch
    # Note: We use robust proxies that have complete 1996-2023 data for Nigeria
    indicators = {
        'FSD': 'FD.AST.PRVT.GD.ZS',        # Domestic credit to private sector by banks (% of GDP)
        'Debt_USD': 'DT.DOD.DECT.CD',      # External debt stocks, total (DOD, current US$)
        'GDP_USD': 'NY.GDP.MKTP.CD',       # GDP (current US$)
        'INFL': 'FP.CPI.TOTL.ZG',          # Inflation, consumer prices (annual %)
        'GDPPC': 'NY.GDP.PCAP.KD',         # GDP per capita (constant 2015 USD)
        'TOP': 'TG.VAL.TOTL.GD.ZS',        # Merchandise trade (% of GDP) - robust proxy for trade openness
        'Gov_Eff': 'GOV_WGI_GE.EST',       # WGI Government Effectiveness Estimate (approx -2.5 to 2.5)
        'Reg_Qual': 'GOV_WGI_RQ.EST',      # WGI Regulatory Quality Estimate (approx -2.5 to 2.5)
        'Ctrl_Corr': 'GOV_WGI_CC.EST'      # WGI Control of Corruption Estimate (approx -2.5 to 2.5)
    }

    df_merged = pd.DataFrame({'Year': range(1996, 2024)})

    for var_name, indicator_code in indicators.items():
        print(f"-> Fetching {var_name} [{indicator_code}]...")
        df_var = fetch_wb_data(indicator_code)
        if not df_var.empty:
            df_var = df_var.rename(columns={indicator_code: var_name})
            df_merged = pd.merge(df_merged, df_var, on='Year', how='left')
        else:
            print(f"   [Error] Could not fetch data for {var_name}")

    print("\nProcessing and cleaning data...")
    
    # 1. Calculate EXTD (External Debt-to-GDP ratio)
    # Using total external debt stock in USD divided by GDP in USD is highly robust
    df_merged['EXTD'] = (df_merged['Debt_USD'] / df_merged['GDP_USD']) * 100
    df_merged = df_merged.drop(columns=['Debt_USD', 'GDP_USD'])
    print("   * Calculated External Debt-to-GDP ratio (EXTD) using total external debt and GDP in USD.")

    # 2. Linearly interpolate Worldwide Governance Indicators (WGI)
    # WGI data was biennial for 1996, 1998, 2000; linear interpolation is standard academic practice
    wgi_cols = ['Gov_Eff', 'Reg_Qual', 'Ctrl_Corr']
    missing_before = df_merged[wgi_cols].isnull().sum().sum()
    df_merged[wgi_cols] = df_merged[wgi_cols].interpolate(method='linear', limit_direction='both')
    missing_after = df_merged[wgi_cols].isnull().sum().sum()
    print(f"   * Linearly interpolated biennial WGI indicators (filled {missing_before - missing_after} missing years).")

    # 3. Check for any remaining missing values
    missing_vars = df_merged.isnull().sum()
    if missing_vars.sum() > 0:
        print("\n   [Warning] Missing values remaining:")
        print(missing_vars[missing_vars > 0])
        # Backfill/forward fill any small gaps (e.g. 2023 if WDI has reporting lag)
        df_merged = df_merged.ffill().bfill()
        print("   * Handled remaining missing values using forward/backward fill.")
    else:
        print("   * Verified dataset has zero missing values.")

    # Save to CSV
    os.makedirs('data', exist_ok=True)
    csv_path = os.path.join('data', 'nigeria_debt_data.csv')
    df_merged.to_csv(csv_path, index=False)
    
    print("\n=======================================================")
    print("   Data Fetch & Preprocessing Successfully Completed!  ")
    print("=======================================================")
    print(f"Destination: {csv_path}")
    print(f"Observations: {len(df_merged)} years (1996 - 2023)")
    print("Columns: " + ", ".join(df_merged.columns.tolist()))
    print("=======================================================\n")

if __name__ == '__main__':
    main()
