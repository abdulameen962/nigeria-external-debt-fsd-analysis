import pandas as pd
import numpy as np

def load_and_preprocess_data(csv_path):
    """
    Loads economic time-series data, constructs composite indexes, 
    performs mean-centering, and creates the interaction term.
    
    Parameters:
    -----------
    csv_path : str
        Path to the CSV dataset.
        
    Returns:
    --------
    pd.DataFrame
        Preprocessed DataFrame ready for time-series analysis.
    """
    # Load dataset
    df = pd.read_csv(csv_path)
    
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    
    # Set Year as index and verify it's sorted
    df['Year'] = df['Year'].astype(int)
    df = df.sort_values('Year').set_index('Year')
    
    # 1. Construct composite Institutional Quality (INST)
    # Average of Government Effectiveness, Regulatory Quality, and Control of Corruption
    required_inst = ['Gov_Eff', 'Reg_Qual', 'Ctrl_Corr']
    for col in required_inst:
        if col not in df.columns:
            raise KeyError(f"Missing required WGI column: '{col}' for institutional index construction.")
            
    df['INST'] = df[required_inst].mean(axis=1)
    
    # 2. Verify all other required econometric variables are present
    required_vars = ['FSD', 'EXTD', 'INFL', 'GDPPC', 'TOP']
    for var in required_vars:
        if var not in df.columns:
            raise KeyError(f"Missing required variable: '{var}' in dataset.")
            
    # 3. Perform Mean-Centering to reduce multicollinearity (Aiken and West, 1991)
    # We center EXTD and INST as specified in Chapter 3
    df['EXTD_mean'] = df['EXTD'].mean()
    df['INST_mean'] = df['INST'].mean()
    
    df['EXTDc'] = df['EXTD'] - df['EXTD_mean']
    df['INSTc'] = df['INST'] - df['INST_mean']
    
    # 4. Construct Interaction Term
    df['EXTDc_INSTc'] = df['EXTDc'] * df['INSTc']
    
    print("Data loading and preprocessing completed successfully.")
    print(f"Sample Period: {df.index.min()} to {df.index.max()} ({len(df)} annual observations)")
    print(f"Mean of EXTD (for centering): {df['EXTD_mean'].iloc[0]:.4f}")
    print(f"Mean of INST (for centering): {df['INST_mean'].iloc[0]:.4f}\n")
    
    return df

if __name__ == '__main__':
    # Test data loader if dataset exists
    import os
    test_path = os.path.join('data', 'nigeria_debt_data.csv')
    if os.path.exists(test_path):
        data = load_and_preprocess_data(test_path)
        print(data[['FSD', 'EXTD', 'EXTDc', 'INST', 'INSTc', 'EXTDc_INSTc']].head())
    else:
        print("Test file 'data/nigeria_debt_data.csv' not found. Please run fetch_real_data.py first.")
