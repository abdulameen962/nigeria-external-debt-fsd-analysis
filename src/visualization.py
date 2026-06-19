import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from statsmodels.regression.recursive_ls import RecursiveLS

# Set publication style for matplotlib
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

def plot_variable_trends(df, output_dir='output'):
    """
    Plots the historical trends of key variables FSD, EXTD, and INST.
    Uses dual y-axes for debt and credit to allow clean visual overlay.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plot FSD and EXTD on primary y-axis
    color1 = '#1f77b4'  # Professional blue
    color2 = '#d62728'  # Professional red
    
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Percentage (%)', color='black')
    
    line1 = ax1.plot(df.index, df['FSD'], color=color1, marker='o', linewidth=2, label='FSD: Private Credit (% of GDP)')
    line2 = ax1.plot(df.index, df['EXTD'], color=color2, marker='s', linestyle='--', linewidth=2, label='EXTD: External Debt (% of GNI)')
    ax1.tick_params(axis='y', labelcolor='black')
    
    # Create secondary y-axis for Institutional Quality (index -2.5 to 2.5)
    ax2 = ax1.twinx()
    color3 = '#2ca02c'  # Professional green
    ax2.set_ylabel('Institutional Index (INST)', color=color3)
    line3 = ax2.plot(df.index, df['INST'], color=color3, marker='^', linestyle=':', linewidth=2, label='INST: Institutional Quality')
    ax2.tick_params(axis='y', labelcolor=color3)
    
    # Add vertical line for 2006 (Paris Club Debt Relief structural break)
    ax1.axvline(x=2006, color='gray', linestyle='-.', alpha=0.7, label='2006 Paris Club Debt Relief')
    
    # Combine legends
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    # Add the vertical line label
    lines.append(plt.Line2D([0], [0], color='gray', linestyle='-.'))
    labels.append('2006 Paris Club Relief')
    
    ax1.legend(lines, labels, loc='upper left', frameon=True)
    plt.title('Nigeria: Historical Trends of Debt, Institutions, & Financial Development (1996-2023)')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'variable_trends.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Historical trends plot saved to: {plot_path}")

def plot_correlation_heatmap(df, variables, output_dir='output'):
    """
    Plots correlation matrix heatmap.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(8, 6))
    corr = df[variables].corr()
    
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", vmin=-1, vmax=1, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .8})
    
    plt.title('Correlation Matrix of Econometric Variables')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'correlation_matrix.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Correlation heatmap saved to: {plot_path}")

def plot_cusum_stability(results_dict, output_dir='output'):
    """
    Plots CUSUM and CUSUMSQ plots using RecursiveLS for parameter stability.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    res = results_dict['ardl_results']
    uecm_res = results_dict['uecm_results']
    
    # Extract endog and exog from the fitted UECM model (which is an OLS representation)
    endog = uecm_res.model.endog
    exog = uecm_res.model.exog
    
    # Fit Recursive Least Squares
    rls_model = RecursiveLS(endog, exog)
    rls_res = rls_model.fit()
    
    # 1. CUSUM Plot
    fig = rls_res.plot_cusum(alpha=0.05)
    plt.title('Cumulative Sum (CUSUM) Plot for Model Stability')
    plt.tight_layout()
    cusum_path = os.path.join(output_dir, 'cusum_stability.png')
    fig.savefig(cusum_path)
    plt.close(fig)
    
    # 2. CUSUM of Squares Plot
    fig2 = rls_res.plot_cusum_squares(alpha=0.05)
    plt.title('Cumulative Sum of Squares (CUSUMSQ) Plot')
    plt.tight_layout()
    cusumsq_path = os.path.join(output_dir, 'cusum_squares_stability.png')
    fig2.savefig(cusumsq_path)
    plt.close(fig2)
    
    print(f"CUSUM plot saved to: {cusum_path}")
    print(f"CUSUMSQ plot saved to: {cusumsq_path}")

def plot_interaction_marginal_effect(ols_results, debt_var, inst_var, interaction_var, output_dir='output'):
    """
    Generates a publication-grade marginal effects plot with 95% confidence intervals.
    Shows the marginal effect of External Debt (EXTD) on Financial Sector Development (FSD)
    as a function of Institutional Quality (INST).
    
    Formula: Marginal Effect = beta_1 + beta_3 * INSTc
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract coefficients
    # ols_results.params contains the estimated coefficients
    beta_1 = ols_results.params[debt_var]        # Direct coefficient of EXTDc
    beta_3 = ols_results.params[interaction_var] # Coefficient of interaction EXTDc * INSTc
    
    # Extract variances and covariance
    cov_matrix = ols_results.cov_params()
    var_beta_1 = cov_matrix.loc[debt_var, debt_var]
    var_beta_3 = cov_matrix.loc[interaction_var, interaction_var]
    cov_beta_1_beta_3 = cov_matrix.loc[debt_var, interaction_var]
    
    # Define a range for the institutional quality index (mean-centered)
    # We span from minimum centered value to maximum centered value
    # Let's get the range from the original OLS data
    inst_data = ols_results.model.exog[:, list(ols_results.model.exog_names).index(inst_var)]
    inst_range = np.linspace(inst_data.min(), inst_data.max(), 100)
    
    # Calculate marginal effects and standard errors
    marginal_effects = beta_1 + beta_3 * inst_range
    
    # SE = sqrt(Var(beta1) + INSTc^2 * Var(beta3) + 2 * INSTc * Cov(beta1, beta3))
    se_marginal_effects = np.sqrt(
        var_beta_1 + 
        (inst_range ** 2) * var_beta_3 + 
        2 * inst_range * cov_beta_1_beta_3
    )
    
    # Compute 95% confidence intervals
    ci_lower = marginal_effects - 1.96 * se_marginal_effects
    ci_upper = marginal_effects + 1.96 * se_marginal_effects
    
    # Generate the plot
    plt.figure(figsize=(10, 6))
    
    # Plot marginal effect line
    plt.plot(inst_range, marginal_effects, color='#1f77b4', linewidth=2.5, label='Marginal Effect of Debt')
    
    # Plot 95% CI shaded region
    plt.fill_between(inst_range, ci_lower, ci_upper, color='#1f77b4', alpha=0.15, label='95% Confidence Interval')
    
    # Plot horizontal line at zero (to identify statistical significance threshold)
    plt.axhline(y=0, color='red', linestyle='--', linewidth=1.2, alpha=0.8)
    
    # Formatting
    plt.xlabel('Institutional Quality (INSTc - Mean Centered)')
    plt.ylabel('Marginal Effect of External Debt on FSD')
    plt.title('Marginal Effect of External Debt on Financial Sector Development\nAcross Different Levels of Institutional Quality')
    plt.legend(loc='lower right')
    
    # Add textual interpretation on the plot
    # Find the threshold value of INSTc where the marginal effect crosses zero
    # beta_1 + beta_3 * INSTc = 0 => INSTc = -beta_1 / beta_3
    threshold = -beta_1 / beta_3
    # Check if threshold falls within range
    if inst_range.min() <= threshold <= inst_range.max():
        plt.axvline(x=threshold, color='purple', linestyle=':', linewidth=1.2)
        plt.text(threshold + 0.05, (marginal_effects.max() + marginal_effects.min()) / 2,
                 f'Threshold: INSTc = {threshold:.3f}\n(Debt becomes positive)',
                 color='purple', fontsize=10, bbox=dict(facecolor='white', alpha=0.8, edgecolor='purple'))
        
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'interaction_marginal_effect.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Interaction marginal effect plot saved to: {plot_path}")

def generate_all_plots(df, ardl_results_dict, ols_results, output_dir='output'):
    """
    Orchestrates generation of all four thesis plots.
    """
    plot_variable_trends(df, output_dir)
    plot_correlation_heatmap(df, ['FSD', 'EXTD', 'INST', 'INFL', 'GDPPC', 'TOP'], output_dir)
    plot_cusum_stability(ardl_results_dict, output_dir)
    
    # Generate marginal effects plot from OLS results
    # In our OLS model, the variable names are: EXTDc, INSTc, EXTDc_INSTc
    plot_interaction_marginal_effect(
        ols_results=ols_results,
        debt_var='EXTDc',
        inst_var='INSTc',
        interaction_var='EXTDc_INSTc',
        output_dir=output_dir
    )

if __name__ == '__main__':
    # Quick test with real dataset
    import os
    from src.data_loader import load_and_preprocess_data
    from src.ardl_model import estimate_ardl_model
    from src.robustness import run_ols_benchmark
    
    csv_path = os.path.join('data', 'nigeria_debt_data.csv')
    if os.path.exists(csv_path):
        df = load_and_preprocess_data(csv_path)
        dep_var = 'FSD'
        indep_vars = ['EXTDc', 'INSTc', 'EXTDc_INSTc', 'INFL', 'GDPPC', 'TOP']
        
        # Fit models
        ardl_res = estimate_ardl_model(df, dep_var, indep_vars)
        ols_res = run_ols_benchmark(df, dep_var, indep_vars)
        
        # Generate plots
        generate_all_plots(df, ardl_res, ols_res)
    else:
        print("Please run fetch_real_data.py first.")
