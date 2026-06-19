# Methodological Justification for Additional Econometric Tests

To ensure the empirical findings in Chapter 4 meet the highest standards of academic rigor (aiming for a 90A+ grade), several econometric tests not originally detailed in the initial Chapter 3 proposal have been introduced. This document provides the academic and methodological justification for each addition. These justifications can be directly integrated into **Chapter 3 (Methodology)** or **Chapter 4 (Empirical Analysis)** of the thesis.

---

## 1. Zivot-Andrews Unit Root Test (with Endogenous Structural Break)
### Academic Justification:
Traditional unit root tests, such as the Augmented Dickey-Fuller (ADF) and Phillips-Perron (PP) tests, are notorious for their low statistical power in the presence of structural breaks. As demonstrated by Perron (1989), if a time-series variable has a structural break (a shift in its level or trend), standard tests are biased toward accepting the null hypothesis of a unit root (non-stationarity) when the series is actually stationary around the break.

In the context of the Nigerian economy (1996–2023), several massive structural breaks occurred, most notably:
1. **The Paris Club Debt Relief (2005–2006)**: This led to a sudden, massive reduction in Nigeria's external debt stock from over $30 billion to less than $5 billion.
2. **The 2008–2009 Global Financial Crisis**: A major shock to the domestic financial system.
3. **The 2014–2016 Oil Price Collapse**: Triggered a deep recession and a subsequent sharp rise in borrowing.

The **Zivot-Andrews (1992)** test is employed because it endogenously determines the exact date of the most significant structural break in the intercept, the trend, or both, while testing for stationarity. This guarantees that the unit root results are not distorted by the structural shifts in Nigeria’s macroeconomic landscape.

---

## 2. Phillips-Perron (PP) Unit Root Test
### Academic Justification:
While the ADF test controls for serial correlation by adding lagged differences of the dependent variable to the regression, the Phillips-Perron (1988) test uses a non-parametric correction to control for serial correlation and heteroskedasticity in the error term. 

Using both ADF and PP tests serves as a crucial **robustness check**. If both tests yield consistent results regarding the integration order of the variables (e.g., confirming that all variables are either $I(0)$ or $I(1)$), it significantly increases the reliability of the ARDL bounds test. This satisfies the strict requirement of the ARDL model that no variable should be integrated of order two, $I(2)$.

---

## 3. Toda-Yamamoto Granger Causality Test
### Academic Justification:
A common critique of regression models (including ARDL) is that correlation does not imply causality. While the ARDL model establishes the existence of a long-run relationship, it does not confirm the direction of causality. For instance, rising external debt could cause financial sector development (e.g., by creating liquidity or financing structural projects), or financial sector underdevelopment could force the government to borrow externally.

To determine the directional flow of these relationships, we employ the **Toda-Yamamoto (1995)** approach to Granger causality. 
* **The Methodological Advantage:** Standard Granger causality testing requires the variables to be stationary ($I(0)$) or cointegrated. If they are not, the test statistic has a non-standard distribution, leading to spurious causal inferences. 
* **The Solution:** The Toda-Yamamoto method overcomes this by setting up a Vector Autoregressive (VAR) model in *levels* and adding extra lags ($d_{max}$) equal to the maximum order of integration of the variables. A Wald test is then applied to the first $p$ lags. This guarantees that the asymptotic chi-square distribution of the test statistic is valid, regardless of whether the series are $I(0)$, $I(1)$, or cointegrated.

---

## 4. Jarque-Bera (JB) Residual Normality Test
### Academic Justification:
The validity of hypothesis testing (t-statistics, F-statistics, and the bounds test) in small samples (such as $N = 28$ observations) relies heavily on the assumption that the error terms ($\varepsilon_t$) are normally distributed. If the residuals deviate significantly from normality, the standard errors may be biased, leading to incorrect inferences (spurious significance). The **Jarque-Bera (1987)** test evaluates the skewness and kurtosis of the residuals to confirm that they conform to a normal distribution, thereby justifying the validity of the regression's statistical inference.

---

## 5. ARCH LM (Autoregressive Conditional Heteroskedasticity) Test
### Academic Justification:
Time-series data, particularly financial and macroeconomic variables, often exhibit periods of high volatility followed by periods of low volatility (volatility clustering). This leads to Autoregressive Conditional Heteroskedasticity (ARCH) in the residuals. If ARCH effects are present, the OLS/ARDL standard errors will be inefficient, and the standard hypothesis tests will be invalid. Applying the **ARCH LM** test confirms the absence of volatility clustering in the residuals, ensuring the reliability of the model's standard errors.

---

## 6. Interaction Marginal Effects Analysis
### Academic Justification:
The econometric model contains an interaction term ($EXTD \times INST$). In moderated regression models, the coefficient of the main term ($\beta_1$ for $EXTD$) only measures the effect of external debt when institutional quality ($INST$) is exactly equal to zero (or the sample mean, when mean-centered). 

To understand the actual economic impact of external debt across different institutional regimes, we must evaluate the **marginal effect**:
$$\frac{\partial FSD}{\partial EXTD} = \beta_1 + \beta_3 INST_c$$

Reporting only the regression table is insufficient. Visualizing the marginal effect over the range of institutional quality values shows exactly at what level of governance external debt shifts from having a negative (crowding out/debt overhang) effect to a positive (growth-enhancing) effect on the financial sector. This graphical representation elevates the empirical analysis to the standards expected in professional journal publications.
