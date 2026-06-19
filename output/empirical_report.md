# CHAPTER FOUR: DATA ANALYSIS AND INTERPRETATION OF RESULTS

This report presents the empirical findings of the study investigating the relationship between External Debt, Institutional Quality, and Financial Sector Development in Nigeria (1996-2023).

## 4.1 Descriptive Statistics and Correlation Analysis

### Table 4.1: Summary Statistics
| index | mean      | std      | min       | max       |
| ----- | --------- | -------- | --------- | --------- |
| FSD   | 10.6435   | 3.3421   | 6.1508    | 19.6035   |
| EXTD  | 18.7187   | 13.7651  | 6.0148    | 49.1935   |
| INST  | -1.0876   | 0.1535   | -1.4568   | -0.9278   |
| INFL  | 13.1950   | 5.4150   | 5.3880    | 29.2683   |
| GDPPC | 2049.7857 | 413.1238 | 1390.4692 | 2585.7336 |
| TOP   | 27.5971   | 10.7430  | 8.7292    | 42.9310   |

## 4.2 Unit Root Test Results
To establish the integration order of the variables and guard against spurious regressions, the Augmented Dickey-Fuller (ADF), Phillips-Perron (PP) (if available), and Zivot-Andrews (1992) tests were conducted at levels and first differences. The Zivot-Andrews test is utilized to allow for an endogenous structural break in the series.

### Table 4.2: Stationarity Test Summary Table
| Variable | Level/Diff | Test          | Type                   | Stat    | p-val  | Stationary (5%) | Break_Year |
| -------- | ---------- | ------------- | ---------------------- | ------- | ------ | --------------- | ---------- |
| FSD      | Level      | ADF           | Constant               | -3.1070 | 0.0260 | Yes             | -          |
| FSD      | Level      | ADF           | Constant & Trend       | -3.3005 | 0.0662 | No              | -          |
| FSD      | Level      | PP            | Constant               | -1.8257 | 0.3678 | No              | -          |
| FSD      | Level      | PP            | Constant & Trend       | -1.7773 | 0.7156 | No              | -          |
| FSD      | Level      | Zivot-Andrews | Constant Break         | -5.8970 | 0.0009 | Yes             | 2006.0000  |
| FSD      | Level      | Zivot-Andrews | Constant & Trend Break | -6.4141 | 0.0010 | Yes             | 2006.0000  |
| d(FSD)   | 1st Diff   | ADF           | Constant               | -3.6396 | 0.0050 | Yes             | -          |
| d(FSD)   | 1st Diff   | PP            | Constant               | -2.7098 | 0.0724 | No              | -          |
| d(FSD)   | 1st Diff   | Zivot-Andrews | Constant Break         | -4.7950 | 0.0529 | No              | 2014.0000  |
| EXTD     | Level      | ADF           | Constant               | -2.8758 | 0.0482 | Yes             | -          |
| EXTD     | Level      | ADF           | Constant & Trend       | -1.7803 | 0.7142 | No              | -          |
| EXTD     | Level      | PP            | Constant               | -1.6101 | 0.4779 | No              | -          |
| EXTD     | Level      | PP            | Constant & Trend       | -1.8669 | 0.6717 | No              | -          |
| EXTD     | Level      | Zivot-Andrews | Constant Break         | -3.9466 | 0.3842 | No              | 2004.0000  |
| EXTD     | Level      | Zivot-Andrews | Constant & Trend Break | -3.2432 | 0.9119 | No              | 2004.0000  |
| d(EXTD)  | 1st Diff   | ADF           | Constant               | -4.3039 | 0.0004 | Yes             | -          |
| d(EXTD)  | 1st Diff   | PP            | Constant               | -4.2339 | 0.0006 | Yes             | -          |
| d(EXTD)  | 1st Diff   | Zivot-Andrews | Constant Break         | -5.6182 | 0.0027 | Yes             | 2001.0000  |
| INST     | Level      | ADF           | Constant               | -0.9957 | 0.7548 | No              | -          |
| INST     | Level      | ADF           | Constant & Trend       | -2.0995 | 0.5464 | No              | -          |
| INST     | Level      | PP            | Constant               | -1.0262 | 0.7436 | No              | -          |
| INST     | Level      | PP            | Constant & Trend       | -2.2028 | 0.4883 | No              | -          |
| INST     | Level      | Zivot-Andrews | Constant Break         | -4.1037 | 0.2901 | No              | 2004.0000  |
| INST     | Level      | Zivot-Andrews | Constant & Trend Break | -3.5058 | 0.8088 | No              | 2003.0000  |
| d(INST)  | 1st Diff   | ADF           | Constant               | -3.2816 | 0.0157 | Yes             | -          |
| d(INST)  | 1st Diff   | PP            | Constant               | -2.6653 | 0.0802 | No              | -          |
| d(INST)  | 1st Diff   | Zivot-Andrews | Constant Break         | -4.5368 | 0.1086 | No              | 2002.0000  |

### Methodological Implications:
- If variables are a mixture of I(0) and I(1), the ARDL Bounds Testing approach is valid.
- The confirmation that no variable is integrated of order two, I(2), is verified to prevent bounds invalidation.

## 4.3 Cointegration Bounds Test
The Autoregressive Distributed Lag (ARDL) bounds testing procedure was applied to examine whether a long-run equilibrium relationship exists among FSD, EXTD, INST, and the macroeconomic controls.

- **Calculated F-statistic:** 7.5640
- **Null Hypothesis (H0):** No long-run level relationship exists.

### Table 4.3: Pesaran et al. (2001) Bounds Critical Values (Case 3)
| Significance | I(0) Bound (Lower) | I(1) Bound (Upper) |
| ------------ | ------------------ | ------------------ |
| 10%          | 2.0305             | 3.1363             |
| 5%           | 2.3282             | 3.4999             |
| 1%           | 2.9569             | 4.2520             |

### Cointegration Decision:
Since the calculated F-statistic exceeds the upper critical bound at the 5% significance level, we reject the null hypothesis of no cointegration. This confirms a stable, long-run equilibrium relationship exists among the variables.

## 4.4 Long-Run Regression Results
The long-run coefficients derived from the ARDL specification are reported below.

### Table 4.4: ARDL Long-Run Coefficients
                               Cointegrating Vector                               
==================================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
----------------------------------------------------------------------------------
const            -31.4648      6.302     -4.993      0.000     -45.721     -17.209
FSD.L1             1.0000          0        nan        nan       1.000       1.000
EXTDc.L1           0.2258      0.117      1.936      0.053      -0.038       0.490
INSTc.L1         -34.5033      8.321     -4.146      0.000     -53.328     -15.679
EXTDc_INSTc.L1     1.5653      0.574      2.729      0.006       0.268       2.863
INFL.L1            0.2083      0.177      1.176      0.240      -0.192       0.609
GDPPC.L1           0.0082      0.002      3.904      0.000       0.003       0.013
TOP.L1             0.1737      0.082      2.107      0.035      -0.013       0.360
==================================================================================

## 4.5 Short-Run Dynamics and Error Correction Model (ECM)
The short-run coefficients representing immediate impacts, along with the Error Correction Term (ECT), which measures the speed of adjustment back to long-run equilibrium, are estimated.

### Table 4.5: ARDL Short-Run ECM Results
| index            | Coefficient | Std Error | t-Statistic | p-Value |
| ---------------- | ----------- | --------- | ----------- | ------- |
| const            | 29.5182     | 5.7823    | 5.1049      | 0.0006  |
| FSD.L1           | -0.9381     | 0.1492    | -6.2871     | 0.0001  |
| EXTDc.L1         | -0.2119     | 0.1137    | -1.8636     | 0.0953  |
| INSTc.L1         | 32.3688     | 8.0039    | 4.0441      | 0.0029  |
| EXTDc_INSTc.L1   | -1.4685     | 0.5626    | -2.6100     | 0.0283  |
| INFL.L1          | -0.1954     | 0.1623    | -1.2038     | 0.2594  |
| GDPPC.L1         | -0.0077     | 0.0018    | -4.2508     | 0.0021  |
| TOP.L1           | -0.1630     | 0.0768    | -2.1229     | 0.0627  |
| D.EXTDc.L0       | -0.0649     | 0.1100    | -0.5904     | 0.5694  |
| D.INSTc.L0       | 24.0806     | 5.8398    | 4.1235      | 0.0026  |
| D.EXTDc_INSTc.L0 | -0.2935     | 0.4416    | -0.6645     | 0.5230  |
| D.INFL.L0        | 0.1876      | 0.0749    | 2.5034      | 0.0337  |
| D.INFL.L1        | 0.2148      | 0.0914    | 2.3507      | 0.0433  |
| D.GDPPC.L0       | 0.0122      | 0.0059    | 2.0672      | 0.0687  |
| D.GDPPC.L1       | 0.0161      | 0.0068    | 2.3547      | 0.0430  |
| D.TOP.L0         | -0.0082     | 0.0578    | -0.1419     | 0.8903  |
| D.TOP.L1         | 0.0592      | 0.0597    | 0.9920      | 0.3471  |

### Speed of Adjustment Interpretation:
- **ECT Coefficient (φ):** -0.9381 (p-value = 0.0001)
- **Interpretation:** The Error Correction Term is negative and statistically significant. This indicates that approximately 93.81% of any short-run deviation from the equilibrium is corrected within one year, demonstrating a robust speed of adjustment.

## 4.6 OLS Benchmark Model Results
For comparative and robustness purposes, a standard OLS model was estimated using Newey-West HAC standard errors. This model includes the direct variables and the interaction term.

### Table 4.6: OLS Benchmark Regression Summary
| index       | Coefficient | HAC Std Error | t-Statistic | p-Value |
| ----------- | ----------- | ------------- | ----------- | ------- |
| const       | 5.6672      | 3.1050        | 1.8252      | 0.0680  |
| EXTDc       | -0.1537     | 0.0766        | -2.0072     | 0.0447  |
| INSTc       | 13.7028     | 5.0011        | 2.7399      | 0.0061  |
| EXTDc_INSTc | -1.0372     | 0.3586        | -2.8927     | 0.0038  |
| INFL        | 0.0698      | 0.0809        | 0.8622      | 0.3886  |
| GDPPC       | 0.0002      | 0.0018        | 0.0915      | 0.9271  |
| TOP         | 0.0719      | 0.0460        | 1.5629      | 0.1181  |

## 4.7 Post-Estimation Residual Diagnostics
To confirm that the estimated model is econometrically sound, several residual diagnostics were conducted. These include testing for normality, serial correlation, heteroskedasticity, and model misspecification.

### Table 4.7: Diagnostic Test Results Summary
| Test Name                               | Null Hypothesis (H0)                                   | Statistic | p-value | Status                |
| --------------------------------------- | ------------------------------------------------------ | --------- | ------- | --------------------- |
| Jarque-Bera (Normality)                 | Residuals are normally distributed                     | 4.7867    | 0.0913  | Passed (No violation) |
| Breusch-Godfrey LM (Serial Corr, lag 1) | No serial correlation in residuals                     | 5.8466    | 0.0156  | Failed (Violation)    |
| Breusch-Godfrey LM (Serial Corr, lag 2) | No serial correlation in residuals                     | 5.9017    | 0.0523  | Passed (No violation) |
| Breusch-Pagan-Godfrey (Hetero)          | Residuals are homoskedastic (constant variance)        | 25.0977   | 0.0681  | Passed (No violation) |
| ARCH LM (Conditional Hetero)            | No ARCH effects (volatility clustering)                | 12.4221   | 0.0004  | Failed (Violation)    |
| Ramsey RESET (Specification)            | Model is correctly specified (no omitted nonlinearity) | 0.4406    | 0.6604  | Passed (No violation) |

## 4.8 Toda-Yamamoto Granger Causality Results
To determine the directional flow of relationships in the system, Toda-Yamamoto modified Granger causality tests were performed.

### Table 4.8: Causality Test Results
| cause | effect | stat   | p-val  | status                   | description                                              |
| ----- | ------ | ------ | ------ | ------------------------ | -------------------------------------------------------- |
| EXTD  | FSD    | 1.2477 | 0.5359 | Accept H0 (No Causality) | Toda-Yamamoto Causality: EXTD -> FSD (VAR order = 2 + 1) |
| INST  | FSD    | 0.8924 | 0.6400 | Accept H0 (No Causality) | Toda-Yamamoto Causality: INST -> FSD (VAR order = 2 + 1) |
| FSD   | EXTD   | 0.2872 | 0.8662 | Accept H0 (No Causality) | Toda-Yamamoto Causality: FSD -> EXTD (VAR order = 2 + 1) |

## 4.9 Summary of Graphical Outputs (Saved in `output/` directory)
1. `variable_trends.png`: Chronological overlay of Debt, Credit, and Institutions.
2. `correlation_matrix.png`: Heatmap showing correlation coefficients.
3. `cusum_stability.png` & `cusum_squares_stability.png`: CUSUM plots indicating parameter stability over the study period.
4. `interaction_marginal_effect.png`: Shaded marginal effects plot showing how the effect of External Debt on FSD is conditioned by Institutional Quality.
