# Methodology

## Reference data
UCI Adult training file, rows with no missing field (30,162 of 32,561). Analysis variables: age, education years, hours per week (masked), and sex, married, private sector, log(1 + capital gain), log(1 + capital loss) (always observed). Outcome: income above 50K. Features are standardized with the mean and standard deviation of the training sample of each replication.

## Replication
1. Draw 3000 training rows and 5000 test rows without replacement (seed controls the draw).
2. Fit the complete-data logistic model on the training rows. This is the hidden truth.
3. Mask age, education years and hours per week with the chosen mechanism and rate.
4. Impute with each method. The outcome is included in the imputation model.
5. Refit the logistic model on each completed data set, pool with Rubin's rules for multiple imputation, and evaluate.

## Missingness mechanisms
For masked variable j and row i:

- MCAR: P(missing) = r.
- MAR: P(missing) = sigmoid(a + s * z_i), where z_i is the standardized, equally weighted sum of the always-observed variables.
- MNAR: P(missing) = sigmoid(a + s * x_ij), with x_ij the standardized hidden value.

The intercept a is found by bisection so the mean probability equals r. The strength s defaults to 1.0. At larger strength under MAR, the missingness driver nearly determines which rows survive deletion, and complete-case analysis can lose variation in some predictors entirely.

## Imputation
Mean and median (scikit-learn SimpleImputer), KNN (k = 5 on standardized columns), iterative imputation (BayesianRidge, 10 iterations), multiple imputation (BayesianRidge with posterior sampling, m = 5, different seeds). Complete-case analysis keeps only rows without a missing value.

## Metrics
- Reconstruction NRMSE: RMSE on the hidden cells divided by the standard deviation of their true values, averaged over the three variables. For multiple imputation the mean of the m imputations is used.
- AUC (rank formula) and Brier score on the held-out rows.
- Coefficient error: mean over the eight slopes of |estimate - truth| / standard error of the truth.
- Coverage: whether the Wald 95 percent interval of the estimate contains the complete-data estimate. Single imputation uses the naive standard error that treats imputed values as observed. Multiple imputation uses Rubin's total variance, with a normal reference distribution.
- Same significance: |coefficient / standard error| > 1.96 agrees between the method and the complete-data fit.

The complete-data estimate is used as the reference rather than a population value, so the metrics measure damage caused by missingness and its repair on the same sample.

## Known limitations
- Coverage is measured against the sample estimate, not a population parameter, and uses 30 replications per cell. Differences of a few percentage points are within noise (standard errors are stored in metrics.csv).
- Multiple imputation with a normal reference distribution is approximate at 3000 rows with strong missingness.
- Only continuous-like variables are masked. Categorical missingness is not covered.
