# MASKLAB

A laboratory for measuring how missing data and imputation change statistical conclusions.

Most imputation comparisons stop at reconstruction error. MASKLAB asks a different question: after the missing values are filled in, do we still reach the same conclusions as with the complete data? Values are hidden from a real dataset under an explicitly stated mechanism (MCAR, MAR or MNAR), so the true value behind every hidden cell is known. Each method is then judged on reconstruction, prediction and inference.

## What is measured
For each replication, a logistic regression for income above 50K is fitted on the complete training data. It is the hidden truth. Missing values are then introduced and repaired, and the same model is refitted. Metrics:

- reconstruction NRMSE on the hidden cells (RMSE divided by the standard deviation of the true values)
- AUC and Brier score on 5000 fully observed held-out rows
- coefficient error: mean absolute difference from the complete-data coefficients, in complete-data standard errors
- coverage: share of coefficients whose 95 percent interval contains the complete-data coefficient
- same significance: share of coefficients for which "significant at 5 percent" agrees with the complete-data fit

## Methods
Complete-case deletion, mean, median, KNN (k = 5), iterative imputation (Bayesian ridge), and multiple imputation (m = 5, posterior sampling, Rubin's rules for coefficients and standard errors). Logistic regression with Wald standard errors and Rubin pooling are implemented in `src/masklab/logistic.py`.

## Mechanisms
Three variables (age, education years, hours per week) are masked. The probability that an entry is missing is constant under MCAR, a logistic function of always-observed variables under MAR, and a logistic function of the hidden value itself under MNAR. The intercept is calibrated by bisection so the expected missing rate equals the requested rate exactly. See `docs/methodology.md`.

## Installation
```
pip install -e ".[app,dev]"
python scripts/download_data.py
pytest
python scripts/run_experiments.py --mechanism MAR --rate 0.3   # one cell, 30 replications
python scripts/run_experiments.py --aggregate                  # rebuild metrics.csv
streamlit run app/streamlit_app.py
```
The experiment grid is 3 mechanisms x 3 rates x 6 methods x 30 replications. Each cell takes about 25 seconds on two CPU cores.

## Results
Missing rate 30 percent per masked variable, mean over 30 replications of 3000 training rows (seeds 0 to 29). All rates and standard errors are in `experiments/results/metrics.csv`.

| mechanism | method | reconstruction NRMSE | test AUC | coefficient error | 95% interval coverage | same significance as truth |
|---|---|---|---|---|---|---|
| MAR | complete_case | n/a | 0.869 | 3.39 | 0.963 | 0.842 |
| MAR | iterative | 0.921 | 0.882 | 2.44 | 0.642 | 0.850 |
| MAR | knn | 1.033 | 0.884 | 1.97 | 0.704 | 0.896 |
| MAR | mean | 0.998 | 0.885 | 0.83 | 0.988 | 0.967 |
| MAR | median | 1.008 | 0.885 | 0.89 | 0.975 | 0.963 |
| MAR | multiple_imputation | 1.010 | 0.885 | 0.64 | 0.983 | 0.975 |
| MCAR | complete_case | n/a | 0.885 | 1.14 | 0.983 | 0.958 |
| MCAR | iterative | 0.934 | 0.884 | 1.71 | 0.775 | 0.917 |
| MCAR | knn | 1.048 | 0.885 | 1.40 | 0.754 | 0.950 |
| MCAR | mean | 0.997 | 0.886 | 0.58 | 1.000 | 0.971 |
| MCAR | median | 1.000 | 0.886 | 0.60 | 1.000 | 0.971 |
| MCAR | multiple_imputation | 1.020 | 0.886 | 0.48 | 0.988 | 0.975 |
| MNAR | complete_case | n/a | 0.883 | 2.33 | 0.883 | 0.908 |
| MNAR | iterative | 1.208 | 0.882 | 2.33 | 0.704 | 0.954 |
| MNAR | knn | 1.275 | 0.882 | 2.71 | 0.637 | 0.963 |
| MNAR | mean | 1.288 | 0.884 | 1.32 | 0.742 | 0.925 |
| MNAR | median | 1.331 | 0.883 | 1.58 | 0.683 | 0.917 |
| MNAR | multiple_imputation | 1.261 | 0.885 | 0.90 | 0.950 | 0.983 |

Observations from these runs:

- No method reconstructs the hidden values well. The masked variables are weakly predictable from the others, so reconstruction NRMSE stays near 1 for every method, and it is no guide to inferential quality.
- Single imputation with KNN or iterative imputation gives the least reliable inference here. Intervals cover the truth in only about 64 to 70 percent of cases under MAR at 30 percent missing, against a 95 percent target.
- Multiple imputation has the lowest coefficient error and coverage close to 95 percent under MCAR, MAR and MNAR at 30 percent. Under MNAR at 50 percent its coverage falls to about 84 percent.
- Complete-case deletion is at its worst under MAR (coefficient error 3.4 at 30 percent and 12.6 at 50 percent), because the surviving rows are no longer representative.
- Prediction quality (AUC) is nearly unaffected for the other methods up to 30 percent missing, while coefficient estimates and intervals already degrade. Conclusions degrade before predictions do.

These findings hold for this dataset, these masked variables and these settings. They are not general rankings of the methods.

## THE STUDIO
`app/streamlit_app.py` runs one replication interactively and shows the reconstruction, the coefficient intervals against the complete-data truth, and the stored benchmark.

![Overview](docs/images/01_overview.svg)
![Reconstruction](docs/images/02_reconstruction.svg)
![Conclusions](docs/images/03_conclusions.svg)
![Benchmark](docs/images/04_benchmark.svg)

## Limitations
MASKLAB never claims to detect the real missingness mechanism of a dataset. MNAR is not identifiable from observed data, so the lab studies the consequences of a mechanism that is stated. One dataset and three masked variables are used. The outcome is part of the imputation model. Multiple imputation uses scikit-learn's iterative imputer with posterior sampling, which is not a full chained-equations implementation. See `docs/methodology.md`.

## Data
UCI Adult (Census Income), Becker and Kohavi, 1996, https://archive.ics.uci.edu/dataset/2/adult. Downloaded by `scripts/download_data.py`, not stored in this repository.

## License
MIT
