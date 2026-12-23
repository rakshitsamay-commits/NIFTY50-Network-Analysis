# NIFTY 50 stock networks

Which relationships between stocks persist when the sample changes? This SC663 course project at IIT Bombay compares two estimators of conditional dependence. For a fixed basket of 50 stocks, the methods agreed on **78 stable pairs** out of 1,225 possibilities.

![Network of stable stock pairs, with edges distinguished by estimator](figures/part_b_stable_network.png)

## How to read the result

Each node represents a stock. An edge indicates a statistical association between two return series after accounting for the other stocks in the model. Each method used 100 random half-samples of the 248 daily returns. An edge counted as stable for that method if it appeared in at least 80 fits.

| Estimator | Stable pairs | Unique to this method |
| --- | ---: | ---: |
| Graphical Lasso | 125 | 47 |
| Neighbourhood selection (OR rule) | 79 | 1 |

The [edge frequencies](results/part_b_edge_stability.csv) let you examine the sensitivity of each pair to resampling. The [summary](results/part_b_summary.json) records the selected penalties, simulation checks and overlap. The overlap measures agreement between estimators. It cannot establish causality or predict a trading return.

## Run the analysis

Use Python 3.11 or newer. Run commands from the repository root with a virtual environment activated.

```sh
python -m pip install -r requirements.txt
python verify_results.py
python code/sc663_project.py
```

The first script checks the included results using only the Python standard library. The second regenerates the simulations and solver diagnostics without a stock dataset. Output goes to `results/` and `figures/`. Re-running the analysis overwrites files in those directories.

### Recreate the stock network

The original [data provider](https://github.com/Kaldhen-Lepcha/Historical-Data/tree/main/Assignment-2) supplies daily data by constituent. The raw prices are excluded from this repository. Use the `close` column for each ticker in the [stock list](results/part_b_summary.json), join by common trading date and save as `data/nifty_prices.csv`. The first column must be `Date` in YYYY-MM-DD format, followed by 50 columns with ticker names in the listed order. Use positive prices and one row per common trading day.

The reference panel spans 1 July 2024 to 30 June 2025, with 249 dates. See [data provenance](data/nifty_source_metadata.json). The basket uses retrospective membership and the data provider does not label the close prices as adjusted. Corporate actions and changes in index membership can affect comparisons.

```sh
python code/sc663_project.py --part-b-prices data/nifty_prices.csv
python verify_results.py
```

To run just the stock analysis, add `--part-b-only`. The reference checks expect the original panel and seed. A different panel can give different edges.

## Implementation

- **Part A** compares two estimators on 40-node random and hub networks. Two precision-matrix generators, three sample sizes, eight penalties and 20 repetitions yield 3,840 result rows across both methods. [ROC curves](figures/part_a_mean_roc.png)
- **Part B** standardizes log returns, calibrates penalties on simulated data and checks edge stability by resampling. A simulation based on the estimated network checks self-consistency.
- **Part C2** fits a log-sum penalty by majorization-minimization with a spectral ADMM solver. [Objective history](figures/part_c2_mm_objective.png) and [bias comparison](figures/part_c2_bias_scatter.png)
- **Validation** compares a custom coordinate-descent Lasso solver to scikit-learn on one nodewise regression. [Coefficient comparison](results/custom_lasso_nodewise_validation.csv)

The [Python implementation](code/sc663_project.py) uses seed `6632026`. Generative AI assisted with the course project's implementation, debugging, numerical checks and report drafting.
