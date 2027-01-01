# Reproduce the representation experiments

Start with [Which interactions will a network make easy to read?](../../results_descriptions/representation-flow.md) for the predictions, mathematical proofs and interpretation. The [results](results/) include the runs behind both figures. The Python experiments run independently of Lean.

## Run from this directory

Use Python 3.10 or newer with NumPy, PyTorch and Matplotlib. Skip installation if the environment already has them. From the repository root change to `experiments/representation_flow`, then run

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_flow
python posterior.py --out scratch
python branch_posterior.py --out scratch
python train.py --device cpu --out scratch
python analyze.py --out scratch
```

`scratch` keeps the published tables intact. Omitting `--out` writes to `results`. To regenerate the figures and paired statistics from the included CSVs alone, run `python analyze.py`. The release run used Python 3.14.0, NumPy 2.6.0, PyTorch 2.16.0+cu132 on CPU with two PyTorch threads, and Matplotlib 3.11.2. Training took about six minutes here. `--device cuda` is optional. Floating-point and optimizer results may differ across devices and library versions.

For a shorter end-to-end check use `--draws 1024 --digit-draws 128` on `posterior.py` and `--seeds 2` on `train.py`. These small budgets are for checking execution. The unit tests, `branch_posterior.py`, `posterior.py --digit-draws 0` and `train.py --only spins` work offline. The full figure script needs both datasets and all three training conditions. `train.py --only digits` and `train.py --only pair` rerun a single image experiment.

## Data and experimental units

[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak (1998) comes from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). On first use `design.py` downloads the UCI archive into the ignored `data/optdigits.zip`, verifies both CSV members by SHA-256 and reads them in memory. For offline use place the original archive there. No images are redistributed in this directory.

I retained digits 0–7, sampled equal numbers without replacement within each split using NumPy seed 20261231, subtracted the training mean of each pixel and divided by the pooled standard deviation of the centered training array. The three binary digits of the class supply the signs. The same train and test sets are used for all seeds. The pair experiment uses the product of each split with itself. It never mixes train and test images. Seeds are the replicates for uncertainty estimates.

## What each script does

- [design.py](design.py) defines the tasks, couplings, sampling, predicted axes, ridge and ordinary projection measurements. The entries of the task matrix multiply the two patterns described in the report.
- [posterior.py](posterior.py) enumerates all 16,384 sign prefixes at widths 2 and 3. It also draws Gaussian prefixes at widths 32 and 32 on spins and 96 and 48 on digits. Every reader is integrated out analytically. In [posterior.csv](results/posterior.csv), `finite` is the exact sum. `tilt` uses 65,536 random spin prefixes and the feature-space formula, seed 100. `direct` uses 65,536 independent spin prefixes and the sample-space Gaussian residual, seed 200. `digits` uses the feature-space formula with 8,192 prefixes, seed 300. The latter three share samples across couplings within each method. For normalized importance weights $p_i$, scores $C_i$ and weighted mean $\bar C$, `mc_se` is $\sqrt{\sum_i p_i^2(C_i-\bar C)^2}$ on the training table. `ess` is $1/\sum_i p_i^2$. [checks.json](results/checks.json) compares the exact derivatives, centered finite differences, sign odds and variance identity.
- [branch_posterior.py](branch_posterior.py) groups the degree-two spin programs by their contributions to error and alignment and computes [posterior tail probabilities](results/branch_posterior.csv). Its alphabet, output scale and coupling are fixed in the code. The probability bound uses the exact count within $1/45$ of the continuous rank-one floor.
- [train.py](train.py) saves the metrics of every fit, without retaining weights. [spins.csv](results/spins.csv) and [digits.csv](results/digits.csv) each cover 60 fits of two-output networks. [pair.csv](results/pair.csv) covers 120 fits of two separate networks joined by a dot product, with either one or two output coordinates per branch. Each seed reinitializes the full model before each coupling. Training uses all rows, fixed step counts and Adam defaults except learning rate. No held-out metric selects a model.
- [analyze.py](analyze.py) pairs rows by seed and verifies the spectral bounds. [changes.csv](results/changes.csv) compares +0.8 to −0.8 and counts seeds in strictly increasing order across all five couplings. The interval uses the 2.5th and 97.5th percentiles of 20,000 paired bootstrap means, seed 17. [angles.csv](results/angles.csv) gives directions modulo 180° and [geometry.json](results/geometry.json) summarizes alignment and tied-direction tests. `between_seed_cos2` averages all ordered pairs of different seeds. The figure files are [response.png](results/response.png) and [branches.png](results/branches.png).
- [test_flow.py](test_flow.py) covers singular feature tables, both Gaussian formulas, numerical Gaussian integration, exact enumeration, grouped counts, grid gradients, predicted axes, removals and gap inequalities.

## Reading a training row

| Field | Meaning |
|---|---|
| `c`, `split`, `rank` | Task coupling, table scored and number of branch outputs. Rank zero marks the ordinary two-output network. |
| `mse` | Mean per row of the sum of squared output errors, or mean per pair of the scalar squared error. |
| `cross1`, `cross2` | Signed overlap of the two task patterns with the penalized reader at each hidden layer. |
| `control1`, `control2` | Same measurement using the two control patterns. |
| `diag`, `hard`, `hard_cross` with layer number | Average task accessibility, average unpenalized projection coverage, and unpenalized cross term. The projection discards singular values below $10^{-10}$ times the largest. |
| `floor` | Minimum error with unrestricted factors at this rank. |
| `left_` or `right_` plus `win`, `lose` | Fraction of the leading or weaker factor's squared length in the branch span. |
| `ablate_win`, `ablate_lose` with side prefix | Error after removing the named factor minus original error. |
| `coverage`, `cross`, `u_fraction` with side prefix | Trace, off-diagonal entry, and first diagonal entry divided by the trace of the branch projection in the task plane. |

At zero coupling there is no distinguished leading factor. Direction-specific entries are `nan` by design. The held-out tables are used for measurement and interventions. Neither the ridge score nor an edited feature table is used as a training objective.
