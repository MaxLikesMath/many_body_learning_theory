# Optimizer dynamics in the interaction algebra

[The report](../../results_descriptions/optimizer-dynamics.md) derives the laws, defines each score and discusses failures. [algebra.py](algebra.py) implements products in the table of function values. [run.py](run.py) predicts the next step with the current batch known. [windows.py](windows.py) makes forecasts before any of the next 32 batches are drawn. Both train with ordinary PyTorch optimizers.

## Reproduce

Run from this directory with Python 3.10 or newer. Training reuses the dataset loader and the requirements already in this repository. The CPU tests use generated arrays and require no download.

```sh
python -m pip install -r ../representation_flow/requirements.txt
python -m unittest -v test_dynamics
python summarize.py --out scratch/recomputed
```

The last command regenerates all summary tables and the figure from the included raw CSVs. It needs only NumPy and Matplotlib. To rerun the full experiments into separate directories use

```sh
python run.py --out scratch/steps
python windows.py --out scratch/windows
python summarize.py --steps scratch/steps --windows scratch/windows --out scratch/summary
```

A small end-to-end CPU run can use the following commands. Use fresh directories when changing the selected settings, since the summary reads every matching CSV in each directory.

```sh
python run.py --device cpu --short --runs 2 --only digits_relu --out scratch/demo-steps
python windows.py --device cpu --windows 1 --runs 2 --paths 2 --only digits_residual --out scratch/demo-windows
python summarize.py --steps scratch/demo-steps --windows scratch/demo-windows --out scratch/demo
```

The training scripts use CUDA if available. The included runs used Python 3.14.0, NumPy 2.6.0, Matplotlib 3.11.2 and PyTorch 2.16.0+cu132 on a laptop RTX 5080. All model calculations use float64. Seeds, initializations and batches are paired across optimizers within each setting. The row field `seed` is a replica index within the batched random stream. Changing the device, replica count or PyTorch version can change the trajectories. The independent generator for Adam forecasts leaves the training draw sequence untouched.

## Data and weighting

[The shared loader](../exchange_laws/datasets.py) downloads the original UCI archives to the ignored `../exchange_laws/data` directory on demand, checks the SHA-256 hashes of the members and preprocesses using the training split. Sources are [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) by Alpaydin and Kaynak and [Abalone](https://archive.ics.uci.edu/dataset/1/abalone) by Nash and colleagues, both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

A data pairing averages across rows and sums across outputs. Parameter pairings sum over entries. The reader measures label accessibility on a fixed held-out table using its labels, both before and after the update. No reader affects training. All scores use the original labels, with one-hot coding for digits and training standardization for ring counts. In both studies `step` counts already completed updates. `final_test` repeats the final test accuracy for digits or root mean squared error in rings for abalone on each row from a run.

## Saved results

* [Study A](results/) has nine raw files named by setting and optimizer. Each has 8 replicas times 12 observed steps. [steps.csv](results/steps.csv) summarizes them. The comparison with memory removed excludes the initial step where buffers are empty.
* [Study B](windows/) has twelve raw files, each with 8 replicas times 16 windows times 3 horizons. [horizons.csv](results/horizons.csv) reports directions, winner rates and errors. [profiles.csv](results/profiles.csv) gives measured endpoint changes. [switches.csv](results/switches.csv) compares the momentum forecasts to extrapolating the one-step sign. [intervals.csv](results/intervals.csv) and the [figure](results/forecast.png) use the paired replica bootstrap in [summarize.py](summarize.py).
* Each raw file ends with `_sgd.csv`, `_momentum.csv` or `_adam.csv`. The summary script ignores the derived files. Fractions are stored on a zero-to-one scale. Each setting has equal weight in the pooled tables. A pooled test metric spanning both tasks is left blank.

### Study A columns

| Columns | Meaning |
|---|---|
| `rank`, `residual_overlap`, `normal_share` | Dimension of the old span, maximum absolute residual pairing with a source and fraction of squared error signal left outside the span |
| `self_term`, `visible`, `noise`, `history` | Four signed contributions to progress along the inaccessible signal $N$ |
| `predicted`, `no_history`, `actual` | First-order progress with and without saved first moment, then measured finite progress |
| `layer1` through `layer4`, `head_force` | Contributions by parameter block and maximum absolute field of $N$ on the output block |
| `train_loss`, `all_predicted`, `loss_drop` | Training loss before the step, its predicted decrease and its measured decrease |
| `relative_edit`, `removal_effect`, `local_effect` | Norm of the removed component divided by step norm, finite difference in progress, and the corresponding difference after shrinking both steps by $10^{-4}$ and rescaling the result |
| `step_error` | Largest absolute parameter discrepancy against the actual optimizer |
| `output_norm`, `linear_error`, `no_history_error` | Norm of the actual held-out output change and absolute errors of the derivative predictions |
| `order1` through `order4` | Norms of the sums of anchored interactions of each order in changed layers |
| `single_error`, `pair_error`, `exact_error`, `secant_error` | Absolute errors using isolated changes, adding pairs, including every order, or propagating secant slopes |
| `accessI_K`, `predI_K`, `actualI_K` | Old reader score, predicted change and measured change for layer I and degree K |

### Study B columns

`horizon` is the number of updates from the forecast. `oldI_K` stores the reader score at that point of origin. The prefixes `pred`, `gradient` and `actual` refer to the optimizer forecast, a direction-only full-gradient control and the measured change. The suffix `normal` denotes progress along $N$ fixed at the start of the window. The suffix `I_K` denotes the change in layer I's degree K score. Subtract degree 1 from degree 2 to recover the change in product advantage. The gradient control uses one plain step at the specified learning rate for all horizons. Only its sign and layer ordering enter comparisons.

In [horizons.csv](results/horizons.csv) `hit` measures sign agreement per layer and `winner` measures the argmax of the three changes per window. `best_constant` is the most frequent winning layer in that slice. `rel_l1` is the sum of absolute prediction errors divided by the sum of absolute observed changes. The bootstrap groups all measurements from one replica and its matched optimizers within each setting. Intervals describe variation over training randomness on fixed data.
