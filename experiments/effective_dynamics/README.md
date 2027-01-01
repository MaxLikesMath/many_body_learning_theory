# Effective dynamics experiments

[Derivations](../../results_descriptions/effective-dynamics.md) · [Findings and limitations](../../results_descriptions/effective-evidence.md) · [Raw data](raw/) · [Tables and figures](results/)

Run from this directory. The benchmark scripts reuse [the original optimizer code](../optimizer_dynamics/) and [data loader](../exchange_laws/datasets.py). The first training run needs the UCI archives or network access. The loader checks hashes and uses the original labels of [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) by Alpaydin and Kaynak and [Abalone](https://archive.ics.uci.edu/dataset/1/abalone) by Nash and colleagues, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archives stay in the existing ignored cache.

## Reproduce

The recorded environment was Python 3.14, NumPy 2.6, Matplotlib 3.11.2, PyTorch 2.16.0+cu132, Windows, RTX 5080 Laptop GPU. Use the existing [requirements](../representation_flow/requirements.txt) with a compatible PyTorch installation. Calculations use float64 and four CPU threads in the learning scripts. For the included numerical results only NumPy and Matplotlib are needed. In order, the commands below rebuild predictions, tables, the small exact operator check and figures.

```sh
python analyze.py
python diagnostics.py
python certificate.py
python figures.py
```

For new measurements use the following sequence. The example sends new measurements to a separate directory. The last four commands rebuild the corresponding summaries. The CUDA timing study measures one batch of eight matched runs. Time it without other GPU workloads.

```sh
python -m unittest -v test_effective
python study.py --smoke --device cpu --only digits_residual --out scratch/smoke
python study.py --out scratch/raw
python predict.py --out scratch/raw
python correct.py --out scratch/raw
python blocks.py --out scratch/raw
python gates.py --out scratch/raw
python robust.py --out scratch/raw
python cost.py --raw scratch/raw
python local_cost.py --raw scratch/raw
python analyze.py --raw scratch/raw --out scratch/results
python diagnostics.py --raw scratch/raw --out scratch/results
python certificate.py --out scratch/results
python figures.py --raw scratch/raw --out scratch/results
```

`study.py`, `predict.py` and `correct.py` accept `--resume` to skip completed files. Use consistent devices, versions, run counts and settings across the three scripts. The CPU-only smoke test cannot replace the complete input to the analysis. On CPU the training streams will differ from the saved CUDA runs. The continuity table compares any new stream to the archived CUDA study and will reflect that. On a machine without CUDA omit the cost commands and use the included cost files for the figures, identifying them as the original timings.

From the repository root, `lake build`, `lake env lean Quickstart.lean`, then `lake env lean Audit.lean` and [the audit checker](../../scripts/check_axioms.py) verify the library. The earlier numerical checks are `python -m unittest -v test_dynamics` from `../optimizer_dynamics`.

## Population and chronology

Study B initialized eight independent replicas per setting in a batched stream, with the same weights and minibatches across SGD, heavy ball and Adam. We replay those runs at completed steps 32, 128 and 256. The original windows through step 512 stay untouched. [continuity.csv](results/continuity.csv) compares all six starting scores and one-step controls at the selected origins. Adam's frozen paths are independently resampled, so that comparison is blank. The settings are digits with ReLU or a residual MLP and Abalone with ReLU or tanh. All have three hidden layers of width 32 and biases. Training uses cross-entropy or half squared error. Batches contain 128 distinct rows with independent draws across steps. SGD and heavy ball use 0.03, heavy ball uses 0.9, and Adam uses 0.003 with the PyTorch default decays and offset. See [the earlier definitions](../../results_descriptions/optimizer-dynamics.md) for preprocessing, initialization, objectives and pairing.

The training random seed is 32701 plus the index in `windows.SETTINGS`. Branch seeds are 730001 plus 1000 times that index plus the origin step. Add 10000 for frozen Adam simulations. Each fork copies the weights, optimizer settings and state tensors, including the Adam counter. Only the fresh draw stream changes. Original runs have fixed schedules, no other buffers, no augmentation and no within-epoch cursor. Each batch of replicas is independent by row. Sharing future batch sequences **across optimizers** makes their comparison paired. Reporting treats times and optimizers within replica as dependent.

* `branch_TASK_OPT_STEP.npz` stores `start[seed,channel]`, `future[horizon,path,seed,channel]`, `params[horizon,path,seed,2]` and `seconds[horizon,2]`. Load with `np.load`, without pickle. The ten saved horizons include step 3 for Newton differences. Forecast paths 0–15 and scoring paths 16–31 are disjoint. Different horizons of a path use the same continuation. Parameter columns are distance to origin and distance to the opposite half's matched endpoint. Timing columns are incremental training and instrumentation seconds during data collection, including any concurrent workloads.
* `fit_TASK_OPT.npz` uses **12 other seeds** per setting and optimizer, starting at 65740 plus the setting index, and steps 0–512. Calibration origins run from 32 to 256 in strides of 32. Save all multiples of 16 plus every required future endpoint. `series[time,seed,channel]` contains levels. `aux[origin,seed,8]` holds six one-step reader responses and one normal response to a full-data optimizer step plus the cosine of the incoming first moment with the field, zero for SGD. `progress[origin,horizon,seed]` holds progress against the original normal. A single calibration trajectory supplies many dependent windows.
* `forecast_TASK_OPT.npz` stores the three evaluation origins, their two previous 16-step readings, `aux` and prospective predictions `[origin,horizon,seed,channel]`. Seven-channel arrays contain the six readers and normal progress. `correct_TASK_OPT.npz` adds the midpoint proposal, raw displacement ratio and Adam moment correction. CPU evaluation of these proposals starts from the replayed CUDA checkpoint. One cannot use a branch file to fit any calibration coefficient.
* `results/predictions.npz` stores one array per method with dimensions [288 origins, 9 horizons, 13 channels] and arrays `task, optimizer, step, seed, H`. Unavailable targets are NaN. No value is imputed for those targets.

### Channels

Columns in order are $L_1,L_2,L_3,Q_1,Q_2,Q_3,\chi,$ competition, pair, missing, loss, rank and progress. $L=A_{\tau,1}$ and $Q=A_{\tau,2}$ here label **scores**. $G=Q-L$ is calculated before any scoring. Both readers fit and score the original fixed test table, using centered columns, a free intercept, $h/\sqrt{32}$, all ordered products divided by 32 and ridge $10^{-3}$. A single off-diagonal product times $\sqrt2$ accounts for both copies. Cholesky solves give the same positive-definite ridge problem as the old reader.

On the training table, $N=Q_R r$ removes the span of the intercept, inputs and all hidden units with the original relative Gram cutoff $10^{-12}$. $\chi=C(N,N)$, competition is $C(N,r-N)$ and missing is $\|N\|^2$. These diagnostic couplings use **unit** coordinate scale across all optimizers to compare geometry. Progress is $\langle N_{\rm start}, f_{\rm end}-f_{\rm start}\rangle$. It is zero by definition at an origin. Pair is the field coupling of input coordinate 27 and product 28 × 36 on digits, and coordinate 0 and product 1 × 2 on Abalone, using zero-based input indices and the first output. Use the preprocessed inputs. The Abalone product is degenerate under its categorical constraint. Rank is the participation ratio $(\operatorname{tr}S)^2/\operatorname{tr}(S^2)$ for the centered last hidden Gram matrix, with a small denominator floor. All forecasts are changes. Probe labels never affect the network update.

## Predictors

The original algorithms appear in [study.py](study.py), [predict.py](predict.py) and [correct.py](correct.py).

| Key | Assumption or input |
|---|---|
| `zero`, `trend` | No change or $H/16$ times the last 16-step change. No old normal progress is extrapolated. |
| `gradient` | Reader derivative and old-normal work for $H\eta F$. The original one-step control used its sign and ordering only. |
| `frozen` | Original analytic SGD or momentum displacement, 32 simulated Adam paths on the current field table. Old reader derivatives and old normal. |
| `newton2`, `newton3` | Differences of independent-of-test rollout means through time two or three, using common paths across times. No clipping. |
| `tangent` | Fixed output Jacobian, full-data residuals at the linearized logits and updated optimizer state. Refit on the proposed real network. |
| `refresh` | Recompute full-data pressure, optimizer state and weights at every step. |
| `moment` | Same as refresh for SGD and momentum. Adam inserts the exact conditional second gradient moment at the proposed program. |
| `midpoint` | Freeze moments of the field for floor($H/2$) steps, rebuild at this proposal, integrate all $H$ frozen steps from the original state. Cap the final displacement norm by the initial parameter norm. The unguarded version broke a reader solve. |
| `rollout1`, `rollout4`, `rollout` | First 1, 4 or 16 reference futures averaged. Layer decisions use the largest mean signed change. The separate categorical vote uses the most frequent winning layer. |

[reduction.py](reduction.py) fits direct changes separately for each task and optimizer using the 96 calibration origin-seed rows per setting. Standardize features using the fit data, preserve the intercept and use ridge $0.08$ on the mean squared error. Predictions are unbounded. The common time coordinates are $\log t,32/t$. These are empirical linear projections with shrinkage. The horizon-specific maps have no semigroup constraint.

| Key | Additional features |
|---|---|
| `clock`, `stage` | Clock alone, or a categorical calibration mean change at that exact origin |
| `linear_only`, `readers` | Three linear scores, or all six scores |
| `slow` | Linear scores, loss and rank |
| `current`, `reduced` | All 12 levels excluding progress, then also the eight auxiliary coordinates for `reduced` |
| `no_chi`, `no_gap` | Drop $\chi$ or quadratic levels respectively from `reduced`. The latter keeps the response channels. |
| `no_labels` | Rank and fixed pair coupling. At inference these use inputs and network parameters without the target labels. Calibration is supervised. |
| `memory` | `reduced` plus changes of the 12 levels over the preceding 16 steps |
| `history`, `history5` | Six scores plus the two latest nonoverlapping 16-step changes in them, optionally also absolute changes. These generic time series have 20 and 32 nonconstant features versus 22 and 34. |
| `early`, `omit_stage` | Fit `reduced` on origins through 96, or leave out each evaluation origin time. The *targets* may extend past those times. |
| `transfer_arch`, `transfer_task` | Apply the partner architecture's fit on the same task, or the other task's ReLU fit at the same optimizer without scale recalibration. |

The small regression `local_field` fits each of the three $L$ and three $G$ changes using its own level, preceding 16-step change and current full-data optimizer response. Center inputs and targets within the calibration stage, fit shared-across-stage slopes and restore the stage mean. Use $\widehat{\delta Q}=\widehat{\delta L}+\widehat{\delta G}$. `local_ar` replaces the field derivative with the preceding 16-step change one interval farther back. `local_instant` omits the historical change. They use the same stage means. These methods require a known calibration stage. This comparison was added after examining initial digits results, so treat it as exploratory. All three need probe labels or prior measured scores. The field requires training labels too. A stage or clock-only lookup needs neither at inference. Other level and derivative dictionaries use labels as indicated by their channels.

### Repeated operator and memory

Using calibration times 16 through 496 at stride 16, standardize the 12 levels on source snapshots. Resolve the six readers and an intercept $R$. Residualize the other six on $R$ to obtain $W$. Fit the 16-step increment of $[R,W]$ by ridge on these coordinates with a free intercept and add identity. For row states write the matrix as $\left(\begin{smallmatrix}A&B\\C&D\end{smallmatrix}\right)$. The return at lag $j$ is $BD^j C$ on the right. `iterate` advances $R$ using $A$ alone. `initial` also propagates the measured $W_0D^j C$. `kernel1` and `kernel4` add one or four return terms. `joint` includes the whole history and checks agreement with the full matrix power to numerical tolerance. These apply from 16 steps onward only. [kernels.csv](results/kernels.csv) records norms, stable rank and spectral radius. This is an elimination within a fitted model.

## Analysis and uncertainty

* [metrics.csv](results/metrics.csv) pools layers within each metric. `sign` counts exact sign agreement, `winner` the largest signed change (first index breaks ties). The zero forecast abstains. `rel_l1` is the sum of absolute errors divided by the sum of absolute changes. `corr` is Pearson correlation against individual scoring outcomes. `mean_error_sq` is mean squared distance to the branch mean less the average sample variance divided by 16. `skill` divides that corrected error by estimated mean squared conditional change and subtracts from one. `explained` uses centered predictable variance, removing the branch-wise grand mean before estimating its noise correction. Both may be negative. Pooled ratios weight larger changes more.
* [uncertainty.csv](results/uncertainty.csv) includes the within-origin sample variance, corrected signal, their noise fraction and directional and layer vote and collision estimates from disjoint halves. The interval uses the extrema of the 16 reference paths. Nominal continuous coverage is $15/17$. [intervals.csv](results/intervals.csv) uses 2,000 paired bootstrap resamples of the eight replica indices within each task with all origins, scoring futures and matched optimizers together. The fits and datasets stay fixed. Intervals are pointwise and descriptive. [divergence.csv](results/divergence.csv) compares branch separation to movement.
* [leakage.csv](results/leakage.csv) compares five ordinary least-squares column spaces on the 24 evaluation origins per task and optimizer. All include three stage indicators. `gap` adds three $G$ scores, `readers` adds six scores instead, `fields` or `history` adds three current $G$ responses or preceding $G$ changes to the six, and `extra` uses the 12 levels. These are in-sample projections of the conditional mean estimated by cross-products of disjoint halves. They are separate from the unseen-seed predictions.
* [times.csv](results/times.csv) uses the calibration series, removing each time's replica mean separately for each coordinate before pooled lag correlations. The first lag below $1/e$ is blank if censored. `early` and `late` split at 256. [leads.csv](results/leads.csv) uses evaluation origins, centering within stage, and correlates the current or preceding measurement with mean future change. [transitions.csv](results/transitions.csv) flags a preceding maximum absolute linear movement above the fit cohort's 75th percentile. `hits` counts correct scoring futures and `error` and `base` are sums. [acquisition.csv](results/acquisition.csv) measures the first *sampled* crossing among previously subthreshold layers. `same` and `near` count exact and within-one-grid-interval predictions of positive events. No crossing by 256 is censored.
* [cost.csv](results/cost.csv) uses step 128 of digits ReLU and batch-of-eight wall time. Divide synchronized milliseconds by the median per-step time in three 100-update trials. Costs are for a single requested horizon. `train` is the time reference only. Other forecasts include endpoint probes or feature extraction as appropriate. The origin normal, labels, state and previously measured history are resident. `cached` and `local_cached` count only affine application with the dictionary already supplied. GPU peak is additional allocated PyTorch memory, excluding resident tensors and CUDA library workspaces. Zero for `train` is a placeholder for an unmeasured peak. CPU bytes count named input, coefficient and output arrays, not allocator overhead. Fitting data collection, offline calibration and history acquisition are excluded. `local_cost.py` checks the optimized implementation against the evaluated predictions.

## Separate extensions

[blocks.py](blocks.py) trains six CPU SGD replicas in each of ten designs, seed 38611 and independent batch stream 13429. Relative to the original digit MLP use 0.015 or 0.06, batch 32 or 512, width 64, five hidden layers, residual connections, Abalone tanh, or a small digit CNN. The CNN uses six 3×3 valid filters, six 1×1 filters, 2×2 average pooling, a 32-unit ReLU layer and the linear head. At steps 0, 32 and 256 compare known endpoints 1, 8, 32, 128 or 256 steps later on the first 256 test rows. All affine blocks include biases. `rows` groups output rows modulo four across layers. `random_sign` independently flips each parameter displacement sign while retaining its magnitude. Fit log-log slopes for factors 1, 1/2, 1/4 and 1/8 when all norms exceed $10^{-12}$. [gates.py](gates.py) reruns four designs, compares frozen activation gates on all 16 vertices and records the fraction of rows with any switch and their share of squared order magnitude.

`trace_*.csv` samples final linear score, rank and held-out loss every eight updates. [slow_transfer.csv](results/slow_transfer.csv) leaves one whole seed out of each design, using stage means at 32-step intervals through 256 plus ridge on the three within-stage deviations, optionally with the last eight-step changes. The same shared slopes are tested at steps 32, 128 and 256. This auxiliary study uses single outcomes. [robust.py](robust.py) trains six separate CPU runs for each of the twelve main settings with seed 74328 plus setting index. It doubles activations, normalizes each neuron by RMS, varies the penalty, and fits on one randomly permuted half of the held-out table (seed 7991) while scoring unpenalized prediction on the other half relative to the fitting-half intercept. Transfer gains can be negative.

All raw numerical tables are under `raw/`. [diagnostics.py](diagnostics.py) produces [orders](results/orders.csv), [scaling](results/scaling.csv), [gate comparisons](results/gates.csv), [width and training controls](results/width_times.csv), [probe checks](results/robustness.csv) and the other diagnostics. These scripts save measurements, not full checkpoints. Replay reconstructs the states.
