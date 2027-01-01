# How far ahead can we see a representation change?

[Theory and proofs](effective-dynamics.md) · [Protocol and data dictionary](../experiments/effective_dynamics/README.md) · [Raw observations](../experiments/effective_dynamics/raw/) · [Summary tables](../experiments/effective_dynamics/results/) · [Proposed blog post](../blogposts/mbl7.md)

**The frozen approximation loses much more than future minibatches force it to lose.** At 256 updates the layer with the largest signed change in quadratic advantage could be guessed on 85.8% of scoring futures by a vote from 16 independent continuations. Freezing fields selected it on 46.3%. Rebuilding fields and propagating an estimate of Adam's gradient second moment reached 78.3%. That calculation was expensive. A small calibrated regression gave 62.8%, and a matched history-only version gave 60.4%. The paired interval for the difference between these two regressions includes zero.

These results establish useful predictability on fixed tasks. They leave open whether a small **autonomous** set of interactions describes training. The best analytic forecast still evolves all the parameters. The best inexpensive forecasts in this comparison learn a separate response for each horizon.

![Forecast accuracy, error, intrinsic uncertainty and measured cost across horizons](../experiments/effective_dynamics/results/forecast.png)

## 1. Forecast before any future draw

The [archived windows](../experiments/optimizer_dynamics/results/horizons.csv) give 72.5%, 61.7% and 49.4% layer accuracy for the frozen model at 1, 8 and 32 steps, with errors 0.32, 1.78 and 8.27. Regenerating the old summary from its raw files reproduced these values. That design averaged 16 starting times per run including initialization. Here we replay the **same 96 trajectories** and branch at 32, 128 and 256 completed steps. The maximum discrepancy across the six starting scores was below $1.9\times10^{-15}$ in [the continuity check](../experiments/effective_dynamics/results/continuity.csv). Differences between old and new frozen scores reflect the selected times, new futures and Adam sampling. Compare methods within the new experiment.

There are four settings, three optimizers and eight matched seeds, 288 origins, 32 futures per origin and 9,216 continuations through 256 updates. At each horizon we score on 4,608 continuations. The other half estimates a vote, reference rollout means, intervals and noisy short differences. All 32 are used in two independent groups for the projection diagnostic. Forecasts use no scoring draws. Independent calibration uses 144 additional trajectories. Branches share their origins. Bootstrap intervals resample complete matched replica groups within settings, conditional on the fixed data and fitted models. They are descriptive pointwise intervals. The many methods and diagnostics make the comparisons exploratory. In particular the matched small regressions were added after inspecting the first digits results.

The target is $G=A_{\tau,2}-A_{\tau,1}$ on the original fixed labeled test table. Both scores use ridge $10^{-3}$ with intercept and original scaling. Forecast the largest **signed** $\delta G$ among three hidden layers, even when all decline. Each cell below is **correct layer (%) / normalized absolute error**. The latter is $\sum|\widehat{\delta G}-\delta G|/\sum|\delta G|$. Zero forecast scores 1. Larger changes contribute more to the ratio. The outcome is an individual scoring branch, not its sample mean.

| Steps | Frozen | Plain gradient | Three inputs per reader | Refreshed + moments | One rollout | Mean of 16 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 74.8 / 0.351 | 49.6 / 0.768 | 72.3 / 0.377 | 75.5 / 0.339 | 66.6 / 0.488 | 75.2 / 0.350 |
| 2 | 76.0 / 0.354 | 55.0 / 0.726 | 70.8 / 0.380 | 77.2 / 0.303 | 68.4 / 0.424 | 77.0 / 0.312 |
| 4 | 71.7 / 0.488 | 61.4 / 0.691 | 64.9 / 0.460 | 76.6 / 0.282 | 70.2 / 0.397 | 76.4 / 0.287 |
| 8 | 64.2 / 1.004 | 60.9 / 0.716 | 54.8 / 0.557 | 77.2 / 0.269 | 70.4 / 0.379 | 77.1 / 0.274 |
| 16 | 56.1 / 1.889 | 55.0 / 0.773 | 55.2 / 0.548 | 76.7 / 0.260 | 70.0 / 0.344 | 76.9 / 0.250 |
| 32 | 53.6 / 3.360 | 52.0 / 0.915 | 53.5 / 0.524 | 76.7 / 0.282 | 72.9 / 0.292 | 77.7 / 0.222 |
| 64 | 51.9 / 5.933 | 50.7 / 1.289 | 56.5 / 0.491 | 77.8 / 0.355 | 76.0 / 0.259 | 80.6 / 0.186 |
| 128 | 47.6 / 10.739 | 46.7 / 2.208 | 58.9 / 0.476 | 79.4 / 0.438 | 77.7 / 0.223 | 83.5 / 0.166 |
| 256 | 46.3 / 19.575 | 44.0 / 4.001 | 62.8 / 0.477 | 78.3 / 0.522 | 81.5 / 0.206 | 86.1 / 0.150 |

[Complete metrics](../experiments/effective_dynamics/results/metrics.csv) · [Paired 95% intervals](../experiments/effective_dynamics/results/intervals.csv). The gain in layer choice for refreshed fields plus moments over frozen was 23.1 percentage points at 32 (interval 19.9 to 26.3) and 31.9 at 256 (27.0 to 37.0). For three inputs over frozen the corresponding gains were essentially zero at 32 (−5.2 to 4.9) and 16.5 points at 256 (10.4 to 22.6). Improvements depend on the estimand.

## 2. How much accuracy could any method achieve?

At each origin let $m$ and $\sigma^2$ be the conditional mean and variance of the change. Estimate the average $\sigma^2$ from within-origin variance on the scoring half. The noise share below divides by $\mathbb E(\sigma^2+m^2)$. A forecast's estimated squared error against $m$ subtracts $\sigma^2/16$ from its squared distance to the scoring mean. The categorical lower estimate predicts the sign or winning layer by a vote of the reference half. The upper estimate uses independent cross-half agreement and [the collision inequality](effective-dynamics.md#10-what-is-predictable). These estimate population bounds, with finite-sample error. They are not confidence intervals. Predicting the most frequent argmax and taking the argmax of the mean answer different questions.

| Horizon | Within-origin variance | Noise share | Sign estimates | Layer estimates | Interval coverage |
|---:|---:|---:|---:|---:|---:|
| 1 | $3.33\times10^{-8}$ | 12.21% | 84.6–88.7% | 74.5–81.2% | 88.7% |
| 32 | $2.15\times10^{-6}$ | 2.79% | 85.4–89.6% | 77.1–83.7% | 87.7% |
| 256 | $3.44\times10^{-6}$ | 1.74% | 92.7–94.7% | 85.8–89.9% | 88.2% |

The interval is the reference minimum to maximum. Continuous exchangeability predicts 88.24%. Pooled coverage over horizons was 88.34%. This measures calibration of a costly sampling reference. No predictive interval guarantee is claimed for the fitted models.

Absolute noise went up. Typical changes grew faster. The mean absolute change rose from 0.000308 to 0.00792. Mean separation of paired parameter endpoints grew from 0.0214 to 0.605 in Euclidean norm, reaching 35.3% of the mean distance traveled from the checkpoint at 256. Long-run changes could therefore be *easier* to rank across layers even as parameters separated. This does not show chaos.

**Stage matters.** At horizon 32, noise shares at origins 32, 128 and 256 were 1.7%, 30.6% and 48.4%. The pooled 2.8% gives substantial weight to large early changes. At horizon 256 those shares were 1.0%, 7.5% and 12.6%. The compact forecast had layer accuracies 69.1%, 65.7%, 53.6% and error ratios 0.347, 0.675, 0.916 across the three origins at that horizon. The same nominally long forecast late in training can have little practical magnitude skill.

[All uncertainty estimates](../experiments/effective_dynamics/results/uncertainty.csv) · [Parameter distances](../experiments/effective_dynamics/results/divergence.csv)

## 3. What changed the forecasts?

**Rebuild the field.** The fixed-Jacobian control evolves residuals and memory on the first jet of the logits and then measures the real network at the proposed endpoint. Its error at 32 was 0.424 against 3.360 frozen. Refreshing the whole network each full-data step reached 0.291. Replacing Adam's squared mean field by the exact conditional mean square at each proposed state further reduced it to 0.282. At 256 these four errors were 19.575, 0.677, 0.540 and 0.522. These are nested algorithmic comparisons. Finite endpoint refitting is itself a change from the old differential forecast.

| Optimizer, 256 updates | Frozen | Refreshed | With moment correction | Mean of 16 |
|---|---:|---:|---:|---:|
| SGD | 50.5 / 5.70 | 92.5 / 0.074 | 92.5 / 0.074 | 93.2 / 0.047 |
| Heavy ball | 43.2 / 41.4 | 68.5 / 1.03 | 68.5 / 1.03 | 80.2 / 0.239 |
| Adam | 45.3 / 22.1 | 71.2 / 0.852 | 73.8 / 0.787 | 85.0 / 0.239 |

The Adam gain is 2.6 percentage points (0.4 to 5.5). This changes an input to the deterministic closure, leaving correlations of successive states unresolved. Heavy ball is an important failure. Full refresh still lost to zero on magnitude. One direct stochastic continuation beat full refresh plus moments in pooled magnitude at 256 by a wide margin. At 8 steps refresh plus moments was competitive with 16 stochastic continuations.

**Acceleration can be worse than velocity.** The second- and third-order Newton forecasts used conditional changes through steps two and three estimated on the 16 reference futures. At 32 their normalized errors were about 10.5 and 96.1. At 256 they were about 381 and 29,400. The experiment cannot separate deterministic truncation from Monte Carlo amplification. The [swap counterexample](effective-dynamics.md#2-exact-training-operator-and-temporal-order) isolates the former. An unguarded midpoint proposal made a quadratic Gram solve fail on digits. Limiting the displacement by the original parameter norm affected 35.1% of proposals at 32 and 98.6% at 256. Even capped it gave error 4.01 and layer accuracy 33.3% at 256. [Overshoot measurements](../experiments/effective_dynamics/results/caps.csv)

### Three numbers per reader

For each linear score or product advantage $g$, within task and optimizer, fit

$$
 \widehat{\delta_H g}=\bar y_{t,H}
 + b_H^\top(x_t-\bar x_t),\qquad
 x_t=(g_t,\ g_t-g_{t-16},\ D g_t[d_{\rm full}]).
$$

The bars are calibration means at the same training stage, computed from 12 other seeds. $d_{\rm full}$ uses current optimizer memory with the full-data gradient. This is a small projection of a **horizon-specific** response. A generic control replaces the last coordinate by $g_{t-16}-g_{t-32}$. At 256 its layer accuracy was 60.4% versus 62.8% with the field. The paired gain interval was −0.9 to 6.2 percentage points. Error fell from 0.493 to 0.477 (difference interval −0.039 to 0.006). Stage means alone already gave 60.8% and 0.555. Relative to stage alone the error improvement had interval 0.041 to 0.117. At 32 the field improved layer choice over the matched history control by 4.2 points (1.8 to 6.5). The field has more evident incremental value nearer the origin.

A second direct regression uses 22 continuous inputs including two clock coordinates, six readers, six other measured levels and eight pressure or alignment features. It got 63.3% and 0.532 at 256. Adding twelve lag changes worsened these to 59.0% and 0.561. A generic 20-input history regression gave 58.3% and 0.530. The 22-input model explained 78.9% of centered predictable variance in $\delta G$ pooled across settings. That number includes predictable differences between settings and stages.

**Transfer costs.** Fitting that regression on only origins through step 96 gave 54.1% and 0.695 at 256, omitting the evaluation origin time gave 59.9% and 0.766, swapping architectures within a task gave 51.2% and 0.827, and transferring from the other dataset's ReLU fit gave 22.6% and about 19.0. The raw coupling units and task rates differ greatly. This is an uncalibrated transfer failure. A clock, participation ratio and fixed input coupling without label access at inference reached 59.2% and 0.583. The calibration still used labels. A smooth clock alone gave 59.5% and 0.562.

## 4. Which observables are predictable?

The table uses the 22-input direct fit on unseen seeds at 256 steps. Predictable $R^2$ subtracts estimated scoring-mean noise from the squared forecast error and corrects the variance denominator for mean-estimation noise. Correlation compares the forecast with individual outcomes. All diagnostic couplings here use unit metric to separate geometric capacity from current optimizer scaling.

| Change | Noise share | Sign correct | MAE | Normalized MAE | Correlation | Predictable $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| Linear score | 0.14% | 98.2% | 0.0055 | 0.133 | 0.986 | 0.975 |
| Quadratic score | 0.05% | 98.4% | 0.0041 | 0.105 | 0.993 | 0.986 |
| Product advantage | 1.74% | 78.7% | 0.0042 | 0.532 | 0.884 | 0.789 |
| Learnability $\chi(r)$ | 3.80% | 87.3% | 0.0003 | 0.234 | 0.962 | 0.974 |
| Cross term $C(N,r-N)$ | 4.93% | 76.0% | 0.0016 | 0.419 | 0.966 | 0.960 |
| Selected data coupling | 1.25% | 88.2% | 35.14 | 0.241 | 0.956 | 0.923 |
| Squared missing signal | 0.12% | 99.9% | 0.0030 | 0.093 | 0.994 | 0.990 |
| Old-normal progress | 0.09% | 100% | 0.0059 | 0.117 | 0.991 | 0.982 |
| Final-layer participation ratio | 5.81% | 78.9% | 0.226 | 0.617 | 0.763 | 0.629 |
| Training loss | 0.02% | 97.9% | 0.015 | 0.090 | 0.995 | 0.991 |

For comparison, at 256 the three-input regression for $G$ gave sign 81.1%, MAE 0.00378, correlation 0.912 and predictable $R^2=0.833$. Refreshed fields plus moments gave 78.3%, 0.00414, 0.911 and 0.763. They order the layers better while estimating some magnitudes worse. The selected data coupling was a particular failure for refresh, with predictable $R^2=-0.207$. Its scale is dominated by digits, and the Abalone indicator product reduces to an affine function on those rows. Do not interpret the pooled magnitude as a universal interaction strength.

The linear and quadratic changes share a large component which cancels from $G$. Good scores on each separately leave room for substantial relative error in their difference. Progress along the old invisible residual is overwhelmingly positive at 256. The high sign rate alone supplies little evidence of a useful theory.

## 5. Closure, eliminated memory and timescales

![Conditional projection residuals, autocorrelation, block truncation and gate scaling](../experiments/effective_dynamics/results/structure.png)

**Direct leakage.** For each of 12 task–optimizer combinations project onto a dictionary on its 24 measured origins, including three stage indicators. Split the 32 branches to estimate the squared orthogonal residual of the mean $\delta G$ across all three readers. The ratios are sums of estimated residual energies divided by sums of estimated mean-change energies. They measure one target family on the sampled origin law. They allow coefficients fit to these same origins. They are therefore more favorable than a transfer test.

| Columns beyond stage | Typical total rank | 1 | 8 | 32 | 256 |
|---|---:|---:|---:|---:|---:|
| Three $G$ values | 6 | 37.75% | 27.89% | 15.82% | 11.34% |
| Six reader scores | 9 | 23.67% | 17.49% | 7.92% | 5.70% |
| Readers and three recent changes in $G$ | 12 | 13.30% | 9.90% | 4.66% | 3.74% |
| Readers and three field responses of $G$ | 12 | 0.14% | 6.66% | 4.61% | 3.95% |
| Readers and six other current levels | 15 | 11.18% | 7.12% | 2.56% | 1.94% |

The field makes a striking difference to the one-step residual at matched rank. By 256 it offers little over a lag. The denominator also changes. A smaller fractional residual at longer horizons does not imply a smaller absolute error. [Raw projection results](../experiments/effective_dynamics/results/leakage.csv)

**Repeated prediction.** Fit a *single* 16-step linear map with six reader coordinates, an intercept and six residualized auxiliary variables, then algebraically eliminate the latter. Keep the same transition for all lags. These numbers concern the fitted operator. They do not estimate a unique Mori–Zwanzig kernel of the full trainer.

| Treatment of the six omitted variables at 256 | Layer accuracy | Error | SGD error | Heavy-ball error | Adam error |
|---|---:|---:|---:|---:|---:|
| Ignore entirely | 61.5% | 0.733 | 0.528 | 1.05 | 0.773 |
| Initial contribution only | 59.4% | 0.784 | 0.595 | 1.04 | 0.852 |
| Initial plus first return | 59.6% | 0.765 | 0.593 | 0.998 | 0.831 |
| Initial plus four returns | 59.8% | 0.725 | 0.584 | 0.902 | 0.791 |
| Initial plus all returns | 60.2% | 0.683 | 0.556 | 0.825 | 0.759 |

Against initial contribution alone, all returns reduced pooled error by 0.101 (paired interval 0.068 to 0.133) and SGD error by 0.039 (0.008 to 0.068). Against ignoring the six variables entirely the pooled improvement was 0.050 (0.016 to 0.083), while SGD error **increased** by 0.028 (−0.024 to 0.087). There is evidence for return effects without optimizer memory, but no robust standalone SGD gain here. A naive lag regression performed worse too.

The median [kernel](../experiments/effective_dynamics/results/kernels.csv) Frobenius norm fell from 0.0126 to 0.00219 between lags zero and 15. Median stable ranks were 1.03 and 1.04. This is close to one dominant direction at each lag. It does not imply that the same direction persists or that the whole Hankel array has rank one. Two of twelve unresolved blocks had spectral radius slightly above one. The decay hypothesis in the theoretical bound cannot simply be assumed.

**Persistence.** Remove each time's ensemble mean across calibration replicas. Median level correlations at lag 16 were 0.95 linear, 0.93 for $G$, 0.98 for the fixed coupling, 0.38 for learnability and 0.05 for competition. The cross term fell below $1/e$ at the first observed lag in all twelve fits. $G$ did not cross below that threshold through 256 in any full-series fit. At lag 16 the median correlation of *increments* of $G$ was just 0.03. Stable differences between runs can coexist with rapidly changing velocities. The grid cannot resolve faster decay. This is finite nonstationary persistence, without a demonstrated equilibrium relaxation time.

On separate SGD trajectories, a three-variable predictor using final linear score, participation ratio and loss was compared with a stage mean by leaving out one whole seed. At 256 the base digit MLP improved from 0.266 to 0.110 normalized error, the deeper one from 0.162 to 0.076, the wider one from 0.182 to 0.128, but the CNN worsened from 0.197 to 0.219. The same regression at half and double the base learning rate gave 0.077 and 0.210. Smaller and larger batches gave 0.163 and 0.128. Adding one lag sometimes helped at eight steps and hurt at 256. Six seeds per setting and single outcomes cannot identify a scaling law.

When the maximum preceding linear movement exceeded the fit cohort's upper quartile, refreshed 32-step $G$ MAE rose from 0.000865 to 0.00179, while normalized error fell from 0.616 to 0.182. Large movements have larger targets too. This proxy for a transition does not establish a breakdown of timescale separation.

[Persistence](../experiments/effective_dynamics/results/times.csv) · [Design controls](../experiments/effective_dynamics/results/width_times.csv) · [Held-seed predictions](../experiments/effective_dynamics/results/slow_transfer.csv) · [Movement strata](../experiments/effective_dynamics/results/transitions.csv)

## 6. Does readiness predict acquisition?

Within task and optimizer remove stage means before correlating current quantities with future changes. Across twelve settings median correlations of current $\chi(r)$ with old-normal progress were 0.28, 0.39, 0.33 and 0.16 at horizons 1, 8, 32 and 256. Including the signed cross term gave 0.52, 0.59, 0.31 and 0.17. This combination is the instantaneous full-gradient pressure in the unit metric. Its advantage was local. The lagged change in $\chi$ correlated only 0.02 at 32 and −0.09 at 256 with subsequent final linear gain. Dropping $\chi$ from the 22-input model changed normalized $G$ error at 256 from 0.532 to 0.529. These data offer little support for using raw $\chi$ alone as a clock for acquiring a feature.

Adding quadratic levels to linear levels and time reduced error for *future linear change* from 0.250 to 0.220 at 32 and 0.153 to 0.132 at 256. A preceding rise in second-layer $G$ correlated −0.20 with subsequent final linear change at 32, versus +0.14 for preceding final-layer $G$. Neither association identifies a causal prerequisite. Testing one would require an intervention preserving other learning pressures.

**First sampled crossing.** Among 584 origin-layer cases starting below a linear score of 0.60, 22.3% of scoring paths crossed it on the nine-point grid. Refreshed fields plus moments predicted the exact first sampled crossing for 91.6% of those crossings. Three inputs gave 66.9%, stage means 59.2%, frozen 36.0%. At 0.70 the same four rates were 42.4%, 55.9%, 48.6% and 10.2%. At 0.80 only seven positive scoring cases occurred. Thresholds are exploratory. A first crossing among nine samples is not a permanent acquisition date.

**Probe dependence.** Across the independent robustness runs, doubling activations retained 74.0% of winning layers, ridge $10^{-4}$ retained 74.0%, ridge $10^{-2}$ retained 55.6%, and per-neuron RMS normalization retained 44.4%. Fitting the probe on half the held-out rows and scoring on the other half retained 66.3% of winners and 72.9% of change signs. This last target also replaces penalized in-table fit by held-out prediction. Conclusions about ease of reading depend on these choices.

[Lead correlations](../experiments/effective_dynamics/results/leads.csv) · [Crossing counts](../experiments/effective_dynamics/results/acquisition.csv) · [Probe sensitivity](../experiments/effective_dynamics/results/robustness.csv)

## 7. How many simultaneous block orders matter?

The original [local reconstruction](optimizer-dynamics.md) improved from 1.92% to 0.47% median error by including pairs. A separate extension used six fresh SGD seeds per design, starts at 0, 32 and 256, and 256 test rows. **Both endpoint weights are supplied.** Each entry is the median residual norm after isolated layers or after pairs, divided by actual output-change norm, in percent.

| Design | 1 step, single / pair | 32 steps | 256 steps |
|---|---:|---:|---:|
| Digit ReLU | 3.38 / 0.99 | 25.37 / 4.48 | 57.61 / 18.13 |
| Double rate | 4.60 / 1.55 | 26.81 / 4.19 | 51.09 / 14.73 |
| Batch 32 | 3.63 / 1.26 | 24.20 / 4.65 | 57.97 / 18.31 |
| Batch 512 | 2.23 / 0.74 | 24.78 / 4.49 | 57.94 / 18.45 |
| Width 64 | 2.53 / 0.79 | 23.80 / 3.81 | 50.78 / 13.03 |
| Five hidden layers | 7.64 / 4.63 | 37.09 / 12.12 | 71.30 / 34.02 |
| Residual | 2.04 / 0.68 | 20.38 / 2.53 | 49.88 / 12.31 |
| Small CNN | 1.53 / 0.27 | 16.04 / 3.26 | 69.16 / 27.60 |
| Abalone tanh | 0.335 / 0.002 | 4.77 / 0.157 | 25.06 / 3.06 |

Pairs improved all 900 trained full-scale layer reconstructions. All orders closed to absolute error below $2.6\times10^{-15}$ across the intervention study. At horizon 256 the median residual error after retaining orders one through six successively was 71.3%, 34.0%, 11.2%, 4.46%, 0.96% and numerical zero in the five-hidden-layer MLP. Three orders sufficed for a 5% median target in the base MLP, four in the deeper one. The base pair error fell from 25.7% starting at initialization to 2.6% starting at step 256. Grouping rows across layers instead gave 15.9% pooled pair error, versus 18.1% for layers.

**Taylor scaling and gates.** Shrink each displacement by factors down to 1/8 and estimate log-log slopes per endpoint. The third-order norm on one-step tanh updates had median slope 3.00. On the base ReLU model it was 1.69, compared with exactly 3.00 when using the original gates throughout. On the latter network 44.5% of rows at the median had some gate switch across the 16 vertices. The median share of third-order squared magnitude on affected rows was 99.999%. Median third-order norm fell from 0.00359 to 0.00000854 with gates fixed. The [margin calculation](effective-dynamics.md#9-five-meanings-of-order-and-a-gate-law) explains how such a discrepancy is possible. It does not identify the margin exponent from these four scales.

Independent random sign flips at matched coordinate magnitudes did not reveal systematic extra suppression of trained higher orders. For example, third-order norm divided by cubed displacement norm at one step had median 42.3 trained versus 5.06 randomized in the base MLP. This control destroys alignment and changes the gates encountered. It rules out a simple claim that trained updates always have smaller absolute high-order effects than matched random directions.

[Orders, stages and blocks](../experiments/effective_dynamics/results/orders.csv) · [Scaling](../experiments/effective_dynamics/results/scaling.csv) · [Gate controls](../experiments/effective_dynamics/results/gates.csv)

## 8. Cost and the remaining scientific claim

Representative timing uses eight batched digit ReLU networks at step 128. Values below are medians across the three optimizers, taken separately in each column. Time includes endpoint measurement for rollout and refresh or requisite current input extraction for the regressions. The origin normal and past measurements are resident. Peak memory counts extra PyTorch allocation. Training the calibration ensemble is an additional offline cost. Absolute costs depend strongly on hardware, vectorization and the reader implementation.

| Forecast | Step equivalents at 32 | At 256 | ms at 256 | Extra GPU MiB at 256 |
|---|---:|---:|---:|---:|
| Training alone | 32 | 256 | 422 | unmeasured |
| Three inputs per reader | 70 | 70 | 116 | 561 |
| 22-input fit | 180 | 180 | 296 | 571 |
| Frozen | 90 | 103 | 150 | 517 |
| Refreshed plus moments | 191 | 867 | 1,430 | 352 |
| One stochastic rollout | 128 | 404 | 851 | 352 |
| 16 stochastic rollouts | 983 | 1,310 | 2,274 | 5,126 |

[Timing and memory data](../experiments/effective_dynamics/results/cost.csv). With cached inputs the three-input affine application cost about 0.008 step per horizon. Reader extraction dominates. Refreshed dynamics use about 30 training batches of data per update for digits, and the tangent control also processes all rows. The frozen Adam calculation itself simulates 32 paths of field contractions. The Newton methods require early independent rollouts and multiple endpoint probes. Step equivalents are elapsed-time ratios, not counts of updated examples. There is no demonstrated training speedup from full refresh.

### Summary of tests

| Claim | Result | Limitation |
|---|---|---|
| Freezing explains part of long-horizon failure | Supported by strong gains on refreshing | Full parameter trajectory required |
| Future batches force the frozen failure | Contradicted by independent rollouts and votes | Fixed tasks and checkpoint law |
| A compact forecast can retain useful signal | Supported for magnitudes, weaker for layer choice | Stage calibration matters, cross-task transfer failed |
| Current field gives a durable advantage over history | Clearer at short horizons, inconclusive for the small regression at 256 | Pointwise intervals, exploratory model |
| The omitted variables have a measurable return | Yes in the fitted model | All returns did not consistently beat ignoring auxiliaries |
| Persistent observables are automatically closed | Unsupported | Increments lose persistence and unresolved power can grow |
| Raising quadratic accessibility forces later linear gains | Unsupported as a general rule | Some predictive improvement from current quadratic levels |
| High learnability implies immediate construction | False without pressure alignment | Current residual, metric and moving span matter |
| Pair interactions stay sufficient | False at a fixed tight tolerance | Important improvements still occurred at every tested layer endpoint |
| High-order suppression is smooth Taylor scaling alone | Inadequate for ReLU at the tested scales | A fixed finite table eventually has fixed gates away from zero margins |
| The weighted column condition controls repeated compression | Proved and checked on a finite example | No neural-network certificate |

The most useful next test is to estimate a **conditional return operator** on a larger independent ensemble, measuring its off-sample error against the separate stage, history and rollout controls. The present projection residual and the six-coordinate elimination do not certify real-network low-order closure. Slow-variable fits on wider, deeper and convolutional networks are subsidiary single-trajectory tests. No transformer or sequence prediction benchmark, optimizer schedule sweep, causal plasticity intervention or complete empirical program-orbital expansion was run. Formal results and the boundaries of their interpretation are listed in [the proof index](effective-dynamics.md#12-what-was-checked).
