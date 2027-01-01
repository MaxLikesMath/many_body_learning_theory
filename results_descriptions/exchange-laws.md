# What must be true at every cut of a learned model?

Train two copies of a model independently on the same dataset. Run each to a hidden layer. Give each copy the other one's remaining layers. **How often does the exchange hurt, how much does it hurt, and how are the answers at different cuts related?**

This gives us an experiment we can run without choosing a target feature, a special loss or a bottleneck. It also separates three claims with very different scopes.

| Scope | Prediction |
|---|---|
| Any distribution of trained programs | The frequency with which the original matching wins puts a lower bound on dependence between the representation and the remaining weights. |
| Gibbs posterior with a prior that factors across the exchange | Mean damage equals an information cost. All exchanges obey the same odds formula. Their sign scores satisfy triangle inequalities and a nonnegative interaction spectrum even when we do not know the temperature. |
| Any model with a rescalable channel and independent Gaussian weight priors | Incoming and outgoing weights obey a balance law and a fluctuation law, independent of dataset, loss and temperature. |

I ran 2,400 neural-network fits on ordinary digit classification and ring-count regression. The temperature-free inequalities were consistent with the measurements. A single temperature estimated from individual weight exchanges **failed to predict how often large joint exchanges help** in several networks. A further check on new depths also challenged a tempting empirical pattern about where the weakest coupling sits.

[Code and reproduction guide](../experiments/exchange_laws/README.md) · [Measurements](../experiments/exchange_laws/results/) · [Lean proofs](../MBL/Exchange.lean)

## 1. A measurement of interactions that cross a cut

A **program** is one setting of all the parameters. Split them into two blocks $a,b$. The split could be at a layer, around a single weight, or around any set of parameter atoms. Write $L(a,b)$ for the mean loss on a fixed dataset. Draw two independent programs $(a,b)$ and $(a',b')$ from the same distribution. Define the **exchange cost**

$$
W=L(a,b')+L(a',b)-L(a,b)-L(a',b').
$$

A positive cost means the original matching was better. Using both exchanged models is important. A difference in the quality of the two prefixes alone cancels, as does a difference due only to the suffixes.

Here is the connection to the [interaction algebra](../blogposts/interaction_algebra.md). Expand the loss Hamiltonian in a product basis of program observables,

$$
L(a,b)=\sum_{i,j} J_{ij}\,\phi_i(a)\psi_j(b).
$$

The functions $\phi_i,\psi_j$ measure modes of the two blocks, index zero denotes a constant, and $J_{ij}$ is the coefficient coupling two modes. Substitute into the four losses to get

$$
\boxed{W=-\sum_{i\ne 0,j\ne 0} J_{ij}
  [\phi_i(a)-\phi_i(a')][\psi_j(b)-\psi_j(b')].}
$$

**Only interactions touching both sides survive.** This is exact in the finite algebra. The four-loss measurement itself works for real-valued weights without expanding the network. For any distribution with the required moments the mean cost is $-2\sum_{ij}J_{ij}\operatorname{Cov}(\phi_i,\psi_j)$ in the finite expansion. Covariance means the average product after subtracting each mean. We have a way to measure a contraction of the interaction coefficients and program correlations without constructing either table.

At a computational cut let $S=S(a)$ contain all activations needed to continue on all examples, including any skip connection that crosses it. The suffix reads only $S$ and $b$. We can therefore exchange the activation tables in this calculation. In the residual network the full state after the second layer includes the saved skip value. A split around an arbitrary parameter is still an interaction measurement, but need not correspond to a layer.

## 2. A bound that needs no Bayesian assumption

Let $P$ describe the random pair $(S,b)$ across independent training runs on fixed data. Let $Q=P_S P_b$ use the same two marginal distributions but choose the table and suffix independently. Define

$$
I(S;b)=D_{\rm KL}(P\Vert Q),\qquad
p=\Pr(W>0)+\tfrac12\Pr(W=0).
$$

$D_{\rm KL}$ is the average under the first distribution of its log density ratio to the second. $I$ is mutual information, the dependence of the **learned table and the suffix across runs**. Neither the input nor its label is the random variable in this definition. With logs to base two, this quantity is in bits.

**Law 1.** Write $H_2(p)=-p\log_2 p-(1-p)\log_2(1-p)$ for the entropy of a binary outcome. Take $0\log 0=0$. Then

$$
\boxed{I(S;b)\ \ge\ \tfrac12 [1-H_2(p)]\quad\text{bits}.}
$$

**Proof.** Under two copies of $Q$, exchanging suffixes is a symmetry. A detector that reports whether the original matching wins, breaking ties with a fair coin, succeeds half the time. Under two copies of $P$ it succeeds with probability $p$. Grouping observations by this one bit can only reduce KL divergence, by the log-sum inequality. The original divergence is $2I(S;b)$ by independence. The divergence of the two binary laws is $1-H_2(p)$. Divide by two. This works even when the original divergence is infinite.

A binary decision discards a lot of information. This particular lower bound can never certify more than half a bit. Its advantage is that it remains valid for an unknown optimizer distribution. It certifies coordination, which can include agreement on an arbitrary hidden coordinate system.

## 3. What the posterior adds

The Gibbs posterior starts from a prior $\mu_A\mu_B$ and weights each program by $\exp(-tL)$, where $t=\beta m$ for inverse temperature $\beta$ and $m$ examples. The partition function $Z$ normalizes the weights. The results below hold for arbitrary data and loss with finite normalizers and the stated expectations. Take $t>0$ and finite losses on prior support. For an ordinary Bayesian posterior use the mean negative log likelihood and $\beta=1$.

### Law 2. The mean cost is exactly a measure of dependence

Use natural logs here. At a complete cut, [Part 6](../blogposts/mbl6.md) says the posterior table law is proportional to its prior frequency times the evidence of all possible completions. Given a table $s$, the conditional distribution of the remaining program is

$$
q_s(db)=\frac{\mu_B(db)e^{-tL(s,b)}}{Z_>(s)},\qquad
Z_>(s)=\int e^{-tL(s,b)}\mu_B(db).
$$

The suffix free energy is $-\log Z_>(s)/\beta$. For two fixed tables, compare the readers that the posterior would supply for each. Subtract their log densities, then average once over each conditional law in opposite directions. The free-energy terms cancel. This proves

$$
\boxed{t\,\mathbb E[W\mid s,s']
=D_{\rm KL}(q_s\Vert q_{s'})+D_{\rm KL}(q_{s'}\Vert q_s).}
$$

So two representations have zero expected exchange cost precisely when they induce the same distribution of ways to finish the computation. They can look very different as activation arrays.

Averaging over both tables gives another useful form,

$$
\boxed{\frac{t}{2}\mathbb E W
=D_{\rm KL}(P\Vert Q)+D_{\rm KL}(Q\Vert P)\ge0.}
$$

To verify it, $\log(dP/dQ)$ equals $-tL$ plus terms depending only on $S$, only on $b$, or neither. Subtract its expectation under $Q$ from its expectation under $P$. The one-sided terms cancel because the marginals agree. The remainder is $t(\mathbb E_Q L-\mathbb E_P L)$. Each exchanged program has law $Q$ and each original has law $P$. This argument applies to any parameter split by taking the first block in place of $S$.

This also explains exactly what the complete state retains under the posterior. The conditional law of $b$ given $a$ depends on $a$ only through $S(a)$. Thus $I(a;b)=I(S;b)$. All statistical dependence between the two parameter blocks passes through the complete table.

### Law 3. The odds have the same slope everywhere

Write $R$ for the joint distribution of the two independent programs. Let $T$ exchange one block, so applying $T$ twice restores the original pair. Prior weights and normalizing constants cancel between the two orientations. For a pair $z$,

$$
\frac{dR}{d(T_*R)}(z)=e^{tW(z)} .
$$

$T_*R$ means the distribution after exchanging. Pairing each outcome with its reverse gives, for $x>0$,

$$
\boxed{\Pr(W>0\mid |W|=x)=\frac{1}{1+e^{-tx}}.}
$$

For continuous costs this is a conditional probability for almost every magnitude. With ties worth zero, the expected sign is $\mathbb E[\tanh(t|W|/2)]$. Here $\tanh(u)=(e^{2u}-1)/(e^{2u}+1)$. Average this nonlinear prediction over the measured magnitudes. Plugging the average magnitude into it would generally give a different result.

One temperature must work for every valid exchange under the same posterior. The odds law only needs invariance of the two-program prior under that exchange. With a correlated prior, the log odds also contain the log ratio of the two prior weights. Choosing exchanges based on which direction improved loss would invalidate the test.

## 4. A temperature-free geometry of organization

Number the blocks from 1 to $n$ and assume a product prior across them. Use $T_A$ to exchange the blocks in a subset $A$. Denote the resulting cost by $W_A$ and the **exchange score** by

$$
d(A)=\Pr(W_A>0)-\Pr(W_A<0).
$$

For example, a score of 0.4 with no ties means 70% of exchanges hurt and 30% help. The score is a probability difference. A high score could come from many tiny effects.

**Law 4.** For every pair of subsets,

$$
0\le d(A)\le 1,\quad d(A)=d(A^c),\qquad
\boxed{|d(A)-d(B)|\le d(A\triangle B)\le d(A)+d(B).}
$$

$A^c$ is the complement. The symmetric difference $A\triangle B$ keeps the blocks that occur exactly once. In particular, when moving a cut by one layer, the change in its score can be no larger than the score for exchanging that layer alone. This gives a constraint on depth profiles without predicting a privileged layer.

**Proof.** Use densities of $R$ and $T_{A*}R$ relative to the joint prior on the replicas. By the odds law, the sign of the density difference is exactly the sign of the cost. The score therefore equals the total variation distance, half the integrated absolute difference between the two densities. Indeed the sign reverses under exchange, so integrating the sign against the difference gives twice its expectation under $R$. Total variation obeys the triangle inequality and is unchanged by applying the same invertible exchange to both distributions. Use $T_A T_B=T_{A\triangle B}$ to obtain both bounds. Exchanging every block simply relabels the replicas.

### A stronger simultaneous constraint on all the scores

The swap choices themselves form a binary interaction algebra. A mode labeled by a set $B$ takes the value $\chi_B(A)=(-1)^{|A\cap B|}$, which records the parity of the number of swapped blocks inside $B$. The full set of scores must admit the representation

$$
\boxed{1-d(A)=\sum_{B:\,|B|\ {\rm even}} p_B\chi_B(A),
\qquad p_B\ge0,\quad\sum_Bp_B=1.}
$$

This is an observable test. The coefficients are the Walsh transform $p_B=2^{-n}\sum_A(1-d(A))\chi_B(A)$. A reliably negative coefficient rejects this posterior model. The constraint survives averaging over random choices of blocks independent of the networks. The $p_B$ summarize how exchanges overlap in their effects on posterior probability. They are distinct from the coefficients $J_{ij}$ of the original loss.

**Proof.** Let $r$ be the density of $R$ relative to the joint prior. One minus total variation is the integral of $\min(r,r\circ T_A)$. Write $f_h=1_{\{r\ge h\}}$ for the indicator of a density level set at height $h$. The minimum is the integral over $h\ge0$ of $f_h(f_h\circ T_A)$. With the prior inner product, each exchange is a self-adjoint isometry. These commuting involutions have orthogonal projections

$$
P_B f=2^{-n}\sum_A\chi_B(A)(f\circ T_A)
$$

onto their joint sign modes. Orthogonality follows by summing the binary characters. Thus $\langle f_h,f_h\circ T_A\rangle=\sum_B\chi_B(A)\|P_B f_h\|^2$. Integrating yields $p_B=\int_0^\infty\|P_B f_h\|^2\,dh\ge0$. At the empty swap $1-d=1$. The full swap fixes $f_h$, so only even modes survive.

These restrictions can fail for an arbitrary optimizer, even one that always finds a global minimum. For a counterexample take three binary parameters and an ensemble equally split between 000 and 111. Give loss one to 001 and 110 and loss zero elsewhere. Swapping either of the first two bits alone always ties. Swapping both costs something whenever the two draws differ. The three scores are $0,0,1/2$, violating the triangle inequality. Mere optimality cannot prove Law 4.

## 5. A second structural test from functions with many implementations

There is an important limit on any universal claim. The distribution of outputs cannot uniquely determine internal coordinates. A hidden unit can be renamed, and many networks allow a continuous rescaling with no change to the output. For arbitrary priors, even programs with identical output functions can have radically different relative probabilities. We can still make an exact statement when the prior specifies how to weight those alternatives.

**Law 5.** Suppose a channel allows multiplying all incoming parameters by $e^s$ and all outgoing weights by $e^{-s}$ without changing the function. This includes ordinary rectified linear units, since $\max(0,e^s x)=e^s\max(0,x)$. Count incoming biases among the incoming parameters. Count shared convolution weights only once. An uncompensated skip path can break the symmetry.

Assume independent centered Gaussian priors with variances $\sigma_e^2$ on the affected parameters $w_e$. Let $U$ be the sum of $w_e^2/\sigma_e^2$ over the $m$ incoming parameters and $V$ the same sum over the $n$ outgoing ones. The expected values under the prior are $m,n$. Define the imbalance $D=(U-m)-(V-n)$. Under the posterior for **any output-dependent loss and any temperature**,

$$
\boxed{\mathbb E D=0,\qquad \mathbb E D^2=2\mathbb E(U+V).}
$$

The mean excess over the prior is conserved across the channel. The second identity fixes the size of fluctuations as well. The quantities measure allocation of weight magnitude relative to the prior. They are not measures of label information.

**Proof.** In the partition integral change variables by the function-preserving rescaling. The likelihood is fixed. The volume element contributes $e^{s(m-n)}$. The ratio of Gaussian prior densities contributes
$\exp(-[(e^{2s}-1)U+(e^{-2s}-1)V]/2)$. The posterior mean of the product is one for every $s$. Differentiating once and twice at zero gives the two laws. A bounded likelihood suffices for differentiation here. No derivative through the activation function is required. This is the prior volume of implementations in [Part 6](../blogposts/mbl6.md) applied along an exact symmetry.

## 6. Ordinary benchmarks

I used all ten classes of [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), with its original 3,823 training examples and 1,797 test examples from different writers. On [UCI Abalone](https://archive.ics.uci.edu/dataset/1/abalone), I predicted the original ring count from the recorded measurements using a fixed random split of 3,341 training and 836 test examples. The targets were unchanged apart from standardizing the regression response in training units. The losses were cross-entropy and half mean squared error, respectively.

For each of six settings I trained 128 independent networks for 20 epochs. I paired adjacent runs, giving 64 independent pairs per setting. There was no task-specific branch, representation loss, temperature penalty or example selection. I used the test split only for accuracy or regression error. All exchanges were rescored on the entire training set, because that is where the proposed posterior is defined.

- **Whole layers.** I tried every split of the four parameter layers, seven up to complement. Three are ordinary sequential cuts.
- **Single connections and their combinations.** For each pair I sampled one scalar weight from each layer and exchanged all 15 nonempty subsets of those four weights. I repeated this 24 times per pair. The unchanged remainder is an implicit fifth block. Complementary exchanges have identical costs, so these 16 values including the empty swap determine the entire sign spectrum. Averages use network pairs as independent units. Many measurements on one pair do not create many independent networks.
- **Prediction across exchanges.** I chose one $t$ per setting using only the first 32 pairs and only single connections. I equated their mean sign to the predicted mean $\tanh(t|W|/2)$. On the other 32 pairs I predicted signs from magnitudes for the 11 combinations of two or more weights. The prediction uses no signs from the test pairs. It is a conditional prediction, so it does require running the exchanged models to measure the magnitude.

### Results

![Single-connection exchange scores by layer, and held-out combined exchange scores](../experiments/exchange_laws/results/exchange.png)

*Left, scores averaged over the first experiment. Right, predictions from one temperature per setting and observed scores on separate pairs. A higher score means the original matching wins more frequently.*

| Model and training method | Test accuracy or error | Fitted $t$ | Combined score predicted | Observed | Difference ± standard error |
|---|---:|---:|---:|---:|---:|
| Digits, dense ReLU, Adam | 96.57% | 27,767 | 0.728 | 0.619 | −0.110 ± 0.062 |
| Digits, dense ReLU, momentum SGD | 96.32% | 61,292 | 0.813 | 0.694 | −0.119 ± 0.036 |
| Digits, convolutional, Adam | 95.42% | 1,475 | 0.895 | 0.901 | +0.005 ± 0.015 |
| Digits, residual, Adam | 96.52% | 29,715 | 0.748 | 0.634 | −0.114 ± 0.076 |
| Abalone, dense ReLU, Adam | 2.111 rings | 972 | 0.842 | 0.810 | −0.032 ± 0.030 |
| Abalone, dense tanh, Adam | 2.063 rings | 372 | 0.618 | 0.617 | −0.0003 ± 0.042 |

Regression errors are root mean squared errors in the original units. The standard errors use variation between pairs and propagate uncertainty from the independent temperature fit. Temperatures depend on the units of the loss. A good match of mean scores can hide a poor fit within a range of costs.

**The exact posterior control.** I also fit Bayesian linear regression on the same Abalone split. Independent standard Gaussian coefficient priors and unit noise variance on the standardized target give a known posterior with $t=3{,}341$. From 8,192 independent posterior pairs the single-weight fit recovered $3{,}344$. The combined score forecast was 0.9708 and the observed score 0.9681. An independent analytic calculation predicted the seven mean block costs within 2.31 Monte Carlo standard errors. This checks the procedure where the posterior is known. Those draws are separate from the neural training runs.

**The temperature-free checks.** Across the original six settings all 90 local mean costs and sign scores were positive. All 90 nonconstant spectral coefficients were positive too. The smallest was 0.00285. One coefficient in the replication was slightly negative, −0.00057 with standard error 0.00181. There is no clear violation of the spectrum condition here. The whole-layer score saturated at one, so its inequalities were weak tests. In contrast, 23,595 of 138,240 original local exchanges actually improved combined loss.

### A fresh test of the biggest discrepancy

After inspecting the first run I focused on exchanges of multiple weights with $t_{\rm fit}|W|\ge4$. I froze the fitted temperatures and threshold and trained **another 128 networks per setting** from new seeds. If the fitted odds law holds, the conditional probability an exchange helps is $1/(1+\exp(t_{\rm fit}|W|))$, at most 1.80% in this range. Averaging over actual magnitudes gives the smaller forecasts below.

| Setting | Exchanges that helped / large exchanges | Predicted help rate | Observed help rate, 95% interval |
|---|---:|---:|---:|
| Digits, dense Adam | 540 / 7,273 | 0.194% | 7.42% [4.63, 10.56] |
| Digits, dense momentum SGD | 451 / 9,822 | 0.135% | 4.59% [2.58, 7.05] |
| Digits, convolutional | 47 / 12,913 | 0.069% | 0.36% [0.14, 0.64] |
| Digits, residual | 695 / 8,068 | 0.186% | 8.61% [5.13, 12.47] |
| Abalone, ReLU | 76 / 11,018 | 0.100% | 0.69% [0.31, 1.13] |
| Abalone, tanh | 2 / 5,596 | 0.194% | 0.036% [0.00, 0.11] |

Intervals resample 64 model pairs 10,000 times within each setting. They condition on the already fitted rule and fixed datasets. With two observed events the last interval is particularly fragile. This test rejects the usefulness of the frozen prediction in several settings. It does not exhaust every possible prior or temperature.

![Observed and forecast improvement rates in the replication, alongside the channel balance check](../experiments/exchange_laws/results/replication.png)

*Right, each dot is one eligible hidden layer in the first experiment. The horizontal axis is logarithmic. Law 5 predicts a ratio of one for every dot. Only the intermediate channel inside the residual block has the isolated rescaling symmetry used here.*

**Channel balance.** I used the Gaussian initialization law as the proposed weight prior. I divided the average squared imbalance by twice the average of $U+V$. Before training, the 13 layer estimates ranged from 0.948 to 1.033. After training they ranged from 0.818 to 13.708. In the second convolutional layer the mean imbalance was −83.65 with standard error 1.27, and the ratio was 13.71 ± 0.39. The mean should be zero. Temperature adjustment cannot fix this identity for the specified prior.

### What survives without the posterior approximation?

At all three sequential cuts in each of the six settings, the original matching won **128 out of 128 times** across the two sets of runs. We can apply Law 1 without fitting anything. For each of the 18 success probabilities, the one-sided binomial lower limit for 128 wins is $(0.05/18)^{1/128}=0.9551$. The division by 18 makes these simultaneous 95% bounds by the union bound. Counting ties as half can only increase this probability. Thus, on these fixed tasks, each tested activation table shares **at least 0.367 bits** with its suffix across runs at this confidence level. This counts all learned coordination, including conventions for ordering neurons. It makes no claim about semantic bits or about an individual example.

A second observation was less robust. The single-connection score was lowest immediately before the output in each of the six four-layer settings. I checked that observation in a separate depth sweep, using 96 new networks for each row and depth below. Layer numbers start at one and include the final linear layer.

| Network | Lowest score at depth 3 | Depth 5 | Depth 7 |
|---|---:|---:|---:|
| Digits, ReLU | Layer 2 | Layer 3 | Layer 6 |
| Abalone, ReLU | Layer 2 | Layer 4 | Layer 6 |
| Abalone, tanh | Layer 2 | Layer 3 | Layer 4 |

The penultimate layer had the smallest measured value in six of nine cases. Some gaps were tiny. At depth five on digits, layers three and four scored 0.257 and 0.260. At depth seven on Abalone with tanh, the middle layer scored 0.036 against the penultimate layer's 0.123, a paired difference of −0.087 ± 0.041. These exploratory rankings do not establish a universal depth ordering. The theory constrains combinations of cuts while leaving room for their positions to vary.

## 7. Scope of the result

The most transferable result is a way to **measure coordination at any cut**. The four losses cancel all terms confined to one side. Any training procedure admits the information lower bound. For a Gibbs posterior the same experiment has a free-energy interpretation, a sign spectrum and a quantitative odds law. On these data the coarse constraints survived, while quantitative consequences of treating ordinary training as posterior sampling failed.

[MBL.Exchange](../MBL/Exchange.lean) proves the finite prior-preserving probability ratio, mean cost as KL on the two-copy space, the sign score as total variation, and the triangle inequality. For the KL on two copies, $D_{\rm KL}(R\Vert T_*R)=t\,\mathbb E W$, twice the symmetrized one-copy expression in Law 2. The information lower bound, reduction to a table, full spectrum and continuous rescaling argument are mathematical derivations in this note. See the [reproduction guide](../experiments/exchange_laws/README.md) for methods, tests and per-pair measurements.
