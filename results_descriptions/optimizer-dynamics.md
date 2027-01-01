# How does training build a structure?

**Put the optimizer on the program side of the interaction algebra.** A program now has weights, memory and a step number. An update changes that program. We can ask which data interactions become easier to read after one update, and average the answer over the possible batches *at this program*. This gives a meaning to what training “wants” without assuming anything about the distribution of final weights.

The central result is a **selection rule for new features**. Suppose a pattern in the error is invisible to every linear combination of the current inputs and hidden neurons. Changing the final linear weights alone cannot address that pattern. An earlier weight can address it through a product of what arrives at the weight and how the rest of the network responds. Only the part of the response that varies across inputs can help. The rule has an exact finite-step version, even across activation changes.

Once those products are known, we can calculate how the error patterns cooperate or compete for the same weights. With momentum or Adam a feature can grow even while the current batch pushes against it. There is a measurable contribution from older patterns, evaluated against the **current** products.

## What this predicted in real training

I trained 168 small networks on two existing classification and regression problems. I used the original labels. The optimizer saw only ordinary minibatch loss. I measured two kinds of structure.

* **New directions in the output.** Remove everything linearly readable from the old inputs and hidden states from the downhill error signal. Did the actual output move towards what remained?
* **The value of combining neurons.** At each hidden layer fit a simple linear reader of the labels. Fit a second reader that can also multiply pairs of neurons in that layer. Call the improvement from allowing products $G$. Did $G$ grow or shrink, and in which layer did it increase most? If all three changes are negative, the largest is the smallest loss.

The harder test withheld the upcoming batches. Across 96 fresh runs, the theory picked the layer with the largest change in $G$ **72.5%** of the time one step ahead. Using just the full training gradient gave **49.2%**. The best single layer chosen in hindsight gave **38.2%**. The advantage over the gradient narrowed to **1.7 percentage points** by step 32. The predicted sizes were already poor at step 8.

![Forecasting the direction and location of changes in the value of products at three horizons](../experiments/optimizer_dynamics/results/forecast.png)

The bars show 95% bootstrap intervals over training replicas on these fixed tasks. Each green point uses the current weights and optimizer memory. Orange uses the same interaction products and readers with a plain full-data gradient step. Grey chooses the most frequent sign or layer after seeing all outcomes at that horizon.

There was also a qualitative difference between tasks. The last hidden layer made the largest linear gain in each of the 12 setting-by-optimizer averages. The extra benefit from products in that layer **rose on average for digit recognition and fell for ring-count prediction**. The algebra gives a conditional rule for this competition. It leaves the direction open until we supply the state and the data.

[Experiment code and reproduction guide](../experiments/optimizer_dynamics/README.md) · [Finite Lean proofs](../MBL/Optimizer.lean) · [Numerical results](#what-the-tests-found)

## 1. Give the program a training clock

In the [interaction algebra](../blogposts/interaction_algebra.md), an atom is a coordinate of a system. An observable is a real function on that system. A data mode $\Psi_\kappa(x)$ is one basis function of the input $x$. A program mode $\Phi_\alpha(z)$ is one basis function of the program $z$. An interaction can involve several atoms. For a finite system the joint observable $f$ has the expansion

$$
f(x,z)=\sum_{\kappa,\alpha}\widehat f_{\kappa\alpha}
       \Psi_\kappa(x)\Phi_\alpha(z).
$$

Use $z=(v,m,k)$, with trainable parameters $v$, saved optimizer state $m$ and clock $k$. Add any other persistent state, such as a running average in the model, if it affects the computation. The forward computation has its own layer clock $\tau$. An optimizer step changes which program runs at every $\tau$.

For a fixed batch $B$ and any other fixed randomness, the update is a map $U_B$ from old programs to new ones. The draft's pullback is exactly the operation we need,

$$
K_B f(x,z)=f(x,U_B z),\qquad \Delta_B f=K_B f-f.
$$

The pullback tells us the new value as a function of the old state. Its dual pushes a distribution of programs forward. [Part 6](../blogposts/mbl6.md) weights programs using an energy and a prior. Here the law after $k$ updates is obtained by successively pushing the initialization law through the updates and averaging over the draws. No temperature, stationarity or posterior sampling assumption enters the calculation.

The update can be written directly on the draft's interaction matrix. Take a fixed orthonormal program basis with reference law $\mu_0$, including memory and the clock in the program sites. For each fixed draw form the matrix

$$
T_B(\alpha,\beta)=\mathbb E_{z\sim\mu_0}
 [\Phi_\alpha(U_B z)\Phi_\beta(z)].
$$

Row $\alpha$ expands one updated program observable in the old basis. Substituting the expansion in $f$ gives

$$
\boxed{\widehat{K_B f}=\widehat f\,T_B.}
$$

The same right multiplication applies to every neuron and every readout at every forward clock. A genuinely finite implementation can include a bounded clock and a rule at the last time. For real parameters the function-level pullback still holds without a finite matrix. The experiments calculate the changes along a sampled program path and never enumerate program space.

**Two exact consequences.**

1. For a probe input $x$ held separate from the training batch, the update acts only on the program index. In a fixed data basis, the coefficient function $f_\kappa(z)$ becomes $f_\kappa(U_B z)$. The column space of $\widehat f T_B$ is contained in that of $\widehat f$. Thus the dimension of the data span across the whole program class cannot grow under this pullback. A mode absent for *every* program in a class closed under the update stays absent. A mode absent at just the present program can appear immediately.
2. Each fixed update preserves products. Writing $\Delta$ for $\Delta_B$ gives
   $$\Delta(fg)=f\Delta g+g\Delta f+\Delta f\,\Delta g.$$
   Under random batches write $\overline K f=\mathbb E_B K_B f$, conditional on the current program. Then
   $$\overline K(fg)=(\overline K f)(\overline K g)+\operatorname{Cov}_B(\Delta_B f,\Delta_B g).$$
   The covariance is the mean product of the deviations from the two mean changes, at each input. Two neurons with zero mean change can still change their *mean product* when the same batch moves them together. This term would be lost by multiplying only the average updates.

In the algebra all these products use the same multiplication tensor. For an orthonormal data basis under reference law $\nu$, let $D_{pqj}=\mathbb E_\nu[\Psi_p\Psi_q\Psi_j]$. Then $\widehat{fg}_j=\sum_{p,q}D_{pqj}\widehat f_p\widehat g_q$. I write this coefficient product as $\star$. The product rule above applies to a feature, its square, two neurons at a cut, or a product of optimizer fields.

### How far can a dependence spread?

There is a simple program-side constraint. Suppose a minibatch loss is a sum of terms $L_C$, each reading only the parameter sites in $C$. At each site group the parameter and its local optimizer memory. Suppose an updated site reads its old state and its own loss derivative. This includes the coordinatewise versions of the three optimizers below. Hold the batch, clock and hyperparameters fixed.

If an observable reads sites $A$, its one-step pullback reads at most

$$
A\ \cup\ \bigcup_{C\,:\,C\cap A\ne\varnothing} C .
$$

**Proof.** A term missing site $i$ contributes zero to its derivative. Thus each updated site $i$ in $A$ can consult only itself and the loss terms touching $i$. Substitute these sites into the observable. Repeating the substitution gives one further neighborhood per step. Local finite differences obey the same argument. Global gradient clipping would add an extra shared dependence.

For smooth gradient flow there is a finer order statement. One infinitesimal change of a term $f_A$ is a sum of products $-(\partial_i f_A)(\partial_i L_C)$ with $i\in A\cap C$. Each product has support inside $A\cup C$. If every loss term uses at most $b\ge1$ sites, applying the change operator $n$ times to a sum of terms of order at most $p$ produces terms of order at most $p+n(b-1)$, by induction. A finite simultaneous step can multiply many such terms. The infinitesimal bound does not apply to that step. In a dense network a loss term may already touch every site. The next rules stay informative even in that case.

## 2. Which data interactions can move a parameter?

For the real-valued training calculations I use the local derivative version of [Part 2](../blogposts/mbl2.md) and [Part 5](../blogposts/mbl5.md). The finite product, pullback and subset identities need no smoothness. Derivative statements below assume differentiability at the current program. At a ReLU kink the implementation uses the selected derivative zero. A finite formula below covers actual crossings.

Let $f(x)$ be the vector of logits (scores before softmax) or the scalar regression prediction. For loss $\ell(f,y)$ on target $y$, write $r=-\partial_f\ell$ for the downhill signal. It is $y-f$ for half squared error and $y-\operatorname{softmax}(f)$ for cross-entropy with a one-hot class vector. On a table with law $P$ use

$$
\langle a,b\rangle_P=\mathbb E_P\sum_c a_c(x)b_c(x),
\qquad \|a\|_P^2=\langle a,a\rangle_P .
$$

The index $c$ runs over output coordinates. Labels can be part of the rows. Unless specified, $P$ is uniform over training rows. For scalar parameter $v_i$ let $J_i=\partial_{v_i}f$. Define the **field of a data signal** $a$ at that site by

$$
F_i(a)=\langle a,J_i\rangle_P.
$$

This is the signed pressure to change one parameter. The current batch field $F_{B,i}$ uses the same pairing on batch rows with signal $r$. By the chain rule $F_{B,i}=-\partial_{v_i}L_B$ for the mean batch loss $L_B$.

Take a use of a weight from a source $h$ into a preactivation $u$, the quantity just before a nonlinearity. Let $s_c=\partial f_c/\partial u$ be the downstream sensitivity, including the nonlinearity at that site. Then $J_{i,c}=h s_c$. A bias has $h=1$. A shared weight adds the contributions of all its uses. Thus the exact contribution of this use to the field is

$$
\boxed{
 F_i(a)=
 \sum_{c,p,q,j}
 \widehat h_p\,\widehat{s_c}_q\,D_{pqj}\,
 \mathbb E_P[a_c\Psi_j]
}
$$

for a single use. **Proof.** Expand $h$ and $s_c$ in the reference basis, multiply with $\star$ and take the measured pairing. The last factor is the Part 5 residual moment. It need not equal the reference coefficient of $a_c$. If $a_c$ is an input function with coefficient vector $\widehat a_c$, the moments are $M\widehat a_c$ with $M_{jk}=\mathbb E_P[\Psi_j\Psi_k]$. This distinction matters for correlated data.

The field can vanish because the product cannot reach the required mode, because that mode has zero measured moment, or because contributions cancel. In the draft's data filtration, if the incoming feature involves at most $p$ input atoms per term and the sensitivity at most $q$, this use can respond only through moments of order at most $p+q$. This follows by taking unions of supports in each product. Lower-order moments can still contain information about a high-order target under a correlated $P$.

For example, take a sensitivity with a constant part and one varying part. The constant part simply reuses the source feature. The varying part can put weight on a pattern involving atoms from both the source and the downstream computation. In a ReLU network this can happen just because the neuron passes the source on one set of inputs and suppresses it on another. Section 3 makes that distinction precise for the whole network.

The experiments do the multiplication in the table of function values. Pointwise multiplication there and $\star$ in basis coordinates are the same operation. This avoids estimating an enormous tensor or declaring the input pixels independent.

## 3. What can become newly readable?

On the training table form the old space $R$ spanned by the constant, the inputs and **all** current hidden coordinates. Use it separately for each output. This is the degree-one readout space $\mathcal R_{\tau,1}$ of the combined old states. Write $\Pi$ for least-squares projection onto $R$ and $Q=I-\Pi$ for removal of that part. Let $N=Qr$. A linear reader of any combination of the old states has zero pairing with $N$.

This is a stringent meaning of “new”. A nonlinear function of an input can be new in this sense even though it contains no new source of information. If the old states already span the entire table, $Q=0$ and the test has no power. For classification $N$ concerns the training error in logits, which includes the current probabilities. Section 5 measures readability of the labels themselves.

### Exact rule for a finite step

Consider any number of affine layers interleaved with scalar nonlinearities and a final affine output. A fixed linear skip can be included in the affine map. Write $h^0=x$, $u^\ell=W^\ell h^{\ell-1}+b^\ell$, $h^\ell=\sigma^\ell(u^\ell)$ and use the identity for the final $\sigma$. Superscript $\ell$ indexes layers. Let $d$ be any parameter change, superscript $+$ the new program and $\Delta$ the new value minus the old value. For each unit take its secant slope

$$
\bar g^\ell_j(x)=
\frac{\sigma^\ell_j(u^{\ell,+}_j)-\sigma^\ell_j(u^\ell_j)}
     {u^{\ell,+}_j-u^\ell_j}.
$$

When the denominator is zero choose any finite slope, since it multiplies zero. Use $\odot$ for pointwise multiplication. Subtraction of the two computations gives

$$
\Delta h^\ell=\bar g^\ell\odot
\left(W^{\ell,+}\Delta h^{\ell-1}
       +dW^\ell h^{\ell-1}+db^\ell\right).
$$

Unroll this equation starting with $\Delta h^0=0$. For each parameter use $i$, call its old source $h_i$ and let $\bar s_i$ be the vector obtained by propagating a unit change at its preactivation through the secant slopes and **updated** downstream matrices. The result is the exact identity $\Delta f=\sum_i d_i h_i\bar s_i$, with repeated uses receiving the same $d_i$. Thus for any constant vectors $c_i$,

$$
\boxed{Q\Delta f=\sum_i d_i Q\big[h_i(\bar s_i-c_i)\big].}
$$

**Proof.** Every $h_i c_i$ is in the old space, so projection removes it. In particular an output weight has constant suffix and contributes zero directly. A changed output matrix can still combine with an earlier change through $\bar s_i$. Secants use the proposed endpoint. They give an exact decomposition, which is different from a forecast using only old sensitivities.

Choosing $c_i=\mathbb E_P\bar s_i$ and using the triangle inequality gives a speed limit,

$$
\|Q\Delta f\|_P\le
\sum_i |d_i|\,\|h_i\|_\infty
\sqrt{\mathbb E_P\|\bar s_i-\mathbb E_P\bar s_i\|_2^2}.
$$

Here $\|h_i\|_\infty$ is the largest absolute source value on the table. In particular, constant downstream responses everywhere forbid any new linear direction regardless of the step size. A varying response only makes one possible. The product might still lie in $R$ or cancel.

The **first-order** version uses the old matrices and local derivatives in place of updated matrices and secants. Let $\delta$ denote the part linear in $d$. Then $\delta f=\sum_i d_i J_i$. The possible first-order changes outside $R$ span exactly $\operatorname{span}\{QJ_i\}$ when coordinates can move freely, grouping shared uses first. Any error pattern orthogonal to those products is invisible to every first-order parameter move. A finite move can still reach it.

A useful check on the interpretation is to add the new output to the old dictionary of readable functions. Write $a=\langle N,\Delta f\rangle_P$. A reader allowed just one extra scalar coefficient on $Q\Delta f$ reduces the squared residual of $r$ by $a^2/\|Q\Delta f\|_P^2$ when the denominator is nonzero. This follows by minimizing $\|N-tQ\Delta f\|_P^2$ over $t$. The sign of $a$ says whether training used that direction beneficially. This argument keeps the old dictionary available. A new layer observed alone can also lose old features.

### Combining changes in different parts of the program

There is another exact decomposition that makes no architectural assumption. Choose a partition into parameter blocks. Let $d_T$ apply just the changes in a subset $T$. For an observable $f$, [Part 1](../blogposts/mbl1.md) gives the anchored coefficient

$$
I_S=\sum_{T\subseteq S}(-1)^{|S|-|T|} f(v+d_T),
\qquad \Delta f=\sum_{S\ne\varnothing}I_S .
$$

Indeed each partial evaluation cancels in the sum over all supersets except the full evaluation. The empty coefficient is the old value. The two-block term is what neither individual change accounts for, including cancellations. This is order in **changed program blocks**. Degree in **hidden readout variables** and order in **input atoms** are different quantities. None of these block terms are assumed orthogonal.

## 4. What does the optimizer favor?

Write the proposed step at site $i$ as

$$
d_i=\rho_i(F_{B,i}+m_i),\qquad \rho_i\ge0 .
$$

Here $m_i$ is the part of optimizer memory in the units of a downhill field and $\rho_i$ includes the learning rate $\eta$. The following formulas are for the unregularized implementations in the experiments. Products, squares and divisions of arrays act coordinatewise.

* **Stochastic gradient descent (SGD)** has $\rho=\eta$ and $m=0$.
* **Momentum** saves the signed velocity $p$. For $\mu$ between zero and one, $p^+=\mu p+F_B$, $m=\mu p$ and $\rho=\eta$.
* **Adam** saves the signed first moment $p$ and the second moment $v_2$. Let $\beta_1,\beta_2$ denote their decay factors, $\epsilon>0$ the denominator offset, and $k$ the number of the step about to be taken, starting at 1. Then

$$
\begin{aligned}
p^+ &= \beta_1p+(1-\beta_1)F_B, &
v_2^+ &= \beta_2 v_2+(1-\beta_2)F_B^2,\\
m &= \frac{\beta_1}{1-\beta_1}p, &
\rho &= \frac{\eta(1-\beta_1)}
{(1-\beta_1^k)(\sqrt{v_2^+/(1-\beta_2^k)}+\epsilon)} .
\end{aligned}
$$

The Adam square already combines data patterns. If $F_B=u+w$, the square includes $2uw$. Removing a pattern and recomputing Adam changes the scale as well as the signed field. The following decomposition holds the realized scale fixed.

### Cooperation, cancellation and memory

Take any two output patterns $a,b$. Their first-order coupling at the current program is

$$
C(a,b)=\sum_i \rho_i F_i(a)F_i(b).
$$

This is the progress along $a$ that the field of $b$ alone would produce with that scaling. The product rule in Section 2 supplies both fields. The coupling is symmetric at one time and fixed scale. It has nonnegative self-coupling and satisfies $|C(a,b)|^2\le C(a,a)C(b,b)$ by Cauchy–Schwarz on the vectors with entries $\sqrt{\rho_i}F_i$. Even orthogonal data patterns can help or obstruct one another if their **parameter fields** overlap.

For the inaccessible error $N$, set $U=F(N)$, $V=F(\Pi r)$ and $\xi=F_B-F(r)$, the discrepancy between the sampled and full fields. Since $r=N+\Pi r$,

$$
\boxed{
\langle N,\delta f\rangle_P =
\underbrace{\sum_i\rho_i U_i^2}_{\text{self}}
+\underbrace{\sum_i\rho_i U_i V_i}_{\text{already readable}}
+\underbrace{\sum_i\rho_i U_i\xi_i}_{\text{batch}}
+\underbrace{\sum_i\rho_i U_i m_i}_{\text{memory}} .
}
$$

This follows by substituting $d$ into $\sum_i U_i d_i$. It applies to any chosen splitting of the downhill signal. The special value of $N$ is that its field eliminates all constant downstream contributions. Under uniform batch draws conditional on the state, $\mathbb E_B \xi=0$. This drops the mean batch term for plain SGD and momentum. For Adam the scale is correlated with the draw, so the same simplification is unjustified.

**Two consequences with signs.** At the linearized level removing $\rho U$ from the proposed step costs exactly the nonnegative self term. Also, let $w=V+\xi+m$ and $\|u\|_\rho^2=\sum_i\rho_i u_i^2$. Going backwards requires $\|w\|_\rho>\|U\|_\rho$, since

$$
2\langle N,\delta f\rangle_P
=\|U+w\|_\rho^2+\|U\|_\rho^2-\|w\|_\rho^2 .
$$

For the actual step the discrepancy is $\langle N,\Delta f-\delta f\rangle_P$. Its magnitude is bounded by $\|N\|_P\|\Delta f-\delta f\|_P$. The linear sign survives whenever the predicted margin exceeds this bound. In particular, no unconditional finite-step monotonicity follows.

There is also a precise meaning to memory favoring an old structure. Index successive updates by $t$. With zero initial memory, the signed progress of a current pattern $a$ is

$$
\sum_{j=1}^{t}\gamma^{t-j}
\sum_i \rho_{t,i} F_{t,i}(a)F_{B_j,i}(r_j).
$$

Here $F_{B_j,i}(r_j)$ is evaluated at the **old program at step $j$**, and $F_{t,i}(a)$ at today's program. Expanding the first-moment recurrence proves the formula, with $\gamma=\mu$ for momentum and $\gamma=\beta_1$ for Adam using the scale above. This is a test of whether weights pushed by a past error still implement products useful today. A past error need not resemble the present error as a function of the input.

## 5. When do products of neurons become useful?

We can ask about any intermediate observable $A$, such as the coefficient of one data mode in a neuron, the product of two intermediate coordinates, or a score for a whole readout space. Its linear response is

$$
\delta A=\sum_i \partial_{v_i}A\,d_i .
$$

For a target at a cut, only the parameters upstream of the cut contribute directly. Downstream parameters still determine the field guiding those upstream updates. To get the response of a product at this cut, use $\delta(h_i h_j)=h_i\delta h_j+h_j\delta h_i$. The finite change includes the additional product $\Delta h_i\Delta h_j$ from Section 1.

### A measurable version of the readout filtration

At a given layer, $\mathcal R_{\tau,k}$ is the span of polynomials in its neurons of degree at most $k$. To compare two such spaces on real data, let $Y$ contain the centered labels and let $Z$ contain centered feature columns. Centering removes column means and allows a free intercept. Use the same table inner product as above. The experiment uses the held-out input and label table for this measurement.

For width $w$ the linear reader uses $h_i/\sqrt w$. The quadratic reader keeps those features and adds $h_i h_j/w$ for all ordered pairs, including squares. In code a single off-diagonal product times $\sqrt2$ represents the two identical ordered columns. Center each column after forming it. For each degree $k$ define the accessibility score

$$
A_k=1-\frac{\min_C \left(\|Y-ZC\|^2+\lambda\|C\|_F^2\right)}{\|Y\|^2},
\qquad G=A_2-A_1 .
$$

Here $C$ is a matrix of readout coefficients, $\|C\|_F^2$ sums its squared entries, and $\lambda=10^{-3}$ penalizes large coefficients. We assume nonconstant labels. Zero scores mean no improvement over the intercept. The quadratic reader can ignore its extra columns, so $0\le A_1\le A_2\le1$. A change in $G$ says whether allowing products helps more or less than it did before. A fall could come from a better linear reader or a worse quadratic reader. Check both $A_1$ and $A_2$ before interpreting it.

This regularized score depends on feature scaling and the penalty. It measures ease of reading on a fixed table. It is neither a count of independent modes nor the generalization accuracy of a separately trained reader. Both fitting and scoring the reader use that same table. Test labels are available to the observer computing the forecast and are never given to the training optimizer.

### Exact readout change and its forecast

Let $C$ minimize the old objective and $C^+$ minimize the new one. Write $Z^+=Z+\Delta Z$. The exact gain is

$$
\begin{aligned}
\|Y\|^2\Delta A_k
={}&2\langle Y-ZC,\Delta Z C\rangle-\|\Delta Z C\|^2\\
&+\|Z^+(C^+-C)\|^2+\lambda\|C^+-C\|_F^2 .
\end{aligned}
$$

**Proof.** First keep the old reader and expand its new squared error. This gives the first line. Refit at $Z^+$. The cross term between the optimal residual and a coefficient displacement cancels the penalty cross term by the normal equations $Z^{+\top}(Y-Z^+C^+)/n=\lambda C^+$ for $n$ rows. The remaining improvement is the second line. The positive penalty makes the minimizer unique and smooth in $Z$.

To first order only one term survives,

$$
\boxed{\delta A_k=
\frac{2\langle Y-ZC,\,\delta Z C\rangle}{\|Y\|^2},
\qquad \delta G=\delta A_2-\delta A_1 .}
$$

This calculation needs the old reader only. Propagate the optimizer displacement to the cut using old gates, apply the product rule to every monomial, center the changes and take the displayed pairing. The prediction for the winning layer is the largest $\delta G$ across cuts. Compare with the observed $\Delta G$ after refitting both readers at the new state.

## 6. Forecasting without the next batch

Define the exact conditional drift of an observable as $\mathbb E_B[\Delta_B A\mid z]$. This is the expected change at a particular training state. The experiment uses its linear approximation $\sum_i\partial_i A\,\mathbb E_B[d_i\mid z]$. For more than one step we deliberately keep the network, its loss fields on every row and the readout derivatives at the present state. We evolve optimizer memory on that fixed table. The actual network is trained normally.

This approximation has a small-step interpretation. At fixed horizon with finitely many batch paths and smooth, locally Lipschitz fields and readout derivatives, multiply the learning rate by $e$ while holding incoming memory fixed. The parameter changes are $O(e)$. The induced errors in the fields and, by induction, in the saved moments are $O(e)$ for that horizon. With a locally Lipschitz update direction the displacement error is $O(e^2)$, as is the readout Taylor remainder. This argument supplies no uniform control as the horizon grows or when gates switch. For Adam the denominator offset is essential and the constants can be large.

**A horizon law for momentum.** Let $H$ be the number of upcoming updates, $p$ the old signed velocity, $F=F(r)$ the full training field and $a_H=\sum_{s=1}^H\mu^s$. Taking the mean of the velocity recurrence and summing the steps gives the exact frozen-table mean displacement

$$
\bar d_H=\eta\left[a_H p+\frac{H-a_H}{1-\mu}F\right].
$$

Indeed at step $s$ the expected velocity is $\mu^s p+(1-\mu^s)F/(1-\mu)$. For SGD this reduces to $H\eta F$. For $0\le\mu<1$, $a_H/H$ is the decreasing average of the first $H$ powers of $\mu$. Thus $\bar d_H/(H\eta)$ moves monotonically along the segment between $p$ and $F/(1-\mu)$. Any fixed linearized score, including the difference in the gains of two layers, **can change sign at most once with horizon** apart from a tie. This follows because a linear function on a line segment is affine in the mixing weight. It applies to the frozen forecast. Repeated reversals in a real trajectory are entirely possible as the representation changes.

For Adam I averaged 32 independent sequences of prospective minibatches using a separate random generator. Each path updates both saved moments with the frozen fields and sums its proposed displacements. No prospective path sees a future training draw or updates a network. This numerical average estimates the adaptive mean, which cannot in general be obtained by inserting the mean gradient into Adam.

## 7. What the experiments do

I reused two benchmark loaders and their original targets from the [exchange-law experiments](../experiments/exchange_laws/datasets.py). Both datasets are from UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

* [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), Alpaydin and Kaynak, uses 64 image values, ten classes and the provided 3,823 training and 1,797 test examples. The loader uses the training pixel mean and standard deviation. Training minimizes cross-entropy.
* [Abalone](https://archive.ics.uci.edu/dataset/1/abalone), Nash and colleagues, uses seven continuous measurements and three indicators of the categorical attribute to predict ring count. A fixed permutation with seed 813 gives 3,341 training and 836 test examples. Inputs and ring counts use training means and standard deviations. Training minimizes half squared error. Final root mean squared error is in rings.

There are three hidden layers of width 32 with biases and an affine output. ReLU replaces negative values by zero. Tanh is the smooth hyperbolic tangent. The residual digit network adds the preceding hidden state to the second and third preactivations before ReLU. Weights and bias entries start as independent centered normal draws. Variance is $2/d$ for ReLU layers, $0.5/d$ for layers with skips and $1/d$ for tanh and the output, with $d$ the number of incoming non-bias features.

Each run has 512 steps. Each batch samples 128 distinct training rows uniformly, with independent draws across steps. Within a setting, the three optimizers use matched initial parameters and batch sequences. SGD and momentum use learning rate 0.03, momentum uses $\mu=0.9$. Adam uses learning rate 0.003, decays 0.9 and 0.999, and offset $10^{-8}$. There is no weight decay or reader-based training signal.

**Study A, current batch known.** [run.py](../experiments/optimizer_dynamics/run.py) trains eight replicas per optimizer on digits with ReLU and abalone with ReLU or tanh, giving 72 trajectories. At 12 updates per trajectory, starting after 0, 1, 3, 7, 15, 31, 63, 127, 191, 255, 383 and 511 completed steps, the code computes the product fields, optimizer displacement and forecasts. It then takes the actual PyTorch step using automatic differentiation and compares the outcomes. The 864 measured steps give 2,592 layer changes for each readout statistic. The calculation of $Q$ discards eigenvalues of the old feature Gram matrix at most $10^{-12}$ times the largest. The largest remaining absolute pairing of $N$ with an old coordinate was $7.2\times10^{-9}$.

**Study B, future batches hidden.** [windows.py](../experiments/optimizer_dynamics/windows.py) uses new random draws and adds the residual network. Four settings, three optimizers and eight replicas give 96 trajectories. Every 32 updates it predicts the next 1, 8 and 32 steps before drawing any of them. This gives 1,536 windows per horizon, each with three layer observations. The horizons share starting points. The gradient comparison discards first-moment memory and coordinate-dependent scaling while keeping the same old features, derivatives and full dataset. Its direction is identical to the SGD forecast. No calibration was fit to the outcomes.

Mean final task performance in Study B checks that these are learning runs.

| Setting and test metric | SGD | Momentum | Adam |
|---|---:|---:|---:|
| Digits, ReLU, accuracy | 93.43% | 95.44% | 95.85% |
| Digits, residual, accuracy | 93.27% | 95.58% | 95.76% |
| Abalone, ReLU, error in rings | 2.234 | 2.111 | 2.138 |
| Abalone, tanh, error in rings | 2.096 | 2.088 | 2.079 |

## What the tests found

### Predicting the value of combining neurons

The [window results](../experiments/optimizer_dynamics/results/horizons.csv) measure the sign of $\Delta G$ for each layer and the identity of the layer with the largest signed change. The last column is $\sum|\delta G-\Delta G|/\sum|\Delta G|$. A prediction of zero has error ratio 1.

| Steps ahead | Sign correct | Sign, gradient only | Winning layer correct | Layer, gradient only | Best fixed layer | Error ratio |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 82.1% | 63.8% | 72.5% | 49.2% | 38.2% | 0.32 |
| 8 | 73.9% | 70.7% | 61.7% | 58.7% | 41.1% | 1.78 |
| 32 | 65.0% | 63.8% | 49.4% | 47.7% | 46.1% | 8.27 |

The one-step improvement in layer choice came from modeling the optimizer. For momentum the score rose from 44.9% with the gradient alone to 78.1% with memory. For Adam it rose from 41.4% to 77.9% with memory and adaptive scaling. SGD gave 61.3% either way. On the new skip architecture, pooled across optimizers, the forecast picked the layer 77.6% of the time versus 52.6% with the gradient. The median absolute one-step change in $G$ was only 0.000109 on a zero-to-one scale.

[Paired bootstrap intervals](../experiments/optimizer_dynamics/results/intervals.csv) for the advantage over the gradient in layer choice were 21.3 to 25.3 percentage points at one step, 1.0 to 4.9 at eight and 0.6 to 2.8 at 32. I resampled the eight replica indices within each setting 5,000 times, retaining each replica's three optimizers, times and layers as a group. These are descriptive 95% percentile intervals for training randomness on the fixed tasks. They give no uncertainty estimate across new datasets or architectures.

The [momentum comparison](../experiments/optimizer_dynamics/results/switches.csv) isolates the effect of the horizon law. Of 1,536 layer forecasts, 360 changed sign between the one-step and eight-step predictions of $\Delta G$. In 236 of those cases the new direction was correct at step eight. Reusing the first-step direction throughout would have scored 65.9% overall at eight steps. Evolving the memory weights gave 73.2%.

The limit is substantial. At 32 steps the sign forecast for *linear* accessibility scored 74.3%. Simply predicting a rise scored 88.1%. Picking the layer with the greatest linear gain scored 57.0%, below the best fixed layer's 63.3%. For progress along $N$, always predicting positive already scored 93.8% at eight steps and 98.8% at 32, beating the corresponding forecasts of 91.8% and 92.1%. An accurate local direction does not supply a reliable long-run integration rule.

### What actually became easier to read?

Here are the [observed changes over all 512 steps](../experiments/optimizer_dynamics/results/profiles.csv), in percentage points of the reader score. Each row averages the three optimizers and eight replicas. Columns 1 through 3 go from the earliest to the latest hidden layer.

| Setting | Linear 1 | Linear 2 | Linear 3 | Product advantage 1 | Product advantage 2 | Product advantage 3 |
|---|---:|---:|---:|---:|---:|---:|
| Digits, ReLU | +15.43 | +28.27 | +39.27 | +3.29 | +3.61 | +3.22 |
| Digits, residual | +17.54 | +24.28 | +30.04 | +5.13 | +3.12 | +1.04 |
| Abalone, ReLU | +2.74 | +7.88 | +11.40 | −0.44 | −1.97 | −2.62 |
| Abalone, tanh | +3.49 | +9.37 | +12.72 | −0.81 | −1.49 | −1.59 |

For example, in the final tanh layer linear readability rose by 12.72 points and the additional benefit of products fell by 1.59. The quadratic reader therefore also improved, by about 11.13 points. In the ordinary digit network the final linear and quadratic readers improved by about 39.27 and 42.49 points respectively. The two tasks differ in the *relative* value of products. These are measured endpoints. The range of accurate forecasts is much shorter.

### What drove the measured steps?

In [Study A](../experiments/optimizer_dynamics/results/steps.csv), actual progress $\langle N,\Delta f\rangle_P$ was positive on 646 of 864 steps. The four-term rule got 815 directions right (94.3%), including 199 of 218 negative ones. On **123 steps** the full training loss fell while the output moved *against* the error invisible to old linear readers. Improvement of the total loss is insufficient evidence for building a particular missing structure.

The next comparison drops the first measured step of each trajectory, when memory is empty. Each optimizer has 264 remaining steps. To isolate first-moment memory I keep the realized coordinate scales, including Adam's second moment, and set $m=0$ in the comparison. The last column counts cases where the two forecasts disagree and the version with memory agrees with the actual sign.

| Optimizer | Sign with memory | Sign with first moment removed | Correct among reversals |
|---|---:|---:|---:|
| SGD | 97.0% | 97.0% | No reversals |
| Momentum | 92.4% | 73.9% | 62 of 75 |
| Adam | 95.5% | 76.9% | 55 of 61 |

When the current batch was known, the forecasts also got 98.0% of linear reader changes, 97.6% of quadratic reader changes and 97.6% of changes in the product advantage right in sign. The fractions actually increasing were 68.6%, 67.7% and 40.9%. Knowing the batch and using old derivatives makes this a local approximation test. Study B tests prediction before the draw.

### Interventions and exact checks

**Remove the inaccessible field.** I compared the actual trained endpoint with another endpoint made by subtracting $\rho U$ from its parameter displacement. I measured the difference in progress along $N$. The expected first-order difference is the self term. The finite difference had the predicted positive sign on 840 of 864 steps. All 24 failures were Adam steps. Among those failures the median norm of the removed component was **523 times** the norm of the actual update. Large opposing terms can cancel in the original Adam direction, and the fixed scaling can amplify the isolated term. This edit asks a local attribution question. Recomputing the optimizer on a different loss would be a different intervention.

As a follow-up diagnostic I multiplied both displacements by $10^{-4}$ and divided the measured effect by that factor. All 864 signs then agreed. This supports the local guarantee and illustrates the hazard of treating its individual terms as full-size interventions.

**Combine layer changes.** For each current-batch step the code evaluated all 16 subsets of the four proposed affine-layer changes on the held-out table. Median error as a fraction of the actual output-change norm was 3.24% for the derivative forecast, 1.92% for the sum of isolated finite layer effects and **0.47%** after adding every two-layer interaction. Including pairs improved that reconstruction on all 864 steps. The remaining three- and four-layer terms need not be small in other networks.

**Check identities separately.** The largest parameter discrepancy between the predicted and PyTorch steps was $2.23\times10^{-16}$ or less. The four signed terms summed to the direct field contraction within $4.45\times10^{-16}$. The largest absolute output error in the sample norm was below $1.4\times10^{-14}$ for secant transport and $3.2\times10^{-15}$ for all block orders. These checks concern arithmetic and implementation. They are separate from the successes and failures of forecasting.

## Scope of the proofs

[MBL.Optimizer](../MBL/Optimizer.lean) proves the finite product-change identity, the orbital pair contraction under arbitrary measured weights, the cancellation of constant suffixes, transport given a product expansion, the four-term split, the self-term inequality and the necessary condition for reversal. [MBL.Blog.Local](../MBL/Blog/Local.lean) already proves the subset expansion. The network recurrence, differential arguments, readout refit identity and momentum horizon law are mathematical derivations here. The [CPU tests](../experiments/optimizer_dynamics/test_dynamics.py) check those calculations numerically, including steps across ReLU gates. Lean does not certify the PyTorch execution or the empirical conclusions.

The selection rules depend on the specified atoms, cut and reader. The experiments cover small feedforward and skip networks on two tasks. They give evidence for forecasting *where and in which direction* structure changes over short intervals. They do not establish that deeper layers always simplify representations, that high-order features are universally harder to learn, or that a final organization can be predicted from initialization alone. The reliable procedure here is to recompute the interaction fields as training changes the program.
