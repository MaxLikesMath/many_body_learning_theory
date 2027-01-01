# Which interactions will a network make easy to read?

Suppose two networks give exactly the right answer on every example. In one of them a linear reader with small weights can recover the **sum** of two patterns. In the other it can recover their **difference** just as cheaply. Can we predict which organization we will get from the task?

I used the [interaction algebra](../blogposts/interaction_algebra.md) to say what a layer makes available, then [Part 6's free energy](../blogposts/mbl6.md) to weight the different ways a model can finish the computation. I tested the predictions on 240 training runs, two exactly summed small models, and sampling estimates of two larger Bayesian models.

A **program** here is one setting of all the weights. The **prior** gives its probability before seeing the answers. The **posterior** reweights programs according to how well they predict the answers. A **reader** is the part of the program that turns saved features into a prediction. Adam is the gradient-based optimizer I used to train networks separately from the Bayesian calculation.

**The short answer**

- **The posterior predicted the direction of the change.** I held the strength of each pattern fixed and changed how much their answers agreed. The last hidden layer shifted toward their sum in all 12 matched runs on four binary inputs and all 12 on handwritten digits. Both patterns remained highly readable throughout.
- **Treating an Adam endpoint as a posterior draw failed quantitatively.** On the binary task the posterior predicted a change of about 0.071 in a signed overlap score. Adam produced 0.226. The discrepancy also appeared on digits. There is no fitted temperature correction in these numbers.
- **A narrow connection made a sharper prediction possible.** When each of two branches could pass only one number, the theory predicted different mixtures for the two branches. On unseen writers, the largest error in the predicted mixture angle was 0.53° or less across 48 runs with a unique best direction. When two directions tied, the branches still agreed within each run, although different runs made different choices.

The measurements describe whole representations and how a model uses them. They do not identify a unique individual neuron. The digits are real images. The regression tasks are constructed so we know what structure to look for.

[Experiment code and reproduction guide](../experiments/representation_flow/README.md) · [Results and raw runs](../experiments/representation_flow/results/) · [Lean proofs](../MBL/CutResponse.lean)

## 1. Change the relationship between two patterns

Take four independent inputs $x_1,\ldots,x_4$, each equally likely to be $+1$ or $-1$. Let

$$
u=x_1x_2,\qquad v=x_3x_4.
$$

Each product reports whether a pair agrees. Each is a two-body interaction in the input algebra. In the digit experiment, $u$ reports whether the digit is even, and $v$ reports whether it is in $\{0,1,4,5\}$. A yes is $+1$ and a no is $-1$. The digit patterns are label contrasts on an empirical sample. I do not assign them a low order in pixel space.

In both cases the patterns have zero mean, mean square one and mean product zero. I ask for two outputs

$$
y_1=u+c\,v,\qquad y_2=\sqrt{1-c^2}\,v,\qquad -1\le c\le 1.
$$

Think of $c$ as the **coupling** that I control. At zero the network answers two separate questions. At $+0.8$ the first answer uses a lot of the sum, and at $-0.8$ it uses a lot of the difference. The coefficients of $u$ across the two answers are $(1,0)$. Those of $v$ are $(c,\sqrt{1-c^2})$. Each vector has length one and their dot product is $c$. The total mean squared target is always two. For every coupling tested the two answers together determine both patterns exactly.

I tried $c=-0.8,-0.35,0,0.35,0.8$. An ordinary multilayer network received the four raw signs or the 64 pixel values. It received neither the products nor the digit labels as inputs.

## 2. Which representation does the posterior reward?

A **cut** is a place where we stop the model and save everything required to continue. The **prefix** is the computation up to that point. The **suffix** is the rest. A table $S$ contains one row of the saved state for each of the $m$ examples. If a skip connection crosses the cut, its contents belong in the table. An **observable** or **probe** is a function of the state or the table that we can measure. Here, information flow means which input patterns become available to particular readers as we move the cut.

### A measurement built from the interaction algebra

Choose $d$ features of the state which the final reader can combine linearly. Write $H$ for the $m$ by $d$ table of their values. It can contain the neurons themselves, products of neurons or a specified set of more general state observables. Choosing all monomials up to degree $r$ gives the readout space $\mathcal R_{\tau,r}$ of the interaction algebra at layer $\tau$. The experiments in this section use the neurons themselves, without a constant column.

For two columns $f,g$ write $\langle f,g\rangle=f^\top g/m$ for their mean product. The superscript $\top$ transposes a matrix. Define

$$
K=\frac{HH^\top}{md},\qquad
A=K(K+\gamma I)^{-1},\qquad
C=\langle u,A v\rangle,
$$

where $\gamma>0$ controls the penalty for large readout weights and $I$ is the identity matrix. $K$ records how similarly the model represents pairs of inputs. $A f$ is the fitted output from a reader minimizing

$$
\langle f-Hw,f-Hw\rangle + d\gamma\, w^\top w
$$

over the weight vector $w$. This follows by solving the linear normal equations. Along a direction where $K$ has eigenvalue $k$, $A$ keeps the fraction $k/(k+\gamma)$. A direction outside the readout space gets zero. As the penalty approaches zero, $A$ approaches the orthogonal projection onto that space.

Here is why $C$ measures organization. A unit pattern $f$ has mean square one. Define its **accessibility** as $a(f)=\langle f,A f\rangle$. This is the reduction in the penalized objective relative to predicting zero. Then

$$
2C=a\!\left(\frac{u+v}{\sqrt2}\right)
    -a\!\left(\frac{u-v}{\sqrt2}\right).
$$

A positive $C$ favors the sum. A negative $C$ favors the difference. Its range is $[-1/2,1/2]$ because each accessibility is between zero and one. Measuring whether both patterns are in the span could miss the difference completely. The score is unchanged by a rotation or permutation of the feature coordinates. Rescaling a feature changes its readout cost, so the feature units and $\gamma$ must be fixed.

There is a direct link to the [state coefficients in Part 5](../blogposts/mbl5.md). Let $b_f=H^\top f/m$ list the overlap of each pulled-back state feature with $f$, and let $G=H^\top H/m$ be their matrix of mean products. The same normal equations give

$$
C=b_u^\top(G+d\gamma I)^{-1}b_v .
$$

On the full spin grid the entries of $b_u,b_v$ are exactly Walsh coefficients, the mean products of each feature with a chosen product of input signs. A pulled-back feature simply means evaluating a hidden measurement as a function of the original inputs. For example, the product of two features with terms $x_1x_2$ and $x_2x_3$ gets a contribution to $x_1x_3$ because $x_2^2=1$. In a general basis the interaction algebra's multiplication coefficients specify all such contributions.

On nonuniform data these overlaps use the actual sample law. In an orthonormal reference basis, a feature with coefficient vector $b$ has overlap $b^\top M\hat f$, where $M$ is the sample matrix of mean products of basis functions and $\hat f$ contains the reference coefficients of $f$. This is the [data-moment correction](structure-and-scale.md). The inverse in $C$ accounts for correlated features and the cost of reading them.

### Result 1. An exact posterior preference at the final cut

Assume any distribution over prefixes, including deep nonlinear networks. Independently draw the final weights $W$ with independent zero-mean Gaussian entries of variance $\alpha/d$, with $\alpha>0$. For a table $Y$ of $p$ output columns, give each program its prior weight times

$$
\exp\!\left[-\frac{t}{2m}\|Y-HW\|_F^2\right],
\qquad t=\beta m,\qquad \gamma=\frac{1}{t\alpha}.
$$

Here $\|\,\cdot\,\|_F^2$ sums the squares of all entries, $\beta$ is inverse temperature and $t>0$ is the total weight on the average loss. This is also ordinary Bayesian regression with independent Gaussian noise of variance $1/\beta$. The same $W$ applies to all rows.

Write $\Omega$ for the distribution of $S$ induced by the prefix prior. Proposition 14 of Part 6 weights it by the suffix evidence $Z_>(S)$, the likelihood averaged over all possible final readers. In the continuous case we use an integral against $\Omega$ in place of a sum over tables. Up to a factor independent of the table, the posterior measure is

$$
d\rho_Y(S)\propto
d\Omega(S)\,
\det(I+K/\gamma)^{-p/2}
\exp\!\left[\frac{t}{2m}\operatorname{tr}(Y^\top A Y)\right].
$$

The determinant is the product of the eigenvalues of its argument. The trace sums diagonal entries. The **suffix free energy** is $-\log Z_>(S)/\beta$. Up to a table-independent constant, multiplying it by $\beta$ gives

$$
\beta F_>(S)=\frac{p}{2}\log\det(I+K/\gamma)
-\frac{t}{2m}\operatorname{tr}(Y^\top A Y)+\text{constant}.
$$

The determinant charges for the space of outputs the reader can explore, and the trace rewards accessibility of the targets. Both terms and the prior matter when comparing two tables for the same task.

**Proof.** Each column of $HW$ has prior covariance $\alpha HH^\top/d$. Add the observation noise and the total covariance becomes $(m/t)(I+K/\gamma)$. Thus the Gaussian density of the observed columns has the displayed determinant factor and exponent

$$
-\frac{t}{2m}\operatorname{tr}\big(Y^\top(I+K/\gamma)^{-1}Y\big).
$$

Use $(I+K/\gamma)^{-1}=I-A$ and drop the term independent of $S$. The Gaussian normalization omitted from the original likelihood is independent of $S$ as well. This calculation integrates over all readers, including ones that fit poorly.

For our two outputs the trace divided by $m$ is $a(u)+a(v)+2cC$. The determinant and the diagonal terms are common to every coupling. If $\rho_c$ denotes the resulting table posterior and $\rho_{c=0}$ the one for separate questions, then

$$
\boxed{\displaystyle
d\rho_c=
\frac{\exp(tcC)}{\mathbb E_{\rho_{c=0}}\exp(tcC)}
\,d\rho_{c=0}.}
$$

This gives a prediction even without knowing how frequently the prefix prior produces a particular feature. Differentiating the normalized expectation of any fixed bounded measurement $B$ gives

$$
\frac{d}{dc}\mathbb E_c B=t\,\operatorname{Cov}_c(B,C),
\qquad
\boxed{\frac{d}{dc}\mathbb E_c C=t\,\operatorname{Var}_c(C)\ge0.}
$$

Here $\mathbb E_c$ averages over programs at coupling $c$, covariance is the mean product after subtracting the means, and variance is the covariance of a quantity with itself. The derivative is justified by boundedness. The increase is strict unless the score is constant almost surely. Even the probability that $C$ exceeds any fixed threshold cannot decrease. Take $B$ to be the indicator of exceeding it. For independent copies $C,C'$ the covariance is half the expectation of $(B(C)-B(C'))(C-C')$, which is nonnegative.

On the full spin grid a flip of $x_1$ reverses $u$ and leaves $v$ fixed. Reflecting the corresponding input weights preserves both prefix priors used here. This makes the two normalizers at $c$ and $-c$ equal, so the log likelihood ratio of the table under those tasks is exactly $2tcC$. For example, at $t=32$, a table with $C=0.05$ is about 13 times as likely under $c=0.8$ as under $c=-0.8$. The mean at zero vanishes. The digit data need no such symmetry for the ordering theorem, and we should allow a nonzero baseline there.

### Result 2. How much of that response is visible earlier?

A simple probe at layer one can be misleading. Later nonlinearities can combine features that it misses. There is a precise way to ask how much of the task change an earlier layer can reveal.

Fix a baseline coupling $c_0$. At each cut through the last hidden layer, define

$$
B_\tau(S^\tau)=\mathbb E_{c_0}[C\mid S^\tau],\qquad
V_\tau=\operatorname{Var}_{c_0}(B_\tau).
$$

To compute $B_\tau$, hold the entire table fixed and average the final overlap over ways of finishing the prefix, weighted by their posterior probabilities at the baseline. Keep that measuring rule fixed when varying $c$. For **any** finite-variance probe $g$ of that table,

$$
\left(\left.\frac{d}{dc}\mathbb E_c g\right|_{c_0}\right)^2
\le t^2\operatorname{Var}_{c_0}(g)\,V_\tau,
\qquad
\left.\frac{d}{dc}\mathbb E_c B_\tau\right|_{c_0}=tV_\tau.
$$

Thus $B_\tau$ attains the bound. When $V_\tau>0$, the largest absolute slope of a unit-variance probe is $t\sqrt{V_\tau}$. When $V_\tau=0$ every such slope is zero.

**Proof.** The covariance of $g$ with $C$ equals its covariance with $B_\tau$ by conditional averaging. Apply the derivative formula and the Cauchy–Schwarz inequality. Taking $g=B_\tau$ gives equality. More generally this argument works at any baseline under a tilt by a square-integrable score for which differentiation is valid.

For a strictly layered model with independent layer priors and a complete state at each cut, the full prefix and its table give the same conditional prediction of $C$. Indeed the prefix prior cancels when conditioning and the remaining weight depends on it only through the table. The prefixes are nested, so averaging $B_{\tau+1}$ given the earlier prefix gives $B_\tau$. Expanding the square now yields

$$
V_{\tau+1}-V_\tau
=\mathbb E_{c_0}(B_{\tau+1}-B_\tau)^2\ge0 .
$$

At the fixed input $V_0=0$. At the last hidden table $V_\tau=\operatorname{Var}_{c_0}(C)$. This is the project's [clock decomposition](../MBL/Clocked.lean) applied to an observable of the representation after the reader has been integrated out. It measures susceptibility to this specific task change. Part 6's information in nats measures a different quantity, the divergence of a table posterior from its prior. A raw overlap computed by putting a fresh linear reader at an earlier layer need not be monotone in depth.

**What Lean checks.** [CutResponse.lean](../MBL/CutResponse.lean) proves the finite weighted versions of conditional averaging, covariance preservation, equality of the existing cut energy with $V_\tau$, the attaining derivative and the bound for arbitrary table probes. Its source variable is $h=t(c-c_0)$, so conversion to $c$ multiplies a slope by $t$. The existing `Clock.decomposition` supplies the ordered increments. The Gaussian integral and the geometry in Section 4 are mathematical proofs here, outside the Lean claims.

## 3. Testing the posterior and testing training

### First check the mathematics with a model we can sum

I used all 16 spin inputs and a network with hidden widths 2 and 3. Each hidden weight is an independent fair sign times $\sqrt{2/d_{\rm in}}$, where $d_{\rm in}$ counts incoming units. Each layer applies the rectified linear function $\operatorname{ReLU}(z)=\max(0,z)$ after its matrix multiplication. There are $2^{4\cdot 2+2\cdot 3}=16{,}384$ equally weighted hidden programs. I enumerated them all and integrated the two Gaussian output readers. All posterior calculations use $t=32$, $\gamma=0.05$ and hence $\alpha=0.625$.

I computed evidence in sample coordinates from the Gaussian residual and independently in feature coordinates from the overlap formula. The largest absolute discrepancy in log weight was $2.14\times10^{-14}$ or less. At $c=\pm0.8$ the sign log odds agreed within $2\times10^{-14}$. A separate test numerically integrates a one-feature Gaussian reader using quadrature.

At zero coupling I averaged over the 64 possible second layers for each first-layer program. I then froze these conditional predictions and recomputed posterior averages at $c=\pm10^{-5}$ to estimate their slopes.

| Measurement | Predicted slope | Numerical slope |
|---|---:|---:|
| Conditional prediction from the first table | 0.0112974 | 0.0112974 |
| Final hidden overlap | 0.0254510 | 0.0254510 |
| Ordinary overlap at the first table | 0.0108493 | 0.0108493 |

The third prediction uses the covariance formula. The first table supplied **44.39%** of the final variance of the score, calculated as $V_1/V_2$. This is a fraction of squared optimal response per unit probe variance. The equalities check the calculation in this model. They do not test the hypothesis about training.

### Then compare against trained multilayer networks

For spins I used hidden widths 32 and 32. For images the widths were 96 and 48. Both are fully connected, bias-free ReLU networks with two linear outputs. For each coupling I trained the entire network for 400 full-batch steps of Adam at learning rate 0.01 on the mean sum of squared errors. Each seed from 0 through 11 reuses its initialization across all five couplings. There is no penalty or sampling noise added during optimization.

The images come from [Alpaydin and Kaynak's UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). I used the supplied splits with different writers, drew 350 training and 165 test examples per digit from 0 through 7, and centered and scaled pixels using the training set. Restricting to eight classes makes the three binary digits of the class exactly balanced and independent. The resulting 2,800 training and 1,320 test rows are fixed across seeds. The spin task exhausts its input space, so it has no held-out split.

For the Bayesian comparison I drew hidden weights independently from the initialization law, Gaussian with variance $2/d_{\rm in}$. For each draw I integrated the reader and normalized the resulting evidence weights across draws. This is self-normalized importance sampling. It estimates a posterior mean directly, with finite sampling error. No trained weights enter this calculation. On digits the weights use training examples only, even when measuring a hidden table on test examples. Keeping $t$ fixed across sizes makes the digit posterior strongly tempered relative to a unit-noise likelihood. I did not infer the temperature from the training runs.

On spins I used 65,536 prefix draws for the overlap prediction and an independent 65,536 for a direct likelihood check. At $c=0.8$ the estimates were $0.03577$ and $0.03781$ with estimated Monte Carlo standard errors $0.00086$ and $0.00097$. The largest difference across all five settings was $0.00204$ to rounding. On digits I used 8,192 draws. The smallest effective sample sizes across couplings were 3,336 for the spin prediction, 2,365 for its independent check and 1,309 for digits. Effective sample size here is $1/\sum_i p_i^2$ for normalized weights $p_i$. It diagnoses weight concentration and cannot exclude missing rare regions.

![Overlap versus task coupling on spins, training images and images from unseen writers](../experiments/representation_flow/results/response.png)

*Dots show means over seeds with one standard error. Squares show estimated posterior means for the last hidden layer. The first-layer dots use the ordinary overlap of that layer, which is easier to measure than the conditional prediction of Result 2.*

The main comparison is the within-seed change from $c=-0.8$ to $+0.8$. The intervals are percentile intervals from 20,000 bootstrap resamples of the 12 paired seeds. They describe initialization variability on one fixed dataset.

| Where measured | Posterior change in final overlap | Adam change, 95% interval | Seeds with all five scores in order |
|---|---:|---:|---:|
| Spin grid | 0.0707 | 0.2257 [0.1990, 0.2528] | 11/12 |
| Training digits | 0.0630 | 0.1782 [0.1584, 0.1979] | 10/12 |
| Held-out digits | 0.0563 | 0.1730 [0.1537, 0.1917] | 10/12 |

All 12 seeds increased between the endpoints on each table. The theorem orders posterior expectations on the training table. Individual trajectories, earlier-layer overlaps and transfer to unseen writers are additional empirical tests. At $c=0$ the trained digit networks already had mean training overlap $0.0472$, close to the posterior estimate $0.0519$. An absolute sign rule would fail for some negative couplings. At $c=-0.8$ even the posterior and Adam give opposite signs on digits.

**How much could a simpler probe tell us?** On the spin grid an unpenalized linear probe recovered both target patterns at the last hidden layer to numerical precision in every run. Its cross term barely moved. The penalized reader detected a substantial change in organization despite all final spin errors being below $8\times10^{-14}$. On digits the change in the unpenalized cross term was 0.0092 on train and 0.0180 on test. Mean network error on test ranged from 0.0900 to 0.0941 across couplings, on a target with mean squared length two.

**A control.** I also measured overlap between $x_1x_3$ and $x_2x_3$ on spins, and between the third digit bit in sign notation and its product with $u$ on images. Neither pair consists of the target patterns. The endpoint change was $-0.0110$ [−0.0251, 0.0038] on spins and $0.0228$ [−0.0097, 0.0558] on held-out images. On spins flipping $x_1$ and $x_4$ reverses both target patterns, leaving the integrated likelihood unchanged while reversing the control overlap. Its posterior mean is exactly zero there.

The posterior got the **direction** right in these comparisons. Adam produced about three times the predicted change. Matching the initial distribution does not make gradient descent a posterior sampler. A different prior, likelihood scale or optimizer could change this comparison.

## 4. What must pass through each branch?

The first experiment measured a change in the cost of reading two patterns from a wide representation. Now put a real limit on what can flow through the model. Feed two images $x,z$ to separate networks. Give each network access only to its own image. Each sends $r$ real numbers to a final dot product.

The target is one number for the pair. With $s(x)=(u(x),v(x))^\top$ and

$$
D_c=\begin{pmatrix}1&0\\ c&\sqrt{1-c^2}\end{pmatrix},
\qquad
f_c(x,z)=s(x)^\top D_c s(z),
$$

the first image produces exactly the same two answers as before and the second image selects a linear combination of them. Explicitly the answer is $u(x)u(z)+c\,v(x)u(z)+\sqrt{1-c^2}\,v(x)v(z)$. The product terms are the two-body sector between the two images. On the balanced grid, averaging over either image gives zero for every value of the other. Either branch alone is useless for predicting the scalar by squared loss. Its internal structure can still be essential.

### Result 3. An interaction spectrum selects the branch subspaces

Here is a general version for any finite input law that factors across two views. Each view can have arbitrarily dependent internal coordinates. Use the mean-product inner product within each view. An arbitrary target table $f$ has a singular value decomposition

$$
f(x,z)=\sum_i \sigma_i\,a_i(x)b_i(z),\qquad
\sigma_1\ge\sigma_2\ge\cdots\ge0.
$$

This is ordinary matrix decomposition in orthonormal bases of the two input algebras. For nonuniform samples one can first weight each row and column by the square root of its probability. Within each view the functions $a_i$ or $b_i$ are mutually orthogonal and have mean square one. Their products form orthogonal interactions. $\sigma_i^2$ is the mean squared target carried by term $i$.

Consider any model whose output is $\hat f=\sum_{j=1}^r h_j(x)k_j(z)$. Both networks producing the factors may be arbitrarily nonlinear. A learned bilinear map of rank at most $r$ also has this form. Take $r$ no larger than the number of independent functions available in either input space. We need four quantities.

- $\mathcal E=\mathbb E_{x,z}(f-\hat f)^2$, the mean squared prediction error on the product law.
- $P_L,P_R$, orthogonal projections onto the linear spans of the $h_j$ and $k_j$ in their respective views.
- $d_L=\sum_{i\le r}(1-\|P_L a_i\|^2)$ and $d_R=\sum_{i\le r}(1-\|P_R b_i\|^2)$. These total the missing squared lengths of the leading patterns. A squared norm here is a mean square.
- $L_*=\sum_{i>r}\sigma_i^2$, the error floor with $r$ unrestricted channels, and $\Delta=\sigma_r^2-\sigma_{r+1}^2$, the gap at the cut. Add zero singular values as needed.

Then every such program obeys

$$
\boxed{\mathcal E \ \ge\ L_*+\Delta\max(d_L,d_R).}
$$

**Proof.** For every fixed $z$, the model's answer as a function of $x$ lies in the left span. Its error is at least the error of orthogonally projecting the target onto that span. Average over $z$ and use orthogonality of the $b_i$. Writing $p_i=\|P_L a_i\|^2$, the bound is $\sum_i\sigma_i^2(1-p_i)$. A space of dimension at most $r$ has $\sum_i p_i\le r$, so $\sum_{i>r}p_i\le d_L$. Subtracting $L_*$ gives at least $\sigma_r^2d_L-\sigma_{r+1}^2d_L$. Repeat on the right. Keeping the first $r$ products attains $L_*$ when the factors are freely available. A given network might have a higher minimum.

This extends to earlier layers through the readout filtration. For example, if every $h_j$ can be built as a polynomial of degree at most $q$ from an earlier left state, projecting onto that earlier $\mathcal R_{\tau,q}$ can only reduce the deficit. The same lower bound with this smaller deficit follows. The dimension argument was made at the narrow connection. There is no automatic low-degree guarantee through arbitrary ReLUs.

### Turning a constraint on fit into a posterior prediction

Even if a representation is excellent, a prior could make it very rare. Give a program its prior weight times $\exp(-t\mathcal E/2)$. Suppose the prior assigns probability $p_\epsilon>0$ to programs with error at most $L_*+\epsilon$, where $\epsilon\ge0$. There is no assumption of symmetry or independent branch weights. For $d=\max(d_L,d_R)$ and any $s>0$,

$$
\boxed{\displaystyle
\Pr_{\rho}(d\ge s)
\le \min\!\left\{1,\frac{\exp[-t(\Delta s-\epsilon)/2]}{p_\epsilon}\right\}.}
$$

**Proof.** Group programs by the event $d\ge s$ as in Part 6. Their total unnormalized mass is at most $\exp[-t(L_*+\Delta s)/2]$. The full partition function is at least $p_\epsilon\exp[-t(L_*+\epsilon)/2]$. Divide.

The corresponding **expectation bound**, for $\Delta>0$, is

$$
\mathbb E_\rho d\le
\frac{\epsilon+2\log(1/p_\epsilon)/t}{\Delta}.
$$

To see it, write $-\log Z=(t/2)\mathbb E_\rho\mathcal E+D_{\rm KL}(\rho\Vert\rho_{\rm prior})$. Here $Z$ is the partition function, the sum or integral of the unnormalized posterior weights. The Kullback–Leibler divergence $D_{\rm KL}$ is the posterior average of the log posterior-to-prior density ratio and is nonnegative. The same lower bound on $Z$ gives the result. The term $\log(1/p_\epsilon)$ is the cost in natural log units of locating good programs under the prior.

If the error used in training differs from the product-grid error by at most $\eta$ for every program in prior support, the same arguments replace $\epsilon$ by $\epsilon+2\eta$. This extra assumption would need checking for incomplete or correlated pairs. Here we evaluate the full product grid exactly. No estimate of $p_\epsilon$ is available for the trained image branches. The finite-temperature probability bound can be vacuous. The experiments test the deterministic consequences of near-optimal fit and transfer to new writers, without assigning a posterior probability to the observed branch angles.

### Predictions for a single number per image

For our target, $D_cD_c^\top$ has ones on the diagonal and $c$ off the diagonal. Its eigenvalues are $1+|c|$ and $1-|c|$. For one channel the error floor is $1-|c|$ and the gap is $2|c|$. If $c\ne0$, write $e=+1$ for positive $c$ and $e=-1$ for negative $c$. The strongest interaction has left and right directions

$$
a_1=\frac{u+e v}{\sqrt2},
\qquad
b_1=\sqrt{\frac{1+|c|}{2}}\,u
    +e\sqrt{\frac{1-|c|}{2}}\,v .
$$

The first formula is the leading eigenvector above. Applying $D_c^\top$ to that vector and dividing by $\sqrt{1+|c|}$ gives the second. Thus a change in strength at fixed sign should **rotate only the right branch** at the optimum. The task leaves the internal weights and relative scale of the branches open. Flipping the signs of both outputs preserves the prediction.

I measure a branch's direction by projecting its one output onto $u,v$ and taking the angle from $u$ toward $v$, identifying opposite directions as the same line. A 45° line uses equal amounts. Since even a tiny projection could have exactly the right angle, I separately measure how much of the predicted unit pattern the full branch output can recover. This is $\|P_La_1\|^2$ or $\|P_Rb_1\|^2$.

### The tie still predicts coordination

At $c=0$ the direction formulas are undefined. The best one-channel solutions may use any common unit direction. There is nevertheless a two-branch prediction. Normalize each scalar branch to mean square one, absorbing the remaining scale into a scalar multiplier. Let $\ell$ and $r'$ be their two-component vectors of overlaps with $u,v$. Then

$$
\mathcal E\ge 2-(\ell^\top r')^2 \ge 1+\sin^2(\theta_L-\theta_R),
$$

where $\theta_L,\theta_R$ are the projected angles when both projections are nonzero. Indeed the product of the normalized outputs has unit mean square, and its inner product with the target is $\ell^\top r'$. Optimizing the multiplier gives the first inequality. Each overlap vector has length at most one, giving the second. A zero projection costs error at least two. The preceding free-energy comparison also bounds the posterior tail of $\sin^2(\theta_L-\theta_R)$ at the tie, using $L_*=1$ and coefficient one in place of $\Delta$ for this different observable.

This is an example where the joint organization is more predictable than either branch on its own.

### A finite two-branch posterior we can sum exactly

To check the free-energy comparison separately from training, I added a small model in which we can count the near-optimal programs. Each input consists of four signs as in Section 1. Give each branch all six pair products, ordered with $u,v$ first. Call this vector $\psi$. Independently draw two six-component vectors $w,q$ with each coefficient uniform on the integers from $-3$ to $3$. The one-channel prediction is

$$
\hat f(x,z)=\frac{(w^\top\psi(x))(q^\top\psi(z))}{3}.
$$

Use $c=0.8$. Orthogonality of these six interactions gives the following integer expression for the error.

$$
45\mathcal E=90+5\|w\|_2^2\|q\|_2^2
-6(5w_1 q_1+4w_2 q_1+3w_2 q_2).
$$

Here $\|w\|_2^2$ is the sum of squared coefficients. The recoverable fraction on the left is $(w_1+w_2)^2/(2\|w\|_2^2)$, and on the right it is $(3q_1+q_2)^2/(10\|q\|_2^2)$. A zero branch recovers nothing. On each side only the first two coefficients and the total squared length matter. Counting the other four coefficients by squared length lets us sum all $7^{12}=13{,}841{,}287{,}201$ programs, keeping their multiplicities. This is the grouping by observable in Part 6. A smaller alphabet also permits a direct test against the full prediction grid.

The unrestricted error floor is $9/45$. Exactly two programs have error at most $10/45$, so for $\epsilon=1/45$ the prior mass is $2/7^{12}$. I measured the event $d\ge 1/4$, meaning at least one branch misses at least a quarter of its leading pattern's squared length.

| Loss weight $t$ | Mean deficit | Probability of that event | General upper bound |
|---:|---:|---:|---:|
| 0 (prior) | 0.9236 | 0.99999 | 1 |
| 8 | 0.5634 | 0.7911 | 1 |
| 32 | 0.0557 | 0.01176 | 1 |
| 128 | 0.000075 | $1.10\times10^{-12}$ | 0.219 |
| 160 | 0.000017 | $5.79\times10^{-16}$ | 0.000519 |

The bound is conservative. It uses just two good programs to lower-bound the partition function and allows every program in the event to be as good as its error bound permits. The exact sum reveals a strong preference well before that guarantee becomes useful. This experiment supplies the pair products explicitly. The image networks below must learn their branch functions from pixels.

## 5. What the two branches learned

I trained two separate networks, each with the digit architecture above and a last linear map to one or two numbers. Their dot product is the only way the images meet. For each width, seed and coupling I ran 500 full-batch Adam steps at learning rate 0.01. Each step scores **all 7,840,000 ordered training pairs**, including equal images. The test grid contains 1,742,400 ordered pairs of held-out images. The pairs reuse the same images and are not millions of independent observations.

To see how this is practical, let $L,R$ contain the two networks' outputs, $U$ have columns $u,v$, and $Y=UD_c$. On a grid with $n$ images per side, the squared error is $\|LR^\top-YU^\top\|_F^2/n^2$. Expanding the square replaces the large table by small matrices. For example the cross term uses the sum of entrywise products of $L^\top Y/n$ and $R^\top U/n$. A unit test compares both the loss and its gradients to an explicitly materialized grid.

![Predicted and observed directions in each branch, followed by the effect of removing a direction](../experiments/representation_flow/results/branches.png)

*Each point is one seed on held-out writers, shifted slightly horizontally for visibility. Orange segments show predictions at nonzero coupling. The bars show the error change after removing the indicated pattern from the left branch, averaged over both signs and 12 seeds.*

| Coupling | Left prediction | Left observed | Right prediction | Right observed | One-channel error floor | Train error | Test error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| −0.80 | −45° | −45.10° | −18.43° | −18.46° | 0.20 | 0.2023 | 0.3417 |
| −0.35 | −45° | −45.05° | −34.76° | −34.93° | 0.65 | 0.6530 | 0.7659 |
| 0 | Any common line | Varies | Same as left | Varies | 1.00 | 1.0021 | 1.0869 |
| +0.35 | +45° | +44.97° | +34.76° | +34.71° | 0.65 | 0.6519 | 0.7600 |
| +0.80 | +45° | +45.04° | +18.43° | +18.34° | 0.20 | 0.2026 | 0.3392 |

Angles in the table are held-out means. For the 48 runs with nonzero coupling, the worst of the 96 branch angles missed by 0.523°. The **minimum** squared recoverability of the predicted pattern across those branches was 0.9986 on train and 0.9461 on test. The error bound held for all measured models. The small angle errors are empirical. The error bound alone allows larger deviations.

At the tie the fraction of the left branch's projected squared length on $u$ ranged from 0.0066 to 0.9764 on test. Yet the largest angle between paired branches was 0.716°. As an exploratory check after seeing this variation, I compared each left branch to right branches trained from other seeds. The mean squared cosine, which is one for identical lines and zero for perpendicular lines, fell from 0.99995 within a run to 0.629 across runs. This comparison reuses seeds and is descriptive.

### Does the trained reader actually use those patterns?

[Part 5](../blogposts/mbl5.md) gives an example where an unused pair of neurons can predict the answer perfectly. To check use here I intervened on the branch output table, keeping the other branch and all learned weights fixed. For a unit pattern $a$ on the left, replace every output column $h$ by

$$
h_{\rm edited}=h-a\langle a,h\rangle.
$$

This deletes its component along $a$ across examples. I then rescored the entire grid, with no retraining. The intervention uses the known evaluation labels to define the direction. It is a diagnostic of the fitted function and requires a table of labeled examples.

At the optimum, dropping the strong left direction removes the entire first interaction, costing $1+|c|$ in squared error. Dropping the weak direction should cost zero at width one and $1-|c|$ at width two. This follows because projecting the left table projects every column of the prediction table, and the two target interactions are orthogonal.

| Channels | Coupling magnitude | Strong removal, ideal | Strong removal, test | Weak removal, ideal | Weak removal, test |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.35 | 1.35 | 1.286 | 0 | <0.0001 in magnitude |
| 1 | 0.80 | 1.80 | 1.727 | 0 | <0.0001 in magnitude |
| 2 | 0.35 | 1.35 | 1.286 | 0.65 | 0.614 |
| 2 | 0.80 | 1.80 | 1.722 | 0.20 | 0.186 |

The one-channel weak removal means were slightly negative. Removing a trace of a misfit can improve a prediction. With two channels the weak direction mattered again, and test error before intervention was between 0.163 and 0.179 across tasks. The raw files also give interventions on the right. These results concern directions in the space of functions carried by the branch. They are invariant to a compensating change of coordinates between the two branches.

## 6. What I would take from this

The most useful prediction here is **which combinations of patterns a reader will find cheap**. For the Gaussian suffix this has an exact posterior law, even when the prefix can implement very complicated computations. At earlier cuts the appropriate measurement averages over the ways a suffix can finish. A restricted final interaction gives additional geometric predictions about what must have been constructed by that point.

The experiments support the ordering and the branch geometry on these tasks. They also give a reason to be careful with the proposed training analogy. The posterior estimates missed the strength of reorganization by a large margin. The branch predictions depend on a specified way of joining the views, and their successful transfer to new images is empirical. Nothing here establishes that arbitrary networks spontaneously split into branches, that particular neurons must take particular roles, or that an optimizer samples the Gibbs posterior.

For the exact settings, checks, per-seed measurements and commands, see the [reproduction guide](../experiments/representation_flow/README.md). The [finite response module](../MBL/CutResponse.lean) is included in `import MBL` and the [axiom audit](../Audit.lean).
