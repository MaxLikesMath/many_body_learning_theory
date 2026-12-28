## What do the Lean results say about the objects in the posts?

Suppose we change an answer key and find a response in a hidden neuron. Which derivative have we measured? There are three natural answers in this library. In a three-state example below, the same entry gives **1, 6, or 24**, depending on what we changed.

I went through [Parts 1–6](../blogposts/README.md) and [The structure and scale of the data](structure-and-scale.md) using this test. For each formula, can we start with the quantities in the post and obtain the Lean statement with the same measures, normalizations, indices and assumptions?

The new connections are in [`MBL.Blog`](../MBL/Blog.lean). The original general theory is in `MBL.Orbital` and the follow-up results are in `MBL.Scale`. The numbering below follows each source. The supplied posts go from Proposition 6 in Part 4 to Proposition 9 in Part 5.

## A dictionary for the three expansions

| Object in the posts | What to use in Lean | What varies |
|---|---|---|
| $\Phi_\alpha(v)$ | `B.φ a v` | Program $v$ under reference $\mu$ |
| $\Psi_\kappa(x)$ | `D.φ k x` | Input $x$ under reference $\nu$ |
| $\Theta_\gamma(s)$ | `E.φ γ s` | State $s$ under its own reference |
| $G_{a\alpha}$ | `B.coef (fun v => g v (x a)) α` | A fixed sample row |
| $\widehat G_{\kappa\alpha}$ | `B.G D g κ α` | The complete input basis |
| $c_\kappa(v)$ | `D.readout g κ v` | A fixed program's output coefficient |
| $T^\tau_{\gamma\kappa\alpha}$ | `B.T D E s γ κ α` | State function `s v x` at the given time |
| $B^\tau_{\gamma\kappa}(v)$ | `D.hidden E s γ κ v` | A fixed program's state coefficient |
| $\pi,M$ | `Scale.moment D P`, `Scale.gram D P` | Raw sums under the input law $P$ |
| $K,C$ | `D.covariance P`, `B.covariance w` | Centered moments of inputs and programs respectively |
| $\rho_0 e^{-\beta m L},\rho$ | `Blog.weights ρ₀ (β*m) P f A g`, `Scale.prob w` | Unnormalized and normalized program weights |

Use `Orbital.product` for site support and interaction order. It accepts a dependent family of finite alphabets. An arbitrary complete basis on an entire table suffices for reconstruction. To interpret a multi-index as a list of sites, we need the product structure.

There are two normalization conventions. `avg` and `cov` divide by total mass. `moment`, `gram`, `Blog.loss` and `risk` integrate against the supplied weights directly. For probability interpretations take nonnegative input weights summing to one and nonnegative program weights of positive mass. The reference laws have full support. Missing inputs under $P$ are allowed. For log-ratio equivalences use positive prior weights, or restrict the program space to its support.

### Why three numbers can all be correct

Take the [three-state atom](../MBL/FiniteExamples.lean) with $\mu=(1/3,1/2,1/6)$ and $\phi_1=(-1,0,2)$. Its first feature has mean zero and variance one. Use it for all three bases. Let $g_v(x)=\phi_1(v)\phi_1(x)$ and let the hidden state be $v$. Measure the constant **input** coefficient of the first **state** mode. It equals $\phi_1(v)$. Put the actual input mass entirely on state 2, where $\phi_1(2)=2$. Choose baseline weights $\mu$ and $\beta m=6$.

| What changes | Derivative at zero |
|---|---:|
| Exponent gets $u c_1(v)$ | $\operatorname{Var}_\mu(\phi_1)=1$ |
| Label spectrum gets $u e_1$ | $6$ |
| Rule gets $u\phi_1(x)$ | $6\,\mathbb E_P[\phi_1^2]=24$ |

The last calculation is a regression test in [Quickstart](../Quickstart.lean). It uses a zero self-energy and zero baseline rule to isolate the scaling. This deliberately separates the actual input law from the reference. If they agreed, a missing $M$ could pass the test.

## Parts 1 and 2 — What is a mode?

[Part 1](../blogposts/mbl1.md) starts with a choice of reference program. For an arbitrary alternative program $v$, let $p[S\leftarrow v]$ replace exactly the coordinates in $S$ by their values in $v$. The alternating sum is

$$
d(S)=\sum_{A\subseteq S}(-1)^{|S|-|A|}f(p[A\leftarrow v]).
$$

[`local_expansion`, `local_unique` and `anchored`](../MBL/Blog/Local.lean) prove Proposition 1 on each such family of replacements. For general atoms the alternative values matter. The index set of subsets encodes which sites we replace. It places no two-state restriction on the sites themselves. [`nested` and `full_radius`](../MBL/Blog/Local.lean) prove Proposition 2 using arbitrary replacements at up to $r$ sites. Including the current program in the comparison leaves the stopping condition unchanged.

The later orthogonal expansion uses different coefficients. [`reference_cov`](../MBL/Blog/Checks.lean) recovers the sum over nonconstant columns for any orbital reference. The earlier Walsh modules remain special cases, with the translation given in [FiniteBridge](../MBL/FiniteBridge.lean). At the end of Part 1 the displayed flip criterion $s_j h_j>0$ is correct for the stated positive sign in the energy. With that definition the spin and $h_j$ have the **same** sign before a downhill flip. The accompanying wording about alignment would use the opposite sign for the physical field.

[Part 2](../blogposts/mbl2.md) chooses modes adapted to a graph. [`dirichlet` and `reversible`](../MBL/Blog/Geometry.lean) prove the weighted form and symmetry from detailed balance. [`product_eigen`](../MBL/Blog/Geometry.lean) sums the site eigenvalues for independent updates, given one-site eigenfunctions. The [general basis constructor](../MBL/OrbitalExistence.lean) supplies orthonormality for a positive law. It does not diagonalize a specified neighborhood graph. Frequency interpretations require the eigenfunction hypothesis. Neither finite reconstruction nor this generator identity establishes the continuum approximation.

## Part 3 — What is the posterior relative to?

[Part 3](../blogposts/mbl3.md) distinguishes the prior, product reference and posterior. This distinction changes the use of the operator results.

> **Proposition 3.** At a product mean-field fixed point the residual energy contains only terms of order at least two.

[`retain_expansion`](../MBL/Blog/Products.lean) integrates out all coordinates outside a set by independently redrawing them from their reference laws. Exactly the modes supported in that set survive. [`site_energy` and `mean_field`](../MBL/Blog/MeanField.lean) apply this to singletons and multiply the fixed-point equations. The result is the normalized posterior with weights $\mu e^{-tW}$. This assumes a fixed point. It gives no guarantee that an iterative algorithm finds one or that it is the global variational optimum.

> **Proposition 4.** The exact marginal correction is the conditional average of $e^{-tW}$ times the site reference weight, divided by the partition function.

[`corrected_marginal` and `no_first_correction`](../MBL/Blog/MeanField.lean) prove the marginal formula and $\mathbb E_{\mu_{-i}}[W\mid v_i]=0$. The latter kills the linear term when expanding in a coupling at fixed $\mu,W$. The all-orders cumulant identity needs convergence at the requested coupling. A finite sum of exponentials can have complex zeros, so the Taylor series of its logarithm at zero can have finite radius. For example, $\log\cosh t$ has a singularity at $i\pi/2$ in its complex continuation. The exact finite identity does not need that series.

The [operator posterior](../MBL/OperatorPosterior.lean) uses reference weights $\mu e^{-t h}$. At fixed $t\ne0$, [`prior_adjustment`](../MBL/Blog/Tables.lean) gives the conversion for a separate positive prior,

$$
h(v)=L(v)-t^{-1}\log\frac{\rho_0(v)}{\mu(v)} .
$$

This matters for [the flow](../MBL/OperatorFlow.lean) and [leading derivatives](../MBL/FiniteLeading.lean). Those theorems hold $h$ fixed while varying $t$ about zero. Substituting a temperature-dependent correction inside them would change the derivative. Taking $\mu=\rho_0$ gives the direct fixed-loss interpretation. Alternatively, one may study the residual coupling at a fixed mean-field reference.

## Part 4 — A step, a table and a cut

[Part 4](../blogposts/mbl4.md) defines an interpreter by its step maps. [`run` and `run_reads`](../MBL/Blog/Geometry.lean) follow that recurrence with a time-dependent state type. [`clocked_causality`](../MBL/Blog/Geometry.lean) proves Proposition 5 for every scalar readout. A coefficient vanishes if its support includes a program atom outside the union of sites read so far. Sites may be reused here.

[`composition`](../MBL/Blog/Products.lean) proves Proposition 6 for a product of the past and the fresh layer. It expands the step against the fresh basis first, then expands that coefficient as a function of the past. If weights are shared, that product factorization needs separate justification. Also, linearity in the incoming state alone puts no upper bound of one on the order added by a step. The update $s\mapsto u(v_1)w(v_2)s$ is linear in $s$ and can add two sites. The one-site bound requires weight entries with at most one-site dependence in their expansion.

[`table_covariance`](../MBL/Blog/Tables.lean) gives $GCG^\top$ for any family of scalar observables, including pairs of neurons on different inputs at different times. The constant coordinate has zero covariance with every coordinate. Omitting it is safe here. Dropping it from the full output vector can lose the mean.

[`MBL.Clock`](../MBL/Clocked.lean) is a sequence of probabilistic factorizations with nested prefixes. Its assumptions include sufficient state tables and a factorized weight at each cut. Just having a recurrence with shared parameters does not supply those factorizations.

## Part 5 — From the sample table to a response

[Part 5](../blogposts/mbl5.md) changes what a row of $G$ means. On sample $a$ the earlier table is recovered by evaluating the data modes at $x_a$,

$$
G_{a\alpha}=\sum_\kappa\Psi_\kappa(x_a)\widehat G_{\kappa\alpha}.
$$

[`sample_table`](../MBL/Blog/Tables.lean) proves this identity even if inputs repeat. It explains why `Orbital.kernel` gives the covariance of the **data coefficients**. To get covariance between two examples, use their evaluated rows.

| Proposition | Lean result and scope |
|---|---|
| 9. Interpreter | [`Orbital.interpreter`](../MBL/FiniteResponse.lean) evaluates the double expansion. [`output_readout` and `state_readout`](../MBL/Blog/Tables.lean) recover the two coefficient vectors. |
| 10. Receptive fields | [`receptive_field`](../MBL/Blog/Products.lean) proves vanishing for any site set sufficient for a scalar entry at every program. A state feature involving multiple entries needs its own sufficient set. |
| 11(i). Loss | [`empirical_loss`, `loss_modes` and `source_coupling`](../MBL/Blog/Tables.lean) give the scalar sample and population formulas and the minus sign in the energy. Take a nonempty sample to interpret division by sample size. |
| 11(ii). Gradient | [`residual_gradient`](../MBL/Blog/Tables.lean) differentiates along each data mode. The mean map is $\mathcal A'$ and the residual is multiplied by the raw moment matrix. |
| 11(iii). Expansion | [`weighted_hessian`](../MBL/Blog/Tables.lean) gives each entry of $M_{\mathcal A}$ under differentiability of the mean map. An exact infinite series additionally needs Taylor convergence at every output under consideration. |
| 12. Susceptibility | [`state_source_response`](../MBL/Blog/Tables.lean) gives the $\beta m$-scaled derivative of the actual state-mode coefficient with respect to a source entry. |

The sign difference between the energy and posterior field is intentional. Let $t=\beta m$, $s=M\hat f$ and $h=\widehat G^\top s$. Then

$$
L(v)=\mathbb E_P\mathcal A(g_v)-h^\top\Phi(v),\qquad
\rho(v)\propto\rho_0(v)e^{-t\mathbb E_P\mathcal A(g_v)+t h^\top\Phi(v)}.
$$

Changing one coefficient of the rule moves many source entries. [`state_rule_response`](../MBL/Blog/Tables.lean) starts with the actual loss, prior and measured state, and proves the column of $tTC\widehat G^\top M$. [`centered_response`](../MBL/Blog/Links.lean) starts with the perturbation $\Psi_j-\pi_j$ and gives $tTC\widehat G^\top K$. Both derivatives fix the bases and the observable. A basis adapted afresh to every posterior would introduce its own derivative.

## Part 6 — What is left after a cut?

In [Part 6](../blogposts/mbl6.md) the representation is a table of activations across the dataset. One suffix program is applied to the **whole** table. Independently summing over a different suffix for every row would describe a different learner.

| Proposition | Lean result and scope |
|---|---|
| 13. Output law | [`same_code` and `computation_law`](../MBL/Blog/Checks.lean) use the full code $\widehat G\Phi(v)$. Equality of codes is equality of outputs at every input. [`output_posterior`](../MBL/Blog/Information.lean) groups prior mass over each fiber, even when the ambient code space is infinite. |
| 14. Table law | [`table_posterior` and `push_expect`](../MBL/Blog/Information.lean) normalize the joint prefix and suffix sum and regroup its partition function. The existing [`Cut.table_mass`](../MBL/Effective.lean) is the unnormalized identity. |
| 15. Representation cost | [`representation_cost`](../MBL/Blog/Information.lean) uses a reachable table of mass $\Omega>0$, a positive suffix prior, and total loss $mL$. The resulting expression is $-\log\Omega+D_{\rm KL}(q_S\Vert\rho_{0,>})+\beta m\,\mathbb E_{q_S}L$. |
| 16. Moving the cut | [`table_information`, `free_balance` and `moving_cut`](../MBL/Blog/Information.lean) prove equality of prefix and table KL, the balance with remaining free energy, and the nonnegative conditional KL increment for a fresh independent layer. [`eliminate`](../MBL/Effective.lean) integrates out that layer. |

In `moving_cut`, $z$ is the positive evidence of the remaining computation. The previous evidence is $\sum_b u(b)z(\operatorname{step}(S,b))$ under layer prior $u$. This induces the posterior on both sides of the cut, so the two table distributions cannot be chosen independently. For the information interpretation use normalized priors. The finite representation type can be restricted to reachable tables. This also avoids assigning a finite code cost to an impossible table.

There are two monotonicity results worth keeping separate.

* [`Clock.decomposition`](../MBL/Clocked.lean) adds increments of the squared norm of a projected, centered output. The sum is its posterior variance.
* [`moving_cut`](../MBL/Blog/Information.lean) adds increments of KL from the prior. Each increment is the posterior average of the conditional KL for the new layer.

Take a constant output and a constant loss. Both totals are zero. Now let the output vary across programs but keep the loss constant. The posterior still equals the prior, so all the information increments are zero. The variance increments can now sum to a positive number.

## How the 16 follow-up results connect

The [companion post](structure-and-scale.md#where-the-proofs-live) lists the individual declarations. Here is what connects them to the earlier objects and which hypotheses come from outside the theory.

| Follow-up proposition | Connection and boundary |
|---|---|
| 1. Rule response | [`state_rule_response`](../MBL/Blog/Tables.lean) uses Part 5's $T,\widehat G$ and Part 3's $C$. Each output row and rule direction has its own derivative. |
| 2. Indistinguishability | [`field_iff`](../MBL/Blog/Tables.lean) compares normalized Gibbs posteriors for $f+d$ and $f$ at nonzero temperature factor. [`same_task`](../MBL/Scale/Coarse.lean) gives the program-difference test. |
| 3. Sparsity | [`moment_operator`](../MBL/Blog/Tables.lean) identifies $M$ with multiplication by $P/\nu$. [`tensor_product`](../MBL/FiniteBasis.lean) supplies the per-atom multiplication law. No XOR rule is assumed. |
| 4. Data symmetry | [`data_symmetry` and `forbidden_block`](../MBL/Scale/Symmetry.lean) use an orthogonal action on the chosen coordinates. A particular decomposition into irreducible blocks must be supplied. |
| 5. State symmetry | [`symmetric_response`](../MBL/Blog/Links.lean) derives posterior invariance and the response identity for a state slice closed under the supplied action. If the action mixes state modes, use the stacked table with `Scale.response_symmetry`. |
| 6. Rotary positions | [`rotary_rank`](../MBL/Scale/Rank.lean) is a separate architectural lemma. Its rows are fixed content pairs. Identifying this score with the final natural parameter would require an additional model hypothesis. |
| 7. Separators | [`mixture` and `separator`](../MBL/Scale/Rank.lean) use two feature families on different sides of a conditional product law. They can be orbital restrictions. A rank bound for the full input Gram matrix does not follow. [`separator_posterior`](../MBL/Scale/Extensions.lean) needs all program differences to read just one side. |
| 8. Locality | [`centered_response`](../MBL/Blog/Links.lean) gives the derivative to which [`locality`](../MBL/Scale/Locality.lean) applies. Index locations and weighted row bounds for all four factors are hypotheses. |
| 9. Shell energy | [`atomic_shells`](../MBL/Blog/Links.lean) uses actual product-mode support, interaction order and metric diameter. The [dyadic interval test](../MBL/Scale/Consequences.lean) requires diameter at least one on the higher-order supports. |
| 10. Pair power | [`transmission` and `tree_pair`](../MBL/Scale/Tree.lean) use the conditional-mean eigenfunction of a transition kernel. This is an extra property of a feature. Arbitrary reference orbitals need not satisfy it. |
| 11. Thresholds | [`tree_thresholds` and `regimes`](../MBL/Scale/Tree.lean) use nested blocks with stated cardinalities and shell correlations. The growth-rate table follows from finite inequalities. There is no construction of a joint law on an arbitrary tree or proof of reconstruction. |
| 12. Local rule | [`local_source` and `shell_bounds`](../MBL/Scale/Tree.lean) use conditional label means. [`paired_law`](../MBL/Blog/Checks.lean) derives the [reader weights](../MBL/Scale/Reader.lean) from the actual Gibbs loss assuming equal baseline weights. An even self-energy only equates the two signs at the same site. |
| 13. Source cost | [`task_cost`](../MBL/Blog/Links.lean) connects two actual rule posteriors and the integrated quadratic form in $\delta=M\hat d$. [`source_cost`](../MBL/Scale/Cost.lean) also allows ambient source directions. |
| 14. Ranked tail | [`discarded` and `ranked_tail`](../MBL/Scale/Energy.lean) concern the density under the input reference. Zero-based index $j$ corresponds to rank $j+1$. This differs from truncating a prediction on activation tables. |
| 15. Input law | [`risk_path` and `risk_change`](../MBL/Scale/Cost.lean) use the whole loss. Insert $\ell_v=\mathcal A(g_v)-fg_v$ and take the baseline weight to be the old prior times its likelihood. The score is $-\Delta L$, which has the same variance as $\Delta L$. |
| 16. Coarsening | [`coarse_weights`](../MBL/Blog/Checks.lean) compares the actual Gibbs weights for all rules and their projections. [`coarse_risk`](../MBL/Scale/Coarse.lean) needs the logits themselves to factor through the summary to evaluate the entire risk there. |

## Other results in the library

The [multiplication-operator graph](../MBL/OrbitalGraph.lean) has **modes** as vertices. Its edges are nonzero entries of the multiplication matrix after summing couplings. Part 2's neighborhood graph has **atom values** as vertices, and Part 3's interaction graph has **sites** as vertices. A missing edge in one graph need not be a missing edge in either of the others. The distance and leading-derivative results concern the first graph. They bound the earliest possible response, with cancellations allowed. They do not prove a general conditional independence criterion for sites.

[`tableT` and `normal_equations`](../MBL/FiniteBridge.lean) use features of a complete activation table, which may mix examples. [`low`, `truncation` and `trace_decay`](../MBL/FiniteOrder.lean) concern the fraction of an output direction explained by a subspace of these features. A degree assignment is an input, and exponential decay needs a spectral budget. This is a different approximation problem from dropping moments of $P/\nu$.

The finite proofs leave open the continuum and large-sample limits, the singular-learning interpretations, empirical scaling laws, and whether learned layers recover the generating hierarchy. The scalar loss calculations also leave the full vector-valued softmax Hessian to a separate treatment. The original posts are preserved, including their informal interpretations.
