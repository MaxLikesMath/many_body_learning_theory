# Many-Body Learning Theory

[![Lean build and audit](https://github.com/MaxLikesMath/many_body_learning_theory/actions/workflows/lean_action_ci.yml/badge.svg)](https://github.com/MaxLikesMath/many_body_learning_theory/actions/workflows/lean_action_ci.yml)

This Lean 4 project proves the multiplication-operator representation of a finite Gibbs model, the resulting covariance and susceptibility identities, and graph selection rules. It includes the earlier Walsh library. The general definitions live in `MBL.Orbital`. The original definitions retain their names in `MBL`.

The accompanying [six-part blog series](blogposts/README.md) develops the
motivation, examples, and many-body perspective on learning. Start with
[Part 1](blogposts/mbl1.md), or go directly to the formal
[quickstart](Quickstart.lean).

For the follow-up to Parts 5 and 6, read [The structure and scale of the
data](results_descriptions/structure-and-scale.md). It links the 16 propositions
to their Lean declarations. Use `import MBL.Scale` for these results in the
`MBL.Scale` namespace.

The [correspondence review](results_descriptions/blog-correspondence.md)
maps the six posts and the follow-up to their Lean statements. It explains
the different response coordinates, the role of the prior, and the distinction
between explained variance and KL information at a cut. Import `MBL.Blog` to
use the connecting results or `MBL` for the full library.

For long-horizon predictions, start with [How much of learning can we predict?](results_descriptions/effective-dynamics-explained.md).
For more detail, see [When do a few interactions predict learning?](results_descriptions/effective-dynamics.md),
the [branch experiments and limitations](results_descriptions/effective-evidence.md)
and the [proposed Part 7](blogposts/mbl7.md). The new modules in
`MBL.Dynamics` prove training operator identities, an order-sensitive compression
bound, projected memory and prediction error results.

For a theory of how training changes representations, start with
[How does training build a structure?](results_descriptions/optimizer-dynamics.md).
It puts SGD, momentum and Adam into the [interaction algebra](blogposts/interaction_algebra.md)
and derives which products can make a new pattern linearly readable.
The [experiments](experiments/optimizer_dynamics/README.md) test forecasts
of changes in individual layers before the next training batches are drawn.
See [MBL.Optimizer](MBL/Optimizer.lean) for the finite identities and bounds.

For general laws of organization across arbitrary cuts, start with
[What must be true at every cut of a learned model?](results_descriptions/exchange-laws.md).
It derives predictions from the [interaction algebra](blogposts/interaction_algebra.md)
and Part 6's free energy, including an information bound that works with
any optimizer. See [MBL.Exchange](MBL/Exchange.lean) and the
[classification and regression experiments](experiments/exchange_laws/README.md).

For the earlier study of specific readers and bottlenecks, read
[Which interactions will a network make
easy to read?](results_descriptions/representation-flow.md). It derives
predictions for hidden representations and compares them with exact posterior
sums, Monte Carlo estimates and trained networks. The [experiments and run
tables](experiments/representation_flow/README.md) use Python. The finite
cut response bounds are in [MBL.CutResponse](MBL/CutResponse.lean).

## Build and use

Install elan and Git, then clone the repository and use the pinned Lean and
Mathlib **v4.14.0** versions:

```sh
git clone https://github.com/MaxLikesMath/many_body_learning_theory.git
cd many_body_learning_theory
lake exe cache get
lake build
lake env lean Quickstart.lean
lake env lean Audit.lean
```

Use `import MBL.Atomic` for the general orbital theory. [Quickstart.lean](Quickstart.lean) includes a product constructor, four proofs using Hamiltonian coefficients, and a three-state test of the rule response. See [FiniteExamples.lean](MBL/FiniteExamples.lean) for the three-state basis and a heterogeneous product.

`lean-toolchain` and `lake-manifest.json` pin the compiler and dependencies.
The default build checks all 53 modules under `MBL/`. GitHub Actions also
checks the quickstart and validates the output of the 257-declaration axiom
audit with [scripts/check_axioms.py](scripts/check_axioms.py).

## Contributing and maintenance

Propose changes through a fork and pull request; see
[CONTRIBUTING.md](CONTRIBUTING.md). The repository owner controls changes to
this repository. Owner editing instructions and the active GitHub protection
settings are in the [maintainer guide](.github/MAINTAINERS.md).

## Blog posts

| Part | Topic |
|---|---|
| [1](blogposts/mbl1.md) | Many-body expansions, bit interactions, and data couplings |
| [2](blogposts/mbl2.md) | Atomic bases, general losses, and continuum limits |
| [3](blogposts/mbl3.md) | Reference measures, mean field, and atomic correlations |
| [4](blogposts/mbl4.md) | Clocked computation, state tensors, and composition |
| [5](blogposts/mbl5.md) | Data moments and intermediate representations |
| [6](blogposts/mbl6.md) | Effective Hamiltonians, information, and renormalization |
| [7 (draft)](blogposts/mbl7.md) | When does a prediction of learning wear out? |

## Mathematical interface

**Atoms.** An `Orbital X I` has a finite state type X, a finite label type I, an equivalence witnessing equal cardinalities, a positive weight μ on each state, real orbitals φ, and a label called `unit` for the constant orbital 1. It requires weighted orthonormality. The proofs recover normalization and completeness. One may give the label type any decidable equality. No group operation is required on it.

**Construction.** Given a strictly positive probability law on a finite type with a chosen point, `ofProbability` produces a basis by reflection. It is one possible choice. Use a custom `Orbital` when the geometry of neighboring programs matters. The product constructor accepts a dependent family, so each atom may have a different alphabet, reference law and basis. A zero-mass state needs to be removed from the reference support before using this construction.

**Multiplication.** For orthonormal orbitals, M(a,b,c) = Eμ[φₐ φᵦ φ𝒸]. Then φₐ φᵦ = ∑𝒸 M(a,b,c) φ𝒸. For product bases, M factors over atoms. The operator L = op(h) represents multiplication by h. If h = ∑𝒸 J𝒸 φ𝒸 then L(a,b) = ∑𝒸 J𝒸 M(a,b,c). The proof represents functions by matrices through a ring homomorphism and transports Mathlib's exponential through it.

**Posterior.** Write 0 for the constant label, Q = exp(−tL), Z = Q₀₀ and e₀ for the corresponding coordinate vector. With unnormalized weights μ(x) exp(−t h(x)), the library proves

    R = Q e₀                     R′ = −L R
    R⁽ᵏ⁾(0) = (−1)ᵏ Lᵏ e₀        Q⁽ᵏ⁾(0) = (−1)ᵏ Lᵏ
    C = Q/Z − Q e₀ e₀ᵀ Q/Z²

R is the vector of unnormalized moments. The normalized expectation is R/Z. The equations use real derivatives for all real t. The source parameter x in the susceptibility theorem is separate from t. It multiplies an output observable in a tilt exp(x c). Reparameterizing the source by a label coefficient scaled by βm adds the chain-rule factor βm.

**Distance.** `Within L k a b` means that a path with at most k edges of nonzero matrix weight connects a to b. Staying put takes no edges. `Linked` allows any finite k. The graph is defined after summing all interaction terms. Opposite contributions can cancel. The matrix is symmetric. The graph of its nonzero entries can depend on the chosen basis.

An unreachable pair has identically zero covariance. If no path has length at most k, its kth covariance derivative at t = 0 vanishes. The proof controls the disconnected product using paths through the constant label. This is a lower bound on the first possible response, since a reachable pair can still exhibit cancellations.

**Exact leading order.** The recurrence in [FiniteLeading.lean](MBL/FiniteLeading.lean) propagates two rows of a minor. For fixed columns i,j let

    D₀(a,b) = δₐᵢ δᵦⱼ − δₐⱼ δᵦᵢ
    Dₖ₊₁(a,b) = −∑𝒸 [L(a,c) Dₖ(c,b) + L(b,c) Dₖ(a,c)].

Lean proves Dₖ is the kth derivative at zero of Qₐᵢ Qᵦⱼ − Qₐⱼ Qᵦᵢ. Using rows (a,0) and columns (b,0) gives the numerator Z² Cₐᵦ. As Z(0) = 1, the first surviving numerator derivative equals the corresponding covariance derivative. For a susceptibility, contract with the T and G rows before checking lower orders. Divide by k! to obtain a Taylor coefficient. A first nonzero order need not exist.

**Frequency and order truncation.** `interactionOrder` counts the nonconstant atomic indices. The projection results permit any natural-valued degree assignment. The general exponential bound weights each coefficient by the observed weighted norm of its orbital, because arbitrary orbitals need not have unit magnitude on individual states. `trace_decay` requires a bound on this weighted spectral budget. Establishing size-independent budgets for a given architecture remains a separate question.

## Theorem index

Names below are relative to `MBL.Orbital` unless qualified. The old Walsh results and their assumptions are described separately in [WalshNotes.md](WalshNotes.md).

| File in MBL | Selected declarations |
|---|---|
| FiniteBasis | normalized, reconstruct, recover, multiply, product, tensor_product |
| OrbitalExistence | ofProbability, walsh, walsh_tensor |
| Operator | assembled, from_coefficients, op_apply, op_mul, op_pow, op_exp, Q_spectral, Q_tensor |
| OperatorPosterior | Q_column, Q_partition, moment_vector, moment_initial, covariance_entry, covariance_matrix |
| OperatorFlow | Q_flow, R_flow, Q_jet, Q_at_zero, R_at_zero |
| OrbitalGraph | MBL.Within, MBL.Linked, MBL.power_zero, selection_rule, covariance_distance |
| FiniteResponse | interpreter, kernel, susceptibility, no_response, mixed_distance, depth |
| FiniteLeading | minors_correct, numerator, covariance_lead, connected_correct, mixed_lead |
| FiniteOrder | interactionOrder, complete, truncation, tail_bound, trace_decay |
| FiniteBridge | normal_equations, walsh_coef, walsh_operator, walsh_support, walsh_posterior |
| FiniteExamples | MBL.AtomicExamples.three_terms, matrix_test, moment_test, cov_test, heterogeneous |
| Clocked and Effective | MBL.Clock.decomposition, MBL.Cut.table_mass, MBL.eliminate |
| CutResponse | MBL.Cut.predict_avg, predict_cov, predict_energy, predict_response, response_bound (all in MBL.Cut) |
| Exchange | MBL.Exchange.odds, mean_gap, margin, triangle (all in MBL.Exchange) |
| Optimizer | MBL.Optimizer.change_product, mode_pair, center, transport, split_work, remove_self, reversal (all in MBL.Optimizer) |
| Dynamics, FilteredDynamics, Prediction | [Operator evolution, leakage, memory, filtration and forecasting](results_descriptions/effective-dynamics.md#12-what-was-checked) |
| Scale | [Theorem index for structure and scale](results_descriptions/structure-and-scale.md#where-the-proofs-live) |
| Blog | [Correspondence with the original posts and scope of the proofs](results_descriptions/blog-correspondence.md) |

## Verification and scope

The library, quickstart examples, and axiom audit were checked with Lean 4.14.0
and Mathlib v4.14.0. The [verification log](verification.txt) records the local
checks. All 257 audited declarations depend only on `propext`, `Classical.choice`,
and `Quot.sound`. CI repeats the checks and rejects an audited declaration
that depends on an axiom outside that set, including `sorryAx`.

The Lean code is proof-oriented and uses real-valued, noncomputable definitions.
It makes no computational efficiency claim. The results concern finite spaces
with real bases and do not extend automatically to a continuum or an incomplete
expansion. The blog posts contain broader motivation and interpretation; the
theorem index above identifies the formal results supplied here.
