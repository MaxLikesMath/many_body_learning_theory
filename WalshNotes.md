## Reading the statements

### Coordinates and posterior response

A cube is a finite function from bit positions to integers modulo two. A mask picks a set of coordinates. Addition of masks is symmetric difference. The same Walsh transform is used on the input and program cubes with uniform reference weights. The actual covariance uses posterior weights. `avg` normalizes weights by their mass. For probability semantics use nonnegative weights of positive total mass.

`G U k` is the row of program coefficients for output data mode k. `T S γ k` is the analogous row for the state observable γ at input mode k. `contract w r q` equals r C qᵀ. The source x changes the weights by exp(x c). If the source is a label moment multiplied by βm, the derivative in label coordinates acquires that factor. The separate parameter t in `gibbs E J t` controls exp(−tH).

### 1. Depth decomposition

At each cut, `join` gives a bijection from prefix and suffix choices to programs. The unnormalized weight must be a prefix factor times a suffix factor that sees the prefix only through the state table. The final output has the same dependence restriction. A clock provides nested prefixes, an initial constant table and an output computable from the final table. It does not assume that the tables themselves are nested.

`Cut.same_projection` derives equality of full-table and prefix predictions from these hypotheses. `depth_kernel` proves the sum and nonnegativity for every output direction p, the quadratic-form statement of positive semidefinite increments of G C Gᵀ. `Cut.K` takes an observable as its argument. To obtain matrix entries use linear observables and polarization.

The implementation uses orthogonal projection in coordinates scaled by the square roots of weights. `normal_equations` proves the value from any solution of the full table Gram equations. This covers singular feature systems without selecting a particular inverse. It does not construct a Moore–Penrose inverse. `tableT` is indexed by masks on all bits of an encoded table, including cross-example interactions. The original per-input T need not be complete for this purpose.

### 2. Truncation

The first r orders include the constant. `truncation_bounds` proves monotonicity at a fixed cut, with exact recovery at the number s of table bits. `captured` sums the energies of specified output coordinates. For a trace interpretation use the designated orthonormal output coordinates.

`trace_decay` is conditional. Write gᵢ for a centered prediction of output coordinate i given the full table. For b > 1 set Bᵢ = ∑ₐ b^order(a) |ĝᵢ(a)|. If ∑ᵢ Bᵢ² ≤ A times the full trace, the trace missed by truncating at r is at most A b^(−2r) times the full trace. A uniform rate across widths requires common A and b. Budget bounds from a particular architecture remain a research question. `parity_gap` proves independence alone cannot suffice. Under fair independent bits a nonconstant parity of order k has captured energy zero at every r < k and one at full order.

### 3. Selection

`Generated E a` means a is a finite XOR of Hamiltonian masks from E. `selection` proves zero covariance whenever a+b lies outside that span. `no_response` applies this pairwise across the nonzero support of the state and output rows. These results assume uniform base measure on the program cube. A nonuniform prior would have to be analyzed separately or included in the Hamiltonian.

### 4. Perturbative distance and the exact leading derivative

`Reach E k a` means a has a representation using at most k masks, repetitions allowed. Its negation handles infinite distances without a special value. `mixed_distance` proves vanishing of the kth t derivative at zero of the source derivative at x = 0 when every active pair is out of reach. This is a necessary condition for response.

For a sharper test, let W₀(a,b) equal the squared program count when a=b=0 and zero otherwise. The verified recurrence is

    Wₖ₊₁(a,b) = ∑ₑ (−Jₑ) [ Wₖ(a+e,b) + Wₖ(a,b+e) ].
    Dₖ(a,b)   = Wₖ(a+b,0) − Wₖ(a,b).

The subtraction includes the disconnected contribution. At the first nonzero Dₖ, the kth derivative of the covariance is Dₖ divided by the squared program count. To get a Taylor coefficient, divide again by k factorial. For susceptibility, contract Dₖ with T and G **before** testing for zero. `mixed_lead` verifies this rule, including cancellations between pairs. It does not guarantee a nonzero order exists. These are real-valued proof definitions, not an optimized numerical search program.

The examples certify a direct derivative of −1, a mediated second derivative of 2 for a chain, and a zero second derivative at distance two for separate fields. All couplings in these examples are one.

