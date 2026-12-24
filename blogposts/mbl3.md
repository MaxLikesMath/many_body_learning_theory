## Introduction
In the [first post](https://www.lesswrong.com/posts/8P5hrkDo7DXJmz3oP/the-learning-theory-many-body-correspondence-part-1) of this series we built a many-body expansion of computation, and in [the second](https://www.lesswrong.com/posts/LSujcA9vq3MZjsn3C/the-learning-theory-many-body-correspondence-part-2) we showed that it extends to more or less any model and loss we care about. However, throughout these posts we kind of just ignored a thing which is actually rather important for the theory. In those posts we treated the distribution over programs as uniform, which is fine mathematically but not really the thing we actually care about at the end of the day, as it is not really a natural probability distribution a learner really sees. While the previous posts were sort of just building the foundation, this post starts to build some of the first real results. The best way to think about this post is as describing the basis of a **quantum chemistry-like foundation for computation**.

### The TLDR
This post is a bit dense so we think it's probably beneficial to TLDR it. In the previous posts we treated the the dot product as a uniform average over all programs, which was fine for the purposes of those posts, but doing this basically means we recover structures that aren't tied to a specific program/model instance of interest, which is not really what we want as we are actually concerned with what parts of a model cause what behaviors. To remediate this, we construct a local version by replacing the uniform measure with a local measure concentrated on the program of interest. We then generalize the atomic orbitals from the previous post using a trick where we generalize the graph Laplacian using random walks on a graph. Not all bases are equally useful, though. The natural ones are those where each parameter can move independently of the others. These correspond to product measures, and they allow us to write correlations between parameters in a way that actually respects the natural notion of parameter in our system. This is almost exactly what is done in quantum chemistry where there are many possible ways of representing your basis but the natural ones keep the electrons as independent entities and study the interactions between them.

The natural measure to investigate correlations is the (local) Bayesian posterior, as it tells you how parameters are correlated to encode a function. We then show that if we are operating in a product measure basis, then there exists an overlap matrix $C$ which describes how parameters are correlated under the posterior. There are two natural product measure bases we examine. The first is the marginals of the posterior, which captures every single-parameter statistic exactly so all the correlation sits in how groups of parameters move together (that is, if I move one parameter how other parameters must move to compensate for it). The second is the mean-field (variational Bayes) approximation where each parameter only feels the average effect of all the others which is not exact. This is effectively Hartree-Fock vs. natural orbitals in quantum chemistry. This construction is important for the work that will follow this post.

## Fixing the dot product
Think all the way back to the first post, where in proposition one we had that for each input $x$ and reference program $p_0$ we wrote
$$
G_x(z;p_0) = \sum_{S\subseteq[n]} c_S(x;p_0)\, z_S, \qquad c_S(x;p_0) = \sum_{A\subseteq S}(-1)^{|S|-|A|} f_{p_0\oplus \mathbf 1_A}(x).
$$
The problem was that the monomials $z_S$ were not orthogonal under the uniform dot product, so we moved to spins and took
$$
\hat g(S) = \mathbb E_{s}\big[g(s)\,\chi_S(s)\big]
$$
with the expectation over all $2^n$ programs. However, this is an average over every program, so it has no idea where $p_0$ is. We did this early on because it allowed us to build the basic idea of "orbitals". However, we generally care about the structure of our reference program $p_0$ so we would like something more local that we can investigate to study this. The first thing we need is the following simple definition:

**Definition (Local dot product).** Given a program $p_0$, choose a distribution $\mu_{p_0}$ on $\mathcal H$ concentrated near $p_0$. For any two functions $u, v$ of the program, define
$$
\langle u, v\rangle_{p_0} = \mathbb E_{p\sim\mu_{p_0}}\big[u(p)\,v(p)\big].
$$
 so what we have now are like *fields over parameter space*.

 This is all well and good, but it does mean we have to confront some stuff about the graph Laplacian. In Part 2 the atomic orbitals were eigenfunctions of the graph Laplacian $\Delta_i$, orthonormal under the uniform measure. Now we want them to be orthonormal under a local measure instead, but this is actually not straightforward. $\Delta$ is a symmetric matrix, which means it is self-adjoint with respect to the the standard counting measure type dot product. Its eigenvectors are generally *not* orthogonal under arbitrary measure weighted dot product, so we need to somehow repair the construction to be useful locally.

The trick to this is to consider $\Delta$ as defining a random walk on the graph. That is, if we are walking along the graph we can consider evolving under $e^{-t \Delta}$. That is, let each edge fire at rate 1, so the walker leaves vertex $v$ at total rate $\text{deg}(v)$. Then a distribution $p$ evolves by

$$\frac{d}{dt}p_t = -\Delta\, p_t \quad\Longrightarrow\quad p_t = e^{-t\Delta}p_0,$$

and the expected value evolves by

$$
\mathbb{E}_v[f(X_t)] = e^{-t\Delta}f(v)
$$

It turns out that the important thing about the uniform measure that is important for making it self-adjoint (which is what we want) is that it obeys detailed balance when generating the random walk. That is, as much probability flows from $u$ to $v$ as from $v$ to $u$ (there is no directional current). If we want to generalize this, we pick a local measure $\mu_i$ on $V_i$, concentrated near the atom's reference value $v^0_i$ (its value in $p_0$), and jump rates $q_i(u,v)$ along the edges of $\Gamma_i$ satisfying detailed balance,
$$
\mu_i(u)\,q_i(u,v) = \mu_i(v)\,q_i(v,u).
$$
The generator $(\mathcal L_i f)(u) = \sum_v q_i(u,v)\big(f(u) - f(v)\big)$ is then self-adjoint in $L^2(\mu_i)$, with
$$
\langle f, \mathcal L_i f\rangle_{\mu_i} = \frac12\sum_{u,v}\mu_i(u)\,q_i(u,v)\big(f(u)-f(v)\big)^2.
$$
The eigenfunctions $\phi_{i,\alpha}$ of $\mathcal L_i$ are orthonormal in $L^2(\mu_i)$, with $\phi_{i,0} = 1$, and these are the **local orbitals**. Taking the product measure $\mu_{p_0} = \prod_i \mu_i$ and letting each atom move independently, the generator of the whole program is $\sum_i I\otimes\cdots\otimes\mathcal L_i\otimes\cdots\otimes I$, its eigenfunctions are the products
$$
\Phi_\alpha(v) = \prod_i \phi_{i,\alpha_i}(v_i),
$$
and its eigenvalues are sums. So the construction from Part 2 goes through essentially unchanged.

## Correlations and the posterior
We want to be able to talk about how different parts of the model are coupled in a way which allows them to perform some computation. The (local) Bayesian posterior is that natural measure to start with here. Take a prior $\rho_0$ over decoded programs and condition on the data. For any of the exponential-family losses from Part  (modulo the zero-one loss), the negative log-likelihood of the data is $m L(v)$ so the (tempered) posterior is
$$
\rho(v) = \frac{1}{Z}\,\rho_0(v)\,e^{-\beta m L(v)},
$$
However even if the prior is a nice product measure like $\rho_0 = \prod_i \rho_{0,i}$, the posterior is not. We can see this since $L = \sum_\alpha a_\alpha \Phi_\alpha$ with $a_\alpha = a^{\rm src}_\alpha + a^{\rm self}_\alpha$, so every mode with $|\mathrm{supp}(\alpha)| \ge 2$ mixes the atoms of the system.

The previous section didn't really need the measure to factorize as effectively any measure will have walks on the product graph that satisfy detailed balance with respect to it. For instance we can take $q(v, v^{i\to u}) = c_i(v_i,u)\sqrt{\rho(v^{i\to u})/\rho(v)}$, where $v^{i\to u}$ is $v$ with atom $i$ set to $u$ and $c_i$ is any symmetric edge rate on $\Gamma_i$. The eigenfunctions $\Theta_\kappa$ of such a walk are orthonormal in $L^2(\rho)$. However, we lose the kind of factorization we want as the rate at which atom $i$ moves now depends on where all the other atoms sit, so the pieces of the generator no longer act on separate atoms, and the $\Theta_\kappa$ don't split into products of atomic orbitals. In physics language this is the difference between a non-interacting and an interacting Hamiltonian. Conjugating the generator by $\sqrt\rho$ gives a symmetric operator with ground state $\sqrt\rho$, which is a product state precisely when $\rho$ is a product measure. Importantly they don't carry the multi-index $\alpha$ from the earlier post which tells us exactly which parameters a mode involves, which is ultimately what we want. How then do we deal with this?

## The natural basis measures
To handle this we keep a product basis and simply change the inner product, as this actually will still give us the correlational structure we care about. That is, we pick a product reference measure $\mu = \prod_i \mu_i$, build its local orbitals $\Phi_\alpha$ as in the previous section, and measure everything in $\rho$. This lets us keep whatever the natural notion of a parameter is in our system and measure interactions between them. 

Considering the Bayesian posterior, there are two natural choices of product measure. Let $\mu$ denote the reference product measure. The first choice for this are the **marginals.** Take $\mu_i$ to be the marginal of $\rho$ on atom $i$. This is the product measure minimizing $\mathrm{KL}(\rho\,\Vert\,\mu)$. Every single-atom statistic is then exact. The other option is what we will call the **mean field**. Take $\mu$ to be the product measure minimizing $\mathrm{KL}(\mu\,\Vert\,\rho)$, i.e. the variational Bayes approximation (the classical, Gibbs–Bogoliubov, version of Hartree, applied to the energy $-\log\rho$). We start by looking at the mean field version.

### The Bayesian mean field

First we write out the posterior. For the exponential-family losses of Part 2, each example's likelihood can be written as $p(y_a \mid x_a, v) = c(y_a)\,e^{-\ell_a(v)}$, where $c(y_a)$ depends only on the label. Since $L = \frac1m\sum_a \ell_a$ the likelihood of the whole dataset can be written like $\prod_a p(y_a\mid x_a, v) \propto e^{-mL(v)}$. Tempering by $\beta$ and normalizing gives
$$
\rho(v) = \frac{1}{Z}\,\rho_0(v)\,e^{-\beta m L(v)}, \qquad Z = \sum_v \rho_0(v)\,e^{-\beta m L(v)},
$$
where the label-only constants have been absorbed into $Z$.  With a product prior $\rho_0 = \prod_j \rho_{0,j}$, taking logs turns the prior into a sum over atoms,
$$
\log\rho(v) = \sum_j \log\rho_{0,j}(v_j) - \beta m L(v) - \log Z,
$$
Note as well that $\log Z$ does not depend on $\mu$. We can now expand $\mathrm{KL}(\mu\,\Vert\,\rho) = \mathbb E_\mu[\log\mu - \log\rho]$. Since $\mu$ is a product measure we can factor $\log\mu(v) = \sum_j \log\mu_j(v_j)$. Each $\log\mu_j(v_j)$ and $\log\rho_{0,j}(v_j)$ depends only on $j$, so averaging over $\mu$ integrates out the remaining atoms. The loss keeps the full expectation, and $\log Z$ is a constant. This gives

$$
\mathrm{KL}(\mu\,\Vert\,\rho) = \sum_j \mathbb E_{\mu_j}[\log\mu_j] - \sum_j \mathbb E_{\mu_j}[\log\rho_{0,j}] + \beta m\,\mathbb E_\mu[L] + \log Z.
$$

Now we freeze every factor except $\mu_i$. Because $\mu$ is a product, we can take the expectation of $L$ as a weighted sum like
$$
\mathbb E_\mu[L] = \sum_{v_i}\mu_i(v_i)\,\mathbb E_{\mu_{-i}}[L\mid v_i]
$$
Now we denote
$$
 h_i(v_i) = \log\rho_{0,i}(v_i) - \beta m\,\mathbb E_{\mu_{-i}}[L\mid v_i]
$$
so we can then take
$$
\mathrm{KL}(\mu\,\Vert\,\rho) = \sum_{v_i}\mu_i(v_i)\big[\log\mu_i(v_i) - h_i(v_i)\big] + \text{const}
$$

The physics interpretation of this is like the per-site free energy,

$$
\sum_{v_i}\mu_i(v_i)\big[\log\mu_i(v_i) - h_i(v_i)\big] = \underbrace{\mathbb E_{\mu_i}[-h_i]}_{\text{energy}} \;-\; \underbrace{S[\mu_i]}_{\text{entropy}} = F_i[\mu_i]
$$

So then the term $−h_i$ is the effective single-site potential

$$
-h_i(v_i) = \underbrace{-\log\rho_{0,i}(v_i)}_{\text{on-site potential (prior)}} \;+\; \underbrace{\beta m\,\mathbb E_{\mu_{-i}}[L\mid v_i]}_{\text{mean field from the other atoms}}
$$


Now writing the single site partition function like $Z_i = \sum_u e^{h_i(u)}$ we get $\mathrm{KL}\big(\mu_i \,\Vert\, e^{h_i}/Z_i\big) - \log Z_i$. The KL divergence vanishes only when its two arguments agree, so the best choice of $\mu_i$ (with everything else held fixed is)
$$
\mu_i(v_i) = \frac{1}{Z_i}\,e^{h_i(v_i)} = \frac{1}{Z_i}\,\rho_{0,i}(v_i)\,\exp\!\Big(-\beta m\,\mathbb E_{\mu_{-i}}[L\mid v_i]\Big)
$$
A mean-field fixed point is then simply a product measure $\mu$ where this holds for every $\mu_i$ at once. The KL is not convex over product measures, so there are generally many fixed points, and these generally show up in singular models. It is worth noting that ff the prior is not a product we get $\mathbb E_{\mu_{-i}}[\log\rho_0 \mid v_i]$ in place of $\log\rho_{0,i}$. Below we give a simple proposition which just expands the posterior in the atomic basis we have chosen.

> **Proposition 3 (Mean field absorbs the single-atom couplings).**
> Let $\mu = \prod_i \mu_i$ be a mean-field fixed point for $\rho \propto \rho_0\, e^{-\beta m L}$ with $\rho_0$ a product, and expand $L = \sum_\alpha a_\alpha \Phi_\alpha$ in the local orbitals of $\mu$. Then
> $$
> \rho(v) = \frac{1}{Z'}\,\mu(v)\, e^{-\beta m W(v)}, \qquad W = \sum_{|\mathrm{supp}(\alpha)| \ge 2} a_\alpha\, \Phi_\alpha .
> $$

**Proof:** Every non-constant orbital has mean zero under its atom's measure, so averaging $\Phi_\alpha$ over all atoms except $i$ kills it unless $\mathrm{supp}(\alpha) \subseteq \{i\}$. Hence $\mathbb E_{\mu_{-i}}[L \mid v_i] = a_0 + \sum_{\mathrm{supp}(\alpha) = \{i\}} a_\alpha \Phi_\alpha$, and so $\prod_i \mu_i \propto \rho_0 \exp\big(-\beta m \sum_{|\mathrm{supp}(\alpha)| = 1} a_\alpha\Phi_\alpha\big)$. Dividing $\rho$ by this leaves exactly the $|\mathrm{supp}(\alpha)| \ge 2$ terms. $\blacksquare$

We should go over what this actually says because it is kind of one of the main points here. A local orbital $\phi_{i,\alpha_i}$ is a function of a single parameter. On their own the orbitals are just coordinates for each parameter. A product $\Phi_\alpha$ with $\mathrm{supp}(\alpha) = \{i,j\}$. A product $\Phi_\alpha$ with $\mathrm{supp}(\alpha) = \{i,j\}$ is like a joint relative coordinate. The coefficient $a_\alpha$ is then how posterior relates these two objects. If we write this out in full
$$
\log\rho(v) = \sum_i \log\mu_i(v_i) \;-\; \beta m \sum_{|\mathrm{supp}(\alpha)| \ge 2} a_\alpha\,\Phi_\alpha(v) + \text{const},
$$
Atoms $i$ and $j$ are conditionally independent under the posterior, given all the other atoms, if and only if the coefficient $a_\alpha = 0$ for every $\alpha$ whose support contains both of the atoms $i$ and $j$. So the supports of the nonzero couplings are the edges given by the posterior's interaction graph between parameters. So, even though we use the product basis we can still recover the interaction graph of the posterior.

### Marginals vs. Mean Field
Why start with the mean field case above? Well it turns out that the marginals are sort of the corrections on top of the mean field. Start from Proposition 3, $\rho = \mu\, e^{-\beta m W}/Z'$, and sum out every atom except $i$. Since $\mu$ is a product, $\mu_i$ comes straight out of the sum, and what is left is an average of $e^{-\beta m W}$ over the other atoms. Or, more formally:

> **Proposition 4 (Marginals are corrected mean field).** Let $\mu$ be a mean-field fixed point and $W$ the residual interaction of Proposition 3. Then the posterior marginal of atom $i$ is
> $$
> \rho_i(v_i) = \frac{1}{Z_i'}\,\mu_i(v_i)\;\mathbb E_{\mu_{-i}}\big[e^{-\beta m W}\,\big|\, v_i\big],
> $$
> and expanding in cumulants,
> $$
> \log\rho_i(v_i) = \log\mu_i(v_i) + \sum_{n\ge 2}\frac{(-\beta m)^n}{n!}\,\kappa_n(W\mid v_i) + \text{const},
> $$
> where $\kappa_n(W\mid v_i)$ is the $n$-th cumulant of $W$ under $\mu_{-i}$ with $v_i$ held fixed. There is no $n = 1$ term.

**Proof:** The first line is Proposition 3 summed over $v_{-i}$, and the second is the cumulant expansion of $\log\mathbb E[e^{-\beta m W}]$. For the missing first-order term, every mode in $W$ has $|\mathrm{supp}(\alpha)| \ge 2$, so it touches some atom $j \neq i$, and $\phi_{j,\alpha_j}$ averages to zero under $\mu_j$. So $\mathbb E_{\mu_{-i}}[W\mid v_i] = 0$. $\blacksquare$

So mean field is the zeroth-order term of the marginal. Furthermore, the first correction is second order in the couplings. Grouping the modes of $W$ by what they do on the other atoms and using orthonormality, the second-order term is
$$
\frac{(\beta m)^2}{2}\,\kappa_2(W\mid v_i) = \frac{(\beta m)^2}{2}\sum_{\gamma}\Big(\sum_{\alpha:\ \alpha_{-i} = \gamma} a_\alpha\,\phi_{i,\alpha_i}(v_i)\Big)^2 .
$$
This is non-negative, and it is largest at the values of $v_i$ most strongly coupled to the rest of the program. Those are exactly the values where the other atoms can move to compensate to avoid breaking the algorithm. This also kind of gives some nice intuition on what makes singular models cursed. In a regular model every direction, including every joint one, sharpens at the same rate as $m$ grows, so the couplings tend to fixed partial correlations and mean field misses only an $O(1)$ amount of free energy. In a singular model the posterior keeps spreading along a set of parameters that compensate for one another, and the product measure itself would need to adjust individually along each direction, so you get the higher order corrections there. 

### Atomic correlations
Now that we kind of know what product measures $\mu = \prod_i \mu_i$ are as close to $\rho$ as a product can be, we take one of of these and build the basis $\Phi_\alpha$. Doing this, we then change the inner product to be over the distribution we want, then expand everything in the orbitals of $\mu$. This lets us keep whatever the natural notion of a parameter is in our system and measure how the parameters interact.

Formalizing this, the $\Phi_\alpha$ are still a valid basis for all functions of the program, so the expansion $g_a = \sum_\alpha G_{a\alpha}\Phi_\alpha$ is valid regardless of our choice of measure. We can then build the table $G$ is the same as before (Part 2's $\langle g_a, \Phi_\alpha\rangle_\mu$, computed under the reference). All that really changes that the basis is no longer orthonormal under this dot product. The thing that quantifies how not orthonormal this basis is is the mode covariance
$$
C_{\alpha\alpha'} = \mathrm{Cov}_\rho(\Phi_\alpha, \Phi_{\alpha'}), \qquad \alpha, \alpha' \neq 0,
$$
as this tells us exactly how modes interact/overlap under the posterior. Because of this interaction the data coupling picks up this overlap like
$$
\mathrm{Cov}_\rho(g_a, g_b) = \sum_{\alpha,\alpha' \neq 0} G_{a\alpha}\,C_{\alpha\alpha'}\,G_{b\alpha'}, \qquad K^\rho = G\,C\,G^\top.
$$
If $\rho$ were itself the product $\mu$, then $C = I$ and we would be back to Part 2. The off-diagonal entries of $C$ describe how the posterior mixes modes together. 

To really see what $C$ does is we can treat the modes as random variables. Draw $v\sim\rho$ which gives the vector $\Phi(v) = (\Phi_\alpha(v))_{\alpha\neq 0}$. Each output is then a linear combination of these vectors, $g_a = \sum_\alpha G_{a\alpha}\Phi_\alpha$, so the outputs are a random variable too, and their joint covariance is
$$
 \mathrm{Cov}_\rho\begin{pmatrix}\Phi \\ g\end{pmatrix} = \begin{pmatrix} C & C G^\top \\ G C & G C G^\top \end{pmatrix}, \qquad C_{\alpha\alpha'} = \mathrm{Cov}_\rho(\Phi_\alpha, \Phi_{\alpha'}).
 $$

The top-left block is how the posterior couples parameters, and the bottom-right block, $K^\rho = GCG^\top$, is how it couples data points. The off-diagonal block is the how these two things relate as it is how much each output moves with each mode. The table $G$ does not care about the measure we pick, so all of the correlation structure lives in $C$, and the data coupling is just $C$ pushed forward through $G$. If you have seen Gaussian processes, this might look familiar. $C$ is the covariance over weights, the rows of $G$ are the features, and $K^\rho$ is the kernel they induce.

We can now look quickly at how our choice of product measures differ. With the marginals, if $\alpha$ and $\alpha'$ are both supported on the same single atom $i$, then $C_{\alpha\alpha'} = \mathbb E_{\mu_i}[\phi_{i,\alpha_i}\phi_{i,\alpha'_i}] = \delta_{\alpha\alpha'}$. So the ways in which $C$ differs from the identity involves interactions between least two atoms. With the mean field measure, the single-atom blocks of $C$ are not quite the identity, as each $\mu_i$ feels the other atoms only through their average, so it misses the indirect influence that comes through their correlated fluctuations, and is not quite the true marginal.


## Conclusion
The core idea here we have presented is that if we want to study the interactions between parameters, we construct a product measure that gives us a basis which is as close the orthonormal as possible while retaining our natural notion of parameters, but that allows us to look at a distribution which correlates parameters so we can interpret them. We then showed how this provides such an object via atomic correlations. In the next post, we are going to look at how we can use this ideas to understand intermediary steps in the computation.