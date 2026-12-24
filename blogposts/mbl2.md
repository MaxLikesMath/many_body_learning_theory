## Introduction

[In the previous post in this series](https://www.lesswrong.com/posts/8P5hrkDo7DXJmz3oP/the-learning-theory-many-body-correspondence-part-1) we built up the simplest foundations for our many-body theory by looking at models whose natural units were bits and the loss was the zero-one loss. At the end of that post we claimed that the construction we gave is sufficiently general and can be applied to models where bits are not the natural smallest unit (and even models where we want to actually treat variables as actual reals). In this post we are going to make this more precise, so in later posts we see can what useful stuff the theory actually gives us.

To get some idea for what we are going to do, let's consider a simple example. Namely, suppose we have a simple linear regression model $y = wx$ which takes in a single scalar $x$ and outputs a single scalar $y$, with $w$ the one learnable parameter. Assume then that our system has finite precision so every value is specified to some finite decimal precision, and let $\delta$ be the smallest value we can represent in our machine. For any scalar our system encodes it as some bit-string in $\{0,1\}^m$. In the previous post, the implied geometry is kind of weird, because $w$ then has $m$ immediate single bit flip neighbors, flipping a single bit could in theory jump $w$ arbitrarily far away, and learning dynamics become very weird and inefficient. This is not what we do in reality. Instead, we know that $w$ inherits a natural metric from $\mathbb{R}$ so it does not have $m$ neighbors, it simply has $2$, those being $w\pm\delta$. This gives us a neighbor graph which is just a line, and then the equivalent of bit descent from the previous post becomes gradient descent on this line. So, how do we use this to generalize the notions from the previous post?

## The atomic basis of learning
Generalizing from the example above, suppose our program is given by $\{0,1\}^n$ bits. Suppose we can partition the $n$ program bits into blocks $B_1, \dots, B_k$ with $|B_i| = b_i$, and write $\Omega_i = \{0,1\}^{B_i}$, so our hypothesis space is $\mathcal{H} = \prod_i \Omega_i$. The idea here is that our blocks represent some type of unit we care about, like a float, an integer, what have you. That is, it is how we have chosen to encode the parameters of our program. So let's suppose each block represents a value in some space $V_i$. Each block then has a **decode map** $v_i : \Omega_i \to V_i$, so we can write the program in the decoded space as $v(p) = (v_1(p_{B_1}), \dots, v_k(p_{B_k}))$.

Note then that we can equip each $V_i$ with a graph $\Gamma_i$ encoding which values count as adjacent. We denote its graph Laplacian as $\Delta_i$. Its eigenpairs $(\lambda_{i,\alpha}, \phi_{i,\alpha})$ are orthonormal in $L^2(V_i, \mu_i)$ ($\mu_i$ is the uniform measure), with $\phi_{i,0} = 1$ and $\lambda_{i,0} = 0$. Now this definition sort of says we equip the space with a geometry of our choosing. There are really 3 natural choices one can make for this geometry and they are actually all meaningfully different.

First is the **parameter space geometry** where we make parameters neighbors based on some norm in the parameter space. Second is the **function space geometry** which actually collapses a lot of stuff by considering distance between the functions the parameters actually compute. Finally, there's the **learning geometry** which is induced by a learning algorithm which tells us what parameters an algorithm perceives as close. We mostly focus on the first here, but these are all valid choices.

Whichever we pick, each block gets a geometry. But how do we get the geometry of the combination of blocks? We are going to give a definition below, then unpack it as what it is saying is likely not immediately obvious.

The **parameter geometry on programs** (resp. function space and learning) is the Cartesian product graph $\Gamma = \Gamma_1 \,\square\, \cdots \,\square\, \Gamma_k$. A move changes one atom's value along one edge of its internal graph. Its Laplacian is $\Delta = \sum_i I \otimes \cdots \otimes \Delta_i \otimes \cdots \otimes I$, with eigenfunctions and eigenvalues
$$\Phi_\alpha(v) = \prod_{i=1}^k \phi_{i,\alpha_i}(v_i), \qquad \Lambda_\alpha = \sum_{i=1}^k \lambda_{i,\alpha_i},$$
for multi-indices $\alpha = (\alpha_1, \dots, \alpha_k)$.

What is this thing? A good chunk of this post is going to be spent unpacking this.

### The graph laplacian
The graph laplacian is both a mathematically simple object and a conceptually weird one. Take a graph, put a number $f(v)$ on every node, and apply $\Delta = \mathrm{Deg} - A$ (degree matrix minus adjacency matrix):

$$(\Delta f)(v) = \sum_{u \sim v} \big(f(v) - f(u)\big) = \deg(v)\,\Big(f(v) - \text{avg of neighbours}\Big).$$

which you can also write it as

$$f^\top \Delta f = \sum_{\text{edges } (u,v)} \big(f(u) - f(v)\big)^2.$$

So it is, in essence, how much the value at that point sticks out from its neighbors. This isn't too bad. What are the eigenstuffs then? Note that a "function on the graph" is just a list of node values, so it's a vector with one entry per node. The function space is every possible way of assigning a value to each node of the graph. Pretending we are in real space for a second, this is:

$$\{\, f : V \to \mathbb{R} \,\} \cong \mathbb{R}^{|V|}.$$

Because $\Delta$ is real and symmetric, the spectral theorem guarantees it has $|V|$ orthonormal eigenvectors. Every function can then be written uniquely as

$$f = \sum_\alpha c_\alpha \phi_\alpha, \qquad c_\alpha = \langle f, \phi_\alpha \rangle.$$

This basis is special, as it is effectively a generalization of the Fourier basis. This basis on special classes of graphs is exactly the Fourier basis but some graphs aren't well-behaved enough for that, but most of the properties of Fourier carry over. Eigenvalues are like frequencies, and the eigenvectors are still essentially just Fourier modes.

### Atomic orbitals
We refer to the $\phi_{i,\alpha}$ as the atomic orbitals of the algorithm. What are these though? The first thing to say is that the orbital $\phi_{i,\alpha}$ is a function $V_i \to \mathbb{R}$, so evaluated at the block's current value it is just a real number. The more useful picture is to take all of a block's orbitals at once, so that each value $v_i$ gets a feature vector
$$\psi_i(v_i) = \big(\phi_{i,0}(v_i),\, \phi_{i,1}(v_i),\, \dots,\, \phi_{i,\lvert V_i\rvert-1}(v_i)\big), \qquad \phi_{i,0} = 1.$$
So this is a change of basis for the blocks into the (pseudo)-Fourier basis given by the neighbor graph.

Now note that each block gets its own vector $\psi_i(v_i)$. The program is their outer product,
$$\Psi(v) = \psi_1(v_1) \otimes \psi_2(v_2) \otimes \cdots \otimes \psi_k(v_k).$$
This is basically the bit-spin trick we did in the previous post, so now every function of the program is linear with respect to this outer-product:
$$f(v) = \sum_\alpha \hat f(\alpha)\, \Phi_\alpha(v) = \big\langle \hat f, \Psi(v) \big\rangle.$$

In the current construction the distribution over parameters is uniform (changing this gives structures which we will examine in coming posts) so for those familiar with quantum mechanics, this is basically a pure product state!

This implies that most of what we did in the previous post carries over directly when we select the correct geometry. However, before moving on we must address two things. First is the loss function, and second is how this relates to instances where we take everything to be earnestly real.

## Beyond the zero–one loss

In the previous post we focused on the zero–one loss on a single output bit. That was a convenient choice because the zero–one loss on a $\pm 1$ output is *affine* in the output, $\ell_a = (1 - \tilde y_a g_a)/2$, and that one fact is behind most of the clean formulas we got. So what actually carries over when we move to a different loss? The short version is that almost all of it survives. If you write the loss in the right coordinates, it splits into a part that is linear in the labels, which behaves exactly like the zero–one loss, and a part that doesn't depend on the labels at all, which is new.

It turns out that most losses we use share a certain structure: they are the negative log-likelihood of an exponential family. As before, write $g_a(v)$ for the output of the program on input $x_a$, except that $g_a$ is now a real number or a vector (truncated to finite precision) rather than a spin. The loss is of exponential-family form if, up to terms depending only on the labels,
$$\ell_a = \mathcal{A}(g_a) - t_a \cdot g_a,$$
for a convex log-partition function $\mathcal{A}$, where $t_a$ is the sufficient statistic of the label $y_a$. In this form $g_a$ is the natural parameter of the family.

Equivalently, $\ell_a$ is a Bregman divergence written in dual coordinates. Taking $\varphi = \mathcal{A}^*$, the convex conjugate, and $\nabla\mathcal{A}(g_a)$ as the mean parameter, we have $D_\varphi\big(t_a, \nabla\mathcal{A}(g_a)\big) = \varphi(t_a) + \mathcal{A}(g_a) - t_a \cdot g_a$, and $\varphi(t_a)$ is the label-only constant we drop. A table below contains the common culprits:

| Loss | Natural parameter $g_a$ | $\mathcal{A}(g)$ | $t_a$ |
|---|---|---|---|
| Squared error | the output | $g^2/2$ | $y_a$ |
| Binary cross-entropy | logit | $\log(1+e^{g})$ | $y_a \in \{0,1\}$ |
| Categorical cross-entropy | logits $g \in \mathbb{R}^K$ | $\log\sum_k e^{g_k}$ | one-hot $y_a$ |
| $\mathrm{KL}(q_a \,\Vert\, \mathrm{softmax}(g_a))$ | logits | $\log\sum_k e^{g_k}$ | target distribution $q_a$ |
| Zero–one on $\pm1$ outputs | the spin output | $1/2$ | $\tilde y_a/2$ |

### Source and self-energy

Define the output table on $g_a$, using the product orbitals and the product measure $\mu = \prod_i \mu_i$ (we will eventually want to change this but for now it is sufficient):
$$G_{a\alpha} = \hat g_a(\alpha) = \langle g_a, \Phi_\alpha \rangle = \mathbb{E}_{v\sim\mu}\big[g_a(v)\,\Phi_\alpha(v)\big], \qquad g_a = \sum_\alpha G_{a\alpha}\Phi_\alpha.$$
This is the direct generalization of $G_{aS} = \hat g_a(S)$, and like it, it is label-free: a property of the model and the inputs only. For $\alpha \neq 0$ it is exactly the covariance $\mathrm{Cov}_\mu(g_a, \Phi_\alpha)$ between the output and the mode $\Phi_\alpha$. (For vector-valued outputs, each $G_{a\alpha}$ is a vector in $\mathbb{R}^K$.) The empirical loss splits as
$$L = \underbrace{-\frac{1}{m}\sum_{a} t_a\cdot g_a}_{L_{\rm src}} \;+\; \underbrace{\frac{1}{m}\sum_{a} \mathcal{A}(g_a)}_{L_{\rm self}}.$$

The source term is our old formalism with $\tilde y_a/2$ replaced by $t_a$:
$$a^{\rm src}_\alpha = -\frac1m\sum_a t_a \cdot G_{a\alpha}, \qquad a^{\rm src} = -\frac1m G^\top t,$$
compared with $a_S = -\frac{1}{2m}\sum_a \tilde y_a G_{aS}$ from before. Same table, same column sums, labels contracted along the data index. The zero–one loss is the case where $\mathcal{A}$ is constant, so $L_{\rm self}$ is a constant and the source term is the whole story.

As in the previous post, we can lay $G$ out as a table with one row per data point and one column per mode $\Phi_\alpha$ (again leaving out the constant column $\alpha = 0$, which only shifts averages). The vertical rules group the columns by inter-atomic order $|\mathrm{supp}(\alpha)|$: first the modes that involve a single atom, then those involving pairs of atoms, and so on.

$$
G \;=\;
\begin{array}{c|ccc|ccc|c}
 & (1,0,\dots,0) & (2,0,\dots,0) & \cdots & (1,1,0,\dots,0) & (2,1,0,\dots,0) & \cdots & \cdots \\
\hline
x_1 & \hat g_1(1,0,\dots,0) & \hat g_1(2,0,\dots,0) & \cdots & \hat g_1(1,1,0,\dots,0) & \hat g_1(2,1,0,\dots,0) & \cdots & \cdots \\
x_2 & \hat g_2(1,0,\dots,0) & \hat g_2(2,0,\dots,0) & \cdots & \hat g_2(1,1,0,\dots,0) & \hat g_2(2,1,0,\dots,0) & \cdots & \cdots \\
\vdots & \vdots & \vdots & & \vdots & \vdots & & \\
x_m & \hat g_m(1,0,\dots,0) & \hat g_m(2,0,\dots,0) & \cdots & \hat g_m(1,1,0,\dots,0) & \hat g_m(2,1,0,\dots,0) & \cdots & \cdots
\end{array}
$$

Each entry $\hat g_a(\alpha)$ says how strongly the output on $x_a$ depends on the mode $\Phi_\alpha$ (for vector-valued outputs, each entry is a vector in $\mathbb{R}^K$). Exactly as before, reading down the columns and contracting with the labels gives the source couplings $a^{\rm src}$, and reading across the rows gives the data coupling, since by orthonormality $\mathrm{Cov}_\mu(g_a, g_b) = \sum_{\alpha \neq 0} G_{a\alpha} \cdot G_{b\alpha}$.

To see that this really is the same object, take every atom to be a single bit. Then $V_i = \{+1, -1\}$, its graph is a single edge, and each atom has exactly one nonconstant orbital, $\phi_{i,1}(s_i) = s_i$. Every $\alpha_i$ is then $0$ or $1$, so $\alpha$ is just the indicator of a set of bits $S$, $\Phi_\alpha = \chi_S$, and the table collapses to the one from the previous post. The only thing that changes in general is that an atom can have many orbitals, so the single-atom block has one column per nonconstant orbital of each atom rather than one column per bit.

## An aside about getting continuous
In a lot of theory work, people work with continuous parameters. But our theory here is very much discrete, but we can actually move to continuous space if we wanted (there are a few ways to do this), but it turns out we don't in general need to do this. The short version is that the continuous picture is the limit of the discrete one as the precision goes to zero. For well-behaved models you never actually need to take that limit, because there is a characteristic scale below which nothing interesting happens.

Let's go back to the single-weight example from the start. With finite precision, $w$ lives on a grid of spacing $\delta$ on some interval $[0, R]$, and its neighbour graph is a path. The path happens to be one of the graphs whose Laplacian we can diagonalize exactly. With grid points $w_j = (j + \tfrac12)\delta$, the orbitals are

$$\phi_\alpha(w_j) = \sqrt{2}\cos(\omega_\alpha w_j), \qquad \omega_\alpha = \frac{\pi \alpha}{R}, \qquad \frac{\lambda_\alpha}{\delta^2} = \frac{4}{\delta^2}\sin^2\!\Big(\frac{\omega_\alpha \delta}{2}\Big) \approx \omega_\alpha^2\Big(1 - \frac{(\omega_\alpha\delta)^2}{12}\Big).$$

So the discrete orbitals are *exactly* the continuum ones, the cosine eigenfunctions of $-d^2/dw^2$, just sampled at the grid points. The only thing the grid changes is the frequencies, and it only changes them appreciably near the grid scale $\omega \sim 1/\delta$. The entries of the table $G_{a\alpha}$ are then just Riemann sums of the corresponding continuum integrals. Because the geometry on programs is a product of the atomic geometries, the same thing happens atom by atom: $\Delta/\delta^2 \to -\nabla^2$ on a box, and the table $G$, the source couplings and the data coupling all converge to their continuum versions. For those with a physics background, this is the usual story of a lattice regularization and its continuum limit, with a UV cutoff at $\pi/\delta$ and an IR cutoff at $\pi/R$. For the exact grid computation see [Strang's paper on the DCT](https://doi.org/10.1137/s0036144598336745). For the much harder case of general graphs converging to continuum Laplacians, which is what you'd want for something like the function-space geometry, see [García Trillos, Gerlach, Hein and Slepčev](https://arxiv.org/abs/1801.10108) and [Calder and García Trillos](https://arxiv.org/abs/1910.13476). However, these get weird for singular models. This would be more of a problem but for reasonably well behaved functions we can kind of avoid this problem.

Recall that in the orbital basis for an output $g$ we have (using the rescaled Laplacian $\Delta/\delta^2$, so that each $\Lambda_\alpha$ has units of frequency squared)

$$\mathcal{E}(g) = \langle g, \Delta g\rangle = \sum_{\alpha \neq 0} \Lambda_\alpha\, \hat g(\alpha)^2, \qquad \mathrm{Var}(g) = \sum_{\alpha\neq 0} \hat g(\alpha)^2.$$

Their ratio defines a length scale, $\xi^2 = \mathrm{Var}(g)/\mathcal{E}(g)$, which is just one over the typical frequency of $g$. A simple inequality then tells you how much of $g$ can live above any cutoff frequency $\omega_c$:

$$\sum_{\Lambda_\alpha > \omega_c^2} \hat g(\alpha)^2 \;\le\; \frac{1}{\omega_c^2}\sum_\alpha \Lambda_\alpha\, \hat g(\alpha)^2 \;=\; \frac{\mathrm{Var}(g)}{(\omega_c \xi)^2}.$$

So at most a fraction $1/(\omega_c\xi)^2$ of the structure sits at frequencies above $\omega_c$. So we can say something is well-behaved in this way when the roughness $\mathcal{E}(g)$ stays bounded as $\delta \to 0$. When that holds, refining the grid only adds modes carrying vanishing weight. Any grid with $\delta \ll \xi$ already gets essentially everything right, and you only need roughly $R/\xi$ orbitals per atom. As a bonus, a frequency cutoff also caps the inter-atomic order: every atom a mode touches contributes at least $(\pi/R)^2$ to $\Lambda_\alpha$, so $\Lambda_\alpha \le \omega_c^2$ forces $|\mathrm{supp}(\alpha)| \le (\omega_c R/\pi)^2$. So as long as our models are reasonably smooth in their real continuous geometry there is some finite truncation which captures basically all the structure we care about.

## Conclusion
We have shown here that our methods from the previous post reasonably extend to most actual models and loss functions of interest in a natural way. In the next post we are going to actually start doing interesting things with this!