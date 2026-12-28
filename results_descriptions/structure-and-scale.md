## Introduction

Suppose I give you a document in which the answer to a question is the first word. I train a model and find that its answer depends on the last word. How surprised should I be?

Let's make the document two words long. Each word can be *red*, *green* or *blue*. We draw the first word uniformly. With probability $p$ we copy it to the second position and otherwise we draw a fresh uniform word. Give the three words the respective scores

$$
u=\sqrt{\frac32}(1,0,-1).
$$

The score has mean zero and variance one. Our target is $f(X)=u(X_1)$. How much signal is there for a program reading $X_2$?

$$
\mathbb E[u(X_2)\mid X_1]=p\,u(X_1),\qquad
\mathbb E[f(X)u(X_2)]=p.
$$

Even if we have an unlimited supply of examples, the second word will look useful. At $p=1$ we could change the answer key to use the second word and nobody looking at the data could tell. At $p=0$ there is another interesting possibility. If every available program reads only the second word, the original answer key and the zero rule give the same posterior.

I want to understand exactly which of these statements we can make when the words are far apart, the program is complicated, and what we measure is a neuron halfway through the computation.

We'll use the tables from [Part 5](../blogposts/mbl5.md) and the idea of eliminating variables from [Part 6](../blogposts/mbl6.md). Proposition numbers here follow the structure and scale notes. The [Lean index](#where-the-proofs-live) at the end tells you which statements you can reuse. The [correspondence review](blog-correspondence.md) checks how each result uses the definitions in the six posts.

## What does changing the answer key do?

> **Definition (Three distributions).** Write $P$ for the actual input law, $\nu$ for a full-support product reference on inputs and $\mu$ for the reference used to expand programs. The prior $\rho_0$ on programs can differ from $\mu$. Each input position can have its own finite alphabet, weights and real orthonormal basis with a constant mode. Write
>
> $$
> \Psi_\kappa(x)=\prod_i\psi_{i,\kappa_i}(x_i),\qquad
> \pi=\mathbb E_P\Psi,\qquad M=\mathbb E_P[\Psi\Psi^\top],\qquad K=M-\pi\pi^\top .
> $$

Recall that a rule and a program output can both be expanded in the input basis,

$$
f(x)=\Psi(x)^\top\hat f,\qquad
g_v(x)=\Psi(x)^\top c(v),\qquad c(v)=\widehat G\Phi(v).
$$

$\Phi$ is our program basis. Fix a collection of intermediate observables $B(v)=T\Phi(v)$. For example, a row of $T$ might describe the coefficient of a particular two-word pattern in the activation of a neuron. We keep this measuring device fixed while we change the answer key.

The label-dependent term in the expected loss is $-\mathbb E_P[f g_v]$. So the vector coupling to $c(v)$ is

$$
s=\mathbb E_P[\Psi f]=M\hat f.
$$

For our two words, the block of $M$ on $u(X_1),u(X_2)$ is $\left(\begin{smallmatrix}1&p\\p&1\end{smallmatrix}\right)$. We put $(1,0)$ into this block and get $(1,p)$ out. We have one coefficient in the rule and two in this part of the learning signal.

> **Proposition 1 (Response to a rule).** Take a Gibbs posterior with $t=\beta m$ and per-input loss $\mathcal A(g)-fg$, up to terms common to the programs. At fixed $P$, the field on program modes is $\widehat G^\top M\hat f$. With $C_s=\operatorname{Cov}_{\rho_s}(\Phi)$,
>
> $$
> \boxed{\frac{\partial\mathbb E_{\rho_s} B}{\partial\hat f^\top}
> =t\,T C_s\widehat G^\top M.}
> $$

**Proof.** Increase coefficient $j$ by $u$. The old weights acquire a factor $\exp(ut\,\mathbb E_P[\Psi_j g_v])$. Differentiating the numerator of the posterior mean inserts the score. Differentiating its denominator subtracts the product of the means. Together these give $t$ times a covariance. Expanding both observables in $\Phi$ gives column $j$ of the displayed matrix. $\square$

Lean proves a real derivative for **each column**. The baseline weights already include the prior, the expected self-energy $\mathbb E_P\mathcal A(g_v)$ and the original labels. A column of $M$ can have many nonzero entries and the response can still vanish. For instance, $C_s$ kills the constant program mode.

> **Proposition 2 (Exactly indistinguishable rules).** For positive prior weights and $t>0$, fix any reference program $v_0$. Two rules induce the same posterior exactly when
>
> $$
> \boxed{\forall v,\quad\langle f-f',g_v-g_{v_0}\rangle_P=0.}
> $$
>
> Equivalently, every nonconstant coordinate of $\widehat G^\top M(\hat f-\hat f')$ vanishes.

**Proof.** Compare the log odds of $v$ against $v_0$ before and after changing the rule. The normalizers cancel, leaving $t$ times the displayed inner product. Conversely, a constant change of score multiplies every weight by the same number. Orthonormality and completeness identify the functions constant in $v$ with the constant basis direction. $\square$

This is an exact statement about the entire distribution on programs. A particular neuron's mean staying fixed is a much weaker observation.

## Which entries can be nonzero?

> **Proposition 3 (Support of the direct signal).** Put $D_{ijk}=\mathbb E_\nu[\Psi_i\Psi_j\Psi_k]$. Then
>
> $$
> M_{ij}=\sum_k D_{ijk}\pi_k,\qquad
> \boxed{s_i=\sum_{j:\hat f_j\ne0}\sum_{k:\pi_k\ne0}D_{ijk}\pi_k\hat f_j.}
> $$

**Proof.** Expand the function $\Psi_i\Psi_j$ under $\nu$ and then take its expectation under $P$. The coefficient at $k$ is precisely the triple product. Multiply by $\hat f_j$ and sum. $\square$

Here is why we have kept the alphabet general. For our three words, $u^2$ has values $(3/2,0,3/2)$. It has a constant part and a nonconstant part. A multiplication rule that always cancelled two copies of the same feature would lose some of the answer. In a product basis the triple product factors over sites. We can use the appropriate multiplication table at each site. A nonzero summand is necessary for a signal, and several summands can cancel.

> **Proposition 4 (Symmetry of the data).** Suppose a permutation of inputs preserves $P$ and acts on the modes by an orthogonal matrix $R$. Then
>
> $$
> R\pi=\pi,\qquad RMR^\top=M,\qquad MR=RM.
> $$
>
> Blocks between inequivalent irreducible representations vanish.

**Proof.** Change variables in each finite sum. Multiplication by $R$ on the right gives the commutation identity. A block respecting both actions has invariant kernel and image. Between irreducibles, a nonzero block would therefore be an isomorphism. $\square$

If every program is invariant we can average the rule over the symmetry group without changing any program's score. Another application is a periodic sequence. If a shift multiplies each of several Fourier features by a phase, their product picks up the product of those phases. The expectation must vanish unless this product is one. A boundary in a real document can spoil this argument.

> **Proposition 5 (Symmetry of the response).** Suppose the symmetry also preserves the prior and acts orthogonally on program modes by $Q$. Assume $\widehat GQ=R\widehat G$, $TQ=UT$ and $Rs=s$. Then the response $J$ in Proposition 1 obeys
>
> $$
> \boxed{UJ=JR.}
> $$

**Proof.** The simultaneous transformation of inputs and programs leaves the output unchanged. Both the self-energy and the source term are invariant. Reindexing the posterior covariance gives $QC_s=C_sQ$. Use $\widehat GQ=R\widehat G$ and orthogonality to move $Q$ through $\widehat G^\top$, then apply Proposition 4. $\square$

A symmetric dataset alone gives us Proposition 4. We need the extra hypotheses to draw conclusions about a layer. Even then a single program drawn from the posterior can be asymmetric.

## How many independent signals can get through?

> **Proposition 6 (Rotary scores).** In a fully rotary head with $r$ two-dimensional blocks, fix the unrotated content of each query–key pair. The matrix with one row per pair and one column per position pair has rank at most $2r$.

**Proof.** For one block, rotating $q$ at $i$ and $k$ at $j$ gives the dot product

$$
(q_1k_1+q_2k_2)\cos(\omega(j-i))
+(q_2k_1-q_1k_2)\sin(\omega(j-i)).
$$

Every row is a linear combination of the same $2r$ functions of displacement. $\square$

If we couple a rule linearly to a score row, projecting the rule onto this span leaves the coupling unchanged. Products of scores can introduce sums of frequencies. In particular, even a square can introduce a new frequency. This rank bound is for fixed content before softmax. It gives no rank bound of $2r$ on the final logits.

> **Proposition 7 (A latent separator).** Suppose two groups of inputs $A,B$ are conditionally independent given a variable $Z$ with $r$ possible values of positive mass. For any finite collections of features on the two sides,
>
> $$
> \boxed{\operatorname{rank}M^{AB}\le r,\qquad
> \operatorname{rank}K^{AB}\le r-1,}
> $$
>
> where the matrices contain cross moments and cross covariances respectively.

**Proof.** Put the conditional means in columns of $U_A,U_B$ and the probabilities of $Z$ in $p$. Independence within each conditional law gives

$$
M^{AB}=U_A\operatorname{diag}(p)U_B^\top,\qquad
K^{AB}=U_A(\operatorname{diag}(p)-pp^\top)U_B^\top .
$$

The middle matrix in the second product kills the all-ones vector. Multiplying on either side cannot increase rank. $\square$

Suppose a document has two possible topics and the two halves are independent once we know its topic. However many questions we ask of each half, the centered cross-covariance has rank at most one. With one topic, the bound is zero.

The same bounds apply after multiplying this channel by $tTC_s\widehat G_A^\top$. A mean-zero perturbation on $B$ sees the centered channel. If every program difference reads only $A$, matching the $r$ conditional means of a rule on $B$ even preserves the **entire posterior**. If a program can read $B$ directly it can bypass this calculation.

## Does a local change stay local?

For a feature that occurs frequently in a document, a large raw moment with another feature can just mean that both occur frequently. We can remove this effect exactly. Perturb the rule by $(\Psi-\pi)^\top u$ and its source changes by $Ku$.

> **Proposition 8 (Locality of a centered response).** Place the indices of the four tables in a common metric space. For $a>0$ let $b_A$ be a uniform bound on $\sum_j |A_{ij}|e^{a d(i,j)}$ for every row $i$. Then
>
> $$
> \boxed{|(tTC_s\widehat G^\top K)_{ij}|
> \le t\, b_T b_{C_s} b_{\widehat G^\top} b_K\,e^{-a d(i,j)}.}
> $$

**Proof.** A contribution through $k$ obeys $e^{a d(i,j)}\le e^{a d(i,k)}e^{a d(k,j)}$. Sum the absolute contributions over $j$ and then over $k$. The row bound for a product is at most the product of the bounds. Repeat and keep the one entry we care about. $\square$

The word *uniform* is doing real work. Every finite table has some finite row bound. To compare longer and longer documents we need to control how these bounds grow. Many small entries in a shell can add up, as we'll see shortly.

## How much structure is there at a given scale?

The order of a pattern counts the participating positions. Its diameter measures how far apart they are. The first two words and the first and last words both form pairs. They can belong to very different distance shells.

> **Proposition 9 (Energy by order and scale).** Write $w=P/\nu$. For each order $k\ge2$ and dyadic shell $2^j\le\operatorname{diam}<2^{j+1}$ let $E_{k,j}$ be the sum of $\pi_\kappa^2$ over the corresponding modes. With minimum site separation one,
>
> $$
> \boxed{\mathbb E_\nu[(w-1)^2]
> =\sum_{\operatorname{order}(\kappa)=1}\pi_\kappa^2
> +\sum_{k\ge2,j\ge0}E_{k,j}.}
> $$

**Proof.** The coefficient of $w$ is $\mathbb E_\nu[w\Psi_\kappa]=\pi_\kappa$. Its constant coefficient is one. Apply Parseval to $w-1$ and group the terms. In Lean we sum over occupied bins, so empty shells require no cutoff. $\square$

For our two words the reference can be the product of the two uniform marginals. On the diagonal $w=1+2p$, and off it $w=1-p$. The left side is $(2p)^2/3+2p^2/3=2p^2$. Why twice the $p^2$ we might have guessed? A three-word vocabulary has **two** orthogonal mean-zero directions. Alongside $u$ we can use $(1,-2,1)/\sqrt{2}$. The copying mechanism transmits both.

A practical detail is that squaring a sample mean introduces a contribution from pairing each example with itself. For $m\ge2$, the estimator

$$
\frac{(\sum_a u_a)^2-\sum_a u_a^2}{m(m-1)}
$$

removes these terms. Its expectation is $\pi^2$ whenever each distinct pair has expected product $\pi^2$. It can be negative on a particular sample. Also, a large shell energy can come from having many modes. The identity says nothing about a power law until we add a hypothesis about the data.

## Growing a longer document

Use our copying experiment on every edge of a balanced $b$-ary tree. Start with a uniform word and let children draw independently given their parent. Read the leaves as a document. A useful property of our example is that the same formula works for every centered vocabulary feature.

More generally, suppose a transition kernel $P_e$ and a real feature $u$ satisfy

$$
\sum_y P_e(x,y)u(y)=\lambda u(x).
$$

In the copying example $\lambda=p$. We'll need $\mathbb E[u^2]=1$ at the common ancestor. These assumptions also cover the independent sign transmission example in the notes.

> **Proposition 10 (The distance that gives a power law).** Suppose two independent descendant branches start at their common ancestor and each runs for $\ell$ steps. For $b>1$ and $0<|\lambda|<1$,
>
> $$
> \boxed{\mathbb E[u(X_i)u(X_j)]
> =\lambda^{2\ell}=(b^\ell)^{-\alpha},\qquad
> \alpha=-\frac{2\log|\lambda|}{\log b}.}
> $$

**Proof.** Conditional on ancestor value $x$, the expected feature at either leaf is $\lambda^\ell u(x)$ by induction. Multiply the two conditional means and average over the ancestor. The remaining identity follows by taking logarithms. $\square$

The quantity $b^\ell$ counts leaves in the smallest common block. Two adjacent words on opposite sides of the root split can have the largest possible block distance. The proof uses repeated transmission with the same eigenvalue. A branching diagram on its own gives no such exponent.

> **Proposition 11 (Two thresholds).** Fix a leaf $i$ in a depth-$L$ tree and put $m_j=\mathbb E[u(X_i)u(X_j)]$, with $m_i=1$. Then
>
> $$
> \begin{aligned}
> \mathcal X_L=\sum_j m_j
> &=1+\frac{b-1}{b}\sum_{\ell=1}^L(b\lambda^2)^\ell,\\
> \mathcal Q_L=\sum_j m_j^2
> &=1+\frac{b-1}{b}\sum_{\ell=1}^L(b\lambda^4)^\ell.
> \end{aligned}
> $$

**Proof.** Subtract the $b^{\ell-1}$ leaves in the previous block from the $b^\ell$ leaves in the next one. Each of those new leaves contributes $\lambda^{2\ell}$ to the first sum and $\lambda^{4\ell}$ to the second. The initial one is the leaf itself. $\square$

Here is how to read the finite bounds Lean gives us. For a ratio $x\ge0$, write $S_L=1+x+\cdots+x^L$. Below one, $S_L\le1/(1-x)$. At one, $S_L=L+1$. Above one, $x^L\le S_L\le x^L x/(x-1)$. The ratios are $b^{1-\alpha}$ and $b^{1-2\alpha}$. Substituting $N=b^L$ gives the following growth rates for fixed $b,\lambda$.

| Statistic | Bounded | Proportional to $\log N$ | Proportional to a power of $N$ |
|---|---|---|---|
| $\mathcal X_L$ | $\alpha>1$ | $\alpha=1$ | $N^{1-\alpha}$ when $\alpha<1$ |
| $\mathcal Q_L$ | $\alpha>1/2$ | $\alpha=1/2$ | $N^{1-2\alpha}$ when $\alpha<1/2$ |

For example, take $b=2$ and $\lambda=4/5$. The two ratios are $1.28$ and $0.8192$. The sum of correlations grows without bound while the sum of their squares stays bounded. Neither calculation proves a reconstruction theorem or a transition in a trained network.

> **Proposition 12 (One leaf as the answer key).** If the conditional label mean is $u(X_i)$, the source at feature $u(X_j)$ is $m_j$. Suppose a shell has between $c r^d$ and $C r^d$ sites, and $a r^{-\alpha}\le |m_j|\le A r^{-\alpha}$ there, with nonnegative constants and $r>0$. Then
>
> $$
> \boxed{c a^2 r^{d-2\alpha}\le\sum_{j\text{ in shell}}m_j^2
> \le C A^2 r^{d-2\alpha}.}
> $$

**Proof.** Sum over the conditional label law first. This replaces the label by $u(X_i)$ and gives the cross moment. Square the pointwise inequalities and count the terms. $\square$

### What reaches the posterior?

Give the learner two programs for each leaf, with logits $\pm a\,u(X_j)$. Let the conditional target mean be $\epsilon u(X_i)$. Assume uniform baseline weights across these $2N$ programs. An even self-energy with identical feature marginals and a uniform prior will do. If the labels are bounded, take $\epsilon$ in a feasible interval around zero.

The two weights at $j$ are proportional to $\exp(\pm ta\epsilon m_j)$. Adding them gives the contribution to the normalizer. Subtracting them and multiplying by $a$ gives the numerator for the expected coefficient. Hence

$$
\mathbb E_{\rho_\epsilon}c_j
=\frac{a\sinh(ta\epsilon m_j)}{\sum_k\cosh(ta\epsilon m_k)},\qquad
\left.\frac{d}{d\epsilon}\mathbb E_{\rho_\epsilon}c_j\right|_0
=\frac{ta^2}{N}m_j.
$$

At zero each leaf has prior probability $1/N$ of being read. This factor is easy to miss. For **any** subset $S$ the squared response there is

$$
\frac{t^2a^4}{N^2}\sum_{j\in S}m_j^2.
$$

Thus, whenever the total is positive, the fraction on distant leaves is exactly their fraction of the source energy. Yet for $|m_j|\le1$ the total squared response is at most $t^2a^4/N$. At fixed $t,a$ it goes to zero. A large fraction of a small response can be a very small number.

## What does it cost to throw something away?

Suppose we have measured an enormous number of small coefficients and would like to keep the largest ones. We need to decide which object we are approximating. Changing a label while keeping the inputs fixed and changing the input frequencies in the training set affect the loss in different ways.

> **Definition (Symmetric posterior cost).** Put
>
> $$
> D_{\rm sym}(p,q)=D_{\rm KL}(p\Vert q)+D_{\rm KL}(q\Vert p).
> $$
>
> We use positive weights on a finite, nonempty program space. One can restrict the program type to the prior support.

> **Proposition 13 (Changing the source).** Put $\delta=s_1-s_0$, $z(v)=\delta^\top c(v)$ and $p_u=\rho_{s_0+u\delta}$. Then
>
> $$
> \begin{aligned}
> D_{\rm sym}(p_1,p_0)
> &=t(\mathbb E_{p_1}z-\mathbb E_{p_0}z)\\
> &=t^2\int_0^1\operatorname{Var}_{p_u}(z)\,du\\
> &\le t^2\|\delta\|_2^2 L ,
> \end{aligned}
> $$
>
> for any common operator norm bound $L$ on $\widehat G C_{s_0+u\delta}\widehat G^\top$ along the segment.

**Proof.** In the two expected log ratios the normalizers cancel. Differentiating $\mathbb E_{p_u}z$ gives $t\operatorname{Var}_{p_u}(z)$. Integrate from zero to one. The variance is the quadratic form of the indicated matrix on $\delta$, which gives the bound. $\square$

This explains why the size of a deleted coefficient can be misleading. A large score common to all programs has variance zero. And a covariance measured at the starting point alone need not bound the variance later on the path.

> **Proposition 14 (How many moments to retain).** Keep the constant and the first $q\ge1$ nonconstant moments in decreasing magnitude to form $w_q$. If $|\pi_{(n)}|\le A n^{-p}$ with $p>1/2$, then
>
> $$
> \boxed{\|w-w_q\|_{L^2(\nu)}
> \le\frac{A}{\sqrt{2p-1}}q^{1/2-p}.}
> $$

**Proof.** Parseval makes the squared error the sum of the omitted squares. For $n>q$, $n^{-2p}\le\int_{n-1}^n x^{-2p}\,dx$. Sum up to the last rank and drop the nonpositive upper-end contribution. Take a square root. $\square$

Lean actually needs the envelope only on omitted coefficients, with distinct ranks in the tail. A rank in this list has no necessary relation to a distance in the document. Also, even though $w_q$ integrates to one it can take negative values.

> **Proposition 15 (Changing the input law).** Keep the rule fixed on the whole space and let $\ell_v=\mathcal A(g_v)-fg_v$. Write $L_w(v)=\mathbb E_\nu[w\ell_v]$, $\Delta L=L_{\widetilde w}-L_w$, $w_u=(1-u)w+u\widetilde w$. If every $\|\ell_v\|_{L^2(\nu)}\le B$, then
>
> $$
> \begin{aligned}
> D_{\rm sym}(\rho[\widetilde w],\rho[w])
> &=t^2\int_0^1\operatorname{Var}_{\rho[w_u]}(\Delta L)\,du\\
> &\le t^2 B^2\|\widetilde w-w\|_{L^2(\nu)}^2 .
> \end{aligned}
> $$

**Proof.** The exponential tilt now has score $-\Delta L$. Linearity of the full risk identifies its path with $w_u$. The sign disappears on taking variance. Cauchy–Schwarz bounds each squared score by $B^2\|\widetilde w-w\|_2^2$, which also bounds its variance. $\square$

In particular, the cost for $w_q$ is at most $t^2B^2 A^2 q^{1-2p}/(2p-1)$. We can evaluate the approximate risk by signed integration because exponentiating a finite real energy still produces a positive weight. Using $w_q$ to sample inputs would require a separate positivity check. This is a rate in retained coefficients. The proof gives no scaling law in the number of parameters or training samples.

## What information must a summary keep?

Let's go back to the two words. Suppose the program outputs are $g_v(X)=h(X_2)+a_v u(X_1)$ where $h$ is the same function in every program. Can we replace every answer key by its conditional average given the first word?

> **Proposition 16 (Preserving the posterior for every rule).** Write $Z=q(X)$ and $\Pi_Z f=\mathbb E_P[f\mid Z]$. Fix $v_0$, positive prior weights and $t>0$. At fixed input law,
>
> $$
> \boxed{
> \begin{aligned}
> &\rho_f=\rho_{\Pi_Z f}\quad\text{for every real rule }f\\
> &\quad\Longleftrightarrow\quad
> g_v-g_{v_0}\text{ is a function of }Z\text{ almost surely for every }v.
> \end{aligned}}
> $$

**Proof.** The residual $f-\Pi_Z f$ is orthogonal to every function of $Z$. Apply Proposition 2 for one direction. For the converse choose the answer key $f=d_v=g_v-g_{v_0}$. The inner product from Proposition 2 becomes

$$
0=\langle d_v-\Pi_Zd_v,d_v\rangle_P
=\|d_v-\Pi_Zd_v\|_{L^2(P)}^2.
$$

Thus $d_v$ agrees with its projection wherever $P$ has positive mass. $\square$

In our example the answer is yes. The common $h(X_2)$ cancels from each difference. Can we also throw away the second word **when we evaluate the program**? That is a different question. For example, with $\mathcal A(g)=g^2/2$ the self-energy contains $a_v\mathbb E[h(X_2)u(X_1)]$, which can depend on the program. When the logits themselves are functions of $Z$, the full risk can be evaluated on the coarse data.

There is also a way of saying how close we are to satisfying the criterion. Put $r_f=(I-\Pi_Z)f$ and $r_v=(I-\Pi_Z)d_v$. Removing the score common to all programs leaves $\langle r_f,r_v\rangle_P$. Applying the variance argument once more gives

$$
D_{\rm sym}(\rho_f,\rho_{\Pi_Z f})
\le t^2\|r_f\|_{L^2(P)}^2\max_v\|r_v\|_{L^2(P)}^2.
$$

If we reveal successively finer summaries ending with $X$, put $f_j=\mathbb E[f\mid Z_j]$. The new information at step $j$ is orthogonal to everything visible at step $j-1$. Consequently

$$
f=f_0+\sum_{j=1}^J(f_j-f_{j-1}),\qquad
\|f\|_P^2=\|f_0\|_P^2+\sum_{j=1}^J\|f_j-f_{j-1}\|_P^2.
$$

A word count can be visible in the very first summary while depending on positions throughout the entire document. So the resolution of a summary and the diameter of a pattern really do measure different things.

## Where the proofs live

Import [`MBL.Scale`](../MBL/Scale.lean) or `MBL`. Names below are relative to `MBL.Scale`. The general [orbital library](../MBL/FiniteBasis.lean) supplies reconstruction, the heterogeneous product and the factorization of its multiplication tensor.

| Proposition | Lean declarations |
|---|---|
| 1 | [`source`, `field`, `response`](../MBL/Scale/Source.lean), [`score_column`, `rule_response`](../MBL/Scale/Consequences.lean) |
| 2 | [`unchanged`, `invisible`](../MBL/Scale/Source.lean), [`same_task`](../MBL/Scale/Coarse.lean) |
| 3 | [`gram_tensor`, `sparse_source`, `support`](../MBL/Scale/Source.lean) |
| 4 | [`data_symmetry`, `forbidden_block`](../MBL/Scale/Symmetry.lean), [`average_invariant`](../MBL/Scale/Consequences.lean), [`phase_selection`](../MBL/Scale/Extensions.lean) |
| 5 | [`posterior_symmetry`, `cov_symmetry`, `response_symmetry`](../MBL/Scale/Symmetry.lean) |
| 6 | [`relative`, `rotary_rank`](../MBL/Scale/Rank.lean), [`projected_score`, `frequency_product`](../MBL/Scale/Extensions.lean) |
| 7 | [`mixture`, `separator`, `centered_channel`, `response_rank`](../MBL/Scale/Rank.lean), [`separator_posterior`, `approximate_response`](../MBL/Scale/Extensions.lean) |
| 8 | [`centered_source`, `Rows.mul`, `locality`](../MBL/Scale/Locality.lean) |
| 9 | [`density_coef`, `parseval`, `order_scale`](../MBL/Scale/Energy.lean), [`higher_order`, `dyadic`](../MBL/Scale/Consequences.lean), [`unbiased`](../MBL/Scale/Extensions.lean) |
| 10 | [`transmission`, `tree_pair`, `block_power`](../MBL/Scale/Tree.lean) |
| 11 | [`shell_count`, `tree_thresholds`, `ratios`, `regimes`](../MBL/Scale/Tree.lean) |
| 12 | [`local_source`, `shell_bounds`](../MBL/Scale/Tree.lean), [`reader_mean`, `reader_derivative`, `reader_energy`, `reader_bound`](../MBL/Scale/Reader.lean) |
| 13 | [`cost_endpoint`, `cost_integral`, `quadratic`, `source_cost`](../MBL/Scale/Cost.lean) |
| 14 | [`discarded`, `power_tail`, `ranked_tail`, `tail_norm`](../MBL/Scale/Energy.lean) |
| 15 | [`risk_path`, `cost_integral`, `risk_change`](../MBL/Scale/Cost.lean), [`truncation_cost`](../MBL/Scale/Consequences.lean) |
| 16 | [`coarse_iff`, `observable_iff`, `coarse_cost`, `coarse_risk`, `hierarchy`](../MBL/Scale/Coarse.lean) |

The proofs use finite sums. Symmetries are checked one group element at a time. Conditional independence enters through product laws. For the tree we work directly with two independent descendant branches and nested blocks of the specified sizes. The asymptotic interpretations above follow from finite bounds uniform in depth. The three-word illustration and the discussion of fitting actual data are explanatory examples.

## Looking forward

[Part 6's layer elimination identity](../MBL/Effective.lean) lets us sum over the later parts of a program. Proposition 16 lets us test which distinctions in the data survive a summary. Do these two ways of eliminating information line up in a learned model?

One experiment would be to perturb the answer key by one nonzero increment $(f_j-f_{j-1})/\|f_j-f_{j-1}\|_P$ at a time and measure the response from Proposition 1 at each layer. Compare the source, the field after removing its constant component, and the resulting change in the neuron. This could tell us where a particular distinction first becomes visible. Whether learning recovers the hierarchy that generated the data remains open.
