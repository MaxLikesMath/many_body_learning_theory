## The interaction algebra
Up to this point we have built all of these weird basis objects, tensors, etc. We built them as we needed them to fill specific roles and capture things we care about. Now, we can see how they all kind of arise from a single structured object. Namely, a thing we call the **interaction algebra**. The starting point for this is fairly simple. Let the input space and program space be products of finite sets,

$$
\mathcal X=\prod_{i=1}^{d_x} X_i,
\qquad
\mathcal V=\prod_{j=1}^{d_v} V_j.
$$

An **atom** is one of the coordinates in this decomposition. An **observable** is a real-valued function of whatever system we are studying. Don't worry about exactly what this is for now, it will become clear in a second. We really just want something to stick in the indices we need to use in a second.

Now recall the following equation
$$
U(v,x)=\sum_{\kappa,\alpha}
\widehat G_{\kappa\alpha}
\Psi_\kappa(x)\Phi_\alpha(v)
$$

or, more compactly
$$
\boxed{U(v,x)=\Psi(x)^\top\widehat G\,\Phi(v).}
$$

Out of laziness so we don't have to play additional asymptotic games with bit precision, let's write $\mathcal A_X=\mathbb R^{\mathcal X}$ and $\mathcal A_V=\mathbb R^{\mathcal V}$ for the spaces of all real functions on the two systems. In the finite setting,

$$
\mathcal A=\mathcal A_X\otimes\mathcal A_V
\cong\mathbb R^{\mathcal X\times\mathcal V},
\qquad
E_{\kappa,\alpha}(x,v)=\Psi_\kappa(x)\Phi_\alpha(v).
$$

The tensor product lets us pair any data interaction with any parameter interaction. By adding these products, we can express every joint observable. The products in this basis are separable. Their sum can express an arbitrary dependence between the two systems. If you are unfamiliar with idea of an observable, we can just consider observables as functions of our system that tell us something about how it behaves. $\mathcal A$ is the interaction algebra. However, the raw interaction algebra is not that interesting in some sense until we start looking at how our computations can put structure on it.


There are two initial questions we can ask. First, how many independent functions of the input do we need to describe the behaviour of every program in our program class? Second, how many independent probes of the program space do we need to determine how every program behaves on every possible input? That is, define

$$
\mathcal S_X=\operatorname{span}\{U(v,\cdot):v\in\mathcal V\},
\qquad
\mathcal S_V=\operatorname{span}\{U(\cdot,x):x\in\mathcal X\}.
$$

Luckily our framework immediately gives us that
$$
\boxed{\dim\mathcal S_X=\dim\mathcal S_V
=\operatorname{rank}(\widehat G)=r.}
$$

As a bit of an aside, there is a fun thing we can do inside this algebra. Suppose we have programs $v_1,\ldots,v_n\in\mathcal V$. We can construct a new program $v'$ which simply runs each of these programs and returns a weighted sum of their outputs,

$$
U(v',x)=\sum_{i=1}^n c_iU(v_i,x).
$$

This is a perfectly well-defined computation, assuming we can represent the coefficients and perform the arithmetic. It might require more memory, computational steps, or parameters than the original computational class permits.

We can therefore define an extended program class

$$
\operatorname{Lin}(\mathcal V)
=
\left\{
\big((c_1,v_1),\ldots,(c_n,v_n)\big)
:
n\in\mathbb N,\ v_i\in\mathcal V
\right\},
$$

with the corresponding interpreter defined by the weighted sum above. This together with the previous result tells us that there exist $r$ actual programs $v_1,\ldots,v_r$ from our original computational class such that *every* program in the original class can be expressed as

$$
U(v,x)=\sum_{i=1}^r c_i(v)U(v_i,x).
$$

This tells us that we can decompose the entire computational class into a collection of linearly independent computations, together with a rule for combining them.

### Multiplication in the algebra and intermediary steps
To have an algebra we must have a way to multiply elements. This can be described by a tensor contraction. n $\mathcal A$ we multiply pointwise, $(fg)(x,v)=f(x,v)g(x,v)$. To express it in coordinates, abbreviate a joint index $(\kappa,\alpha)$ by $i$. Define the **structure constants**

$$
D_{ijk}=\mathbb E_{\nu\otimes\mu}[E_iE_jE_k],
\qquad
E_iE_j=\sum_k D_{ijk}E_k.
$$

For arbitrary observables, bilinearity gives

$$
\boxed{
\widehat{(fg)}_k
=(\widehat f\star\widehat g)_k
=\sum_{i,j}\widehat f_i\widehat g_jD_{ijk}.
}
$$

Each pair of incoming modes contributes to output mode $k$ with a signed weight. Different pairs can reinforce or cancel. We called $\star$ a generalized convolution.

One of the most important aspects of the interaction algebra is that it lets us talk about how intermediary computations build up the full computation. Consider our clocked classes, where we write the computation as

$$
g^0(v,x)=x,
$$

$$
g^\tau(v,x)
=
U_\tau(g^{\tau-1}(v,x),v).
$$

Every intermediate variable is itself a function of the original data and program. Consequently, it is also an element of our interaction algebra.

For instance, for the $j$th neuron at layer $\tau$, we can write

$$
\boxed{
g_j^\tau(v,x)
=
\sum_{\kappa,\alpha}
\widehat G^\tau_{j,\kappa\alpha}
\Psi_\kappa(x)\Phi_\alpha(v).
}
$$

This is exactly the same expansion we have been using for the final output, the difference is simply that we have stopped the computation partway through and asked what interactions have been constructed at that point. In this sense **an intermediate variable is a particular collection of interactions between the original data and program atoms.**

Now we get a pretty strong similarity with the idea of [tensor programs](https://arxiv.org/abs/1910.12478). To see what we mean by this, suppose we have two intermediate variables,

$$
a=\sum_i\widehat a_iE_i,
\qquad
b=\sum_j\widehat b_jE_j.
$$

Our program might perform some operation on these variables to produce a new intermediate variable $c$. If it performs addition, we have

$$
c=a+b
$$

and consequently

$$
\widehat c_k=\widehat a_k+\widehat b_k.
$$

If it performs multiplication, we have

$$
c=ab
$$

and consequently

$$
\boxed{
\widehat c_k
=
\sum_{i,j}D_{ijk}\widehat a_i\widehat b_j.
}
$$

We can do this for non-linearities, residual connections, etc. Again, we don't want to work all of these out here in detail, but a table of these are given below:

| Operation | Ordinary computation | Interaction algebra | Effect on interactions |
|---|---|---|---|
| Constant | $c$ | $ce_0$ | Introduces a zeroth-order term |
| Atomic input | $x_j$ | $\widehat x_j$ | Introduces local data modes |
| Atomic parameter | $v_j$ | $\widehat v_j$ | Introduces local program modes |
| Addition | $a+b$ | $\widehat a+\widehat b$ | Combines existing interactions |
| Subtraction | $a-b$ | $\widehat a-\widehat b$ | Combines or cancels interactions |
| Scalar multiplication | $ca$ | $c\widehat a$ | Rescales interactions |
| Multiplication | $ab$ | $\widehat a\star\widehat b$ | Constructs interactions between operands |
| Power | $a^n$ | $\widehat a^{\star n}$ | Repeatedly combines interactions |
| Polynomial | $\sum_n c_na^n$ | $\sum_n c_n\widehat a^{\star n}$ | Combines multiple interaction products |
| Nonlinearity | $\sigma(a)$ | $\sigma_\star(\widehat a)$ | Mixes interactions within a variable |
| Reciprocal | $1/a$ | $\widehat a^{\star-1}$ | Can induce higher-order interactions |
| Division | $a/b$ | $\widehat a\star\widehat b^{\star-1}$ | Couples numerator and inverse denominator |
| Conditional | $ca+(1-c)b$ | $\widehat b+\widehat c\star(\widehat a-\widehat b)$ | Couples branch selection to branch differences |
| Inner product | $\sum_i a_ib_i$ | $\sum_i\widehat a_i\star\widehat b_i$ | Aggregates interaction products |
| Matrix multiplication | $\sum_kA_{ik}B_{kj}$ | $\sum_k\widehat A_{ik}\star\widehat B_{kj}$ | Combines interactions across computational paths |
| Residual connection | $a+f(a)$ | $\widehat a+\widehat{f(a)}$ | Superposes existing and transformed interactions |

#### Neural network interactions
For example, we can write an ordinary feedforward neural network entirely in terms of these operations. Recall that a neural network layer is given by

$$
z_i^{\ell+1}
=
\sum_j W_{ij}^\ell h_j^\ell+b_i^\ell,
$$

$$
h_i^{\ell+1}
=
\sigma(z_i^{\ell+1}).
$$

In the interaction algebra, this becomes

$$
\boxed{
\begin{aligned}
\widehat z_i^{\ell+1}
&=
\sum_j
\widehat W_{ij}^\ell
\star
\widehat h_j^\ell
+
\widehat b_i^\ell,\\
\widehat h_i^{\ell+1}
&=
\sigma_\star(\widehat z_i^{\ell+1}).
\end{aligned}
}
$$

We can therefore think of each layer as performing three operations.

1. **Coupling.** Each weight couples its parameter structure to the interaction structure of an incoming activation.
2. **Aggregation.** The neuron sums the resulting interactions across its incoming connections.
3. **Composition.** The nonlinearity allows the aggregated interactions to interact with one another.

The third operation is particularly interesting because it allows information arriving along different computational paths to participate in a common interaction. Repeating these operations constructs the interaction expansion of the entire network.

### Intermediary states and the subalgebra
Suppose our intermediate state consists of $m$ variables,

$$
g^\tau=(g_1^\tau,\ldots,g_m^\tau).
$$

We might initially think about this state as defining a linear subspace of our interaction algebra,

$$
\mathcal L_\tau
=
\operatorname{span}
\{1,g_1^\tau,\ldots,g_m^\tau\}.
$$

The subsequent computation can also multiply these variables together, apply nonlinearities, and so on. We therefor consider the **subalgebra generated by the intermediate variables**,

$$
\boxed{
\mathcal B_\tau
=
\operatorname{Alg}
\{1,g_1^\tau,\ldots,g_m^\tau\}
\subseteq\mathcal A.
}
$$

This contains the intermediate variables themselves, their products, linear combinations of their products, and so on. This then is **everything that can possibly be determined from the intermediate state alone**, assuming unrestricted subsequent computation.

This gives us a distinction between two things we have previously discussed.

- $\mathcal L_\tau$ describes what is explicitly available to a linear readout.
- $\mathcal B_\tau$ describes everything encoded in the representation, including information requiring nonlinear combinations of its components to recover.

A fun consequence of this is that a particular structure in the data might be completely absent from the individual neuron expansions but present in an interaction between neurons.

One of the nice consequences of this is that **computation defines a sequence of subalgebras**. Suppose we fix the program $v$ for a moment. Then we have

$$
x\longrightarrow g^1(x)
\longrightarrow g^2(x)
\longrightarrow\cdots
\longrightarrow g^T(x).
$$

Every function of $g^{\tau+1}$ is necessarily a function of $g^\tau$, provided the next step only has access to the current state.

Consequently,

$$
\boxed{
\mathcal A_X
\supseteq
\mathcal B_1^{(v)}
\supseteq
\mathcal B_2^{(v)}
\supseteq
\cdots
\supseteq
\mathcal B_T^{(v)}.
}
$$

For the joint data–program description, we obtain the same result by carrying the program along with the intermediate state and defining

$$
\widetilde{\mathcal B}_\tau
=
\operatorname{Alg}\{g^\tau,v\}.
$$

Then

$$
\boxed{
\mathcal A
\supseteq
\widetilde{\mathcal B}_1
\supseteq
\cdots
\supseteq
\widetilde{\mathcal B}_T.
}
$$

### Filtrations
There is something a little bit paradoxical about this result. We have just established that as we move through the computation, the space of things we can possibly determine from the intermediate state can only get smaller (or stay the same), but the interaction order increases. How should we think about this?

Recall that each of our basis elements

$$
E_{\kappa,\alpha}(x,v)
=
\Psi_\kappa(x)\Phi_\alpha(v)
$$

describes an interaction between some collection of data atoms and some collection of program atoms. Let $S_\kappa$ and $S_\alpha$ denote the sets of data and program atoms respectively which participate nontrivially in this interaction.

We can then define the **order** of an interaction in the obvious way by counting the number of participating atoms

$$
\operatorname{ord}(E_{\kappa,\alpha})
=
|S_\kappa|+|S_\alpha|.
$$

We can use this to break our entire interaction algebra up into a collection of vector spaces

$$
\mathcal H_k
=
\operatorname{span}
\left\{
E_{\kappa,\alpha}:
|S_\kappa|+|S_\alpha|=k
\right\}.
$$

Here, $\mathcal H_0$ contains the constant functions, $\mathcal H_1$ contains the individual atomic contributions, $\mathcal H_2$ contains the pairwise interactions, and so on. Since every basis element belongs to exactly one of these spaces, we can rewrite the interaction algebra as the direct product

$$
\mathcal A
=
\bigoplus_{k=0}^{d_x+d_v}
\mathcal H_k.
$$

Now, suppose we are interested in everything we can express using interactions involving *at most* $k$ atoms at a time. We define

$$
\boxed{
\mathcal F_k
=
\bigoplus_{j=0}^k\mathcal H_j.
}
$$

This gives us a nested sequence of vector spaces

$$
\boxed{
\mathcal F_0
\subseteq
\mathcal F_1
\subseteq
\mathcal F_2
\subseteq
\cdots
\subseteq
\mathcal A.
}
$$

This is what is called a **filtration**. The filtration gives us a hierarchy of functions according to how many atoms we need to consider jointly to express them. This structure is interesting because it actually means there is algebraic structure coming from our interactions.

Suppose we have two observables

$$
f\in\mathcal F_i,
\qquad
g\in\mathcal F_j.
$$

When we multiply these two observables together, we multiply each of the interactions appearing in the expansion of $f$ by each of the interactions appearing in the expansion of $g$. Now when combining interactions the resulting interaction must be contained in the union of the supports of the two interactions we started with. Consequently, we have

$$
\boxed{
\mathcal F_i\mathcal F_j
\subseteq
\mathcal F_{i+j}.
}
$$

This property makes our interaction algebra a **filtered algebra**. Now there is a little bit of information we have lost by defining the order of an interaction in this way. For instance, an interaction between five data atoms and one program atom has the same order as an interaction between one data atom and five program atoms. Given that a considerable portion of this series has been dedicated to understanding the relationship between these two systems, it seems a little silly to throw this distinction away. Instead, we can keep track of these two quantities separately. Define

$$
\mathcal H_{p,q}
=
\operatorname{span}
\left\{
E_{\kappa,\alpha}:
|S_\kappa|=p,\,
|S_\alpha|=q
\right\}.
$$

We can then construct what is called a **bifiltration**

$$
\boxed{
\mathcal F_{p,q}
=
\bigoplus_{\substack{i\leq p\\j\leq q}}
\mathcal H_{i,j}.
}
$$

An observable in $\mathcal F_{p,q}$ can be expressed as a sum of interactions each involving at most $p$ data atoms and $q$ program atoms.

The exact same argument we made previously gives us

$$
\boxed{
\mathcal F_{p,q}\mathcal F_{r,s}
\subseteq
\mathcal F_{p+r,q+s}.
}
$$

We now have two directions in which we can construct increasingly complicated interactions. 

Recall that earlier we defined two spaces associated with an intermediate state of our computation,

$$
\mathcal L_\tau
=
\operatorname{span}\{1,g_1^\tau,\ldots,g_m^\tau\}
$$

and

$$
\mathcal B_\tau
=
\operatorname{Alg}\{1,g_1^\tau,\ldots,g_m^\tau\}.
$$

The first tells us what we can extract from our representation with a linear readout, while the second tells us everything we can possibly extract from our representation given unrestricted subsequent computation. It turns out that these actually are essentially two opposite ends of the same filtration.

Suppose we are allowed to multiply together at most $r$ intermediate variables at a time, allowing for repetitions, and take arbitrary linear combinations of the resulting interactions. We can define

$$
\boxed{
\mathcal R_{\tau,r}
=
\operatorname{span}
\left\{
\prod_{j=1}^s g_{i_j}^\tau:
0\leq s\leq r
\right\}.
}
$$

Here we take the empty product to be one. This gives us another filtration

$$
\underbrace{\mathcal R_{\tau,0}}_{\text{Constants}}
\subseteq
\underbrace{\mathcal R_{\tau,1}}_{\mathcal L_\tau}
\subseteq
\mathcal R_{\tau,2}
\subseteq
\cdots
\subseteq
\mathcal B_\tau,
$$

with the same multiplication rule

$$
\boxed{
\mathcal R_{\tau,r}\mathcal R_{\tau,s}
\subseteq
\mathcal R_{\tau,r+s}.
}
$$

Since we are working with finite spaces, there is some finite $r$ for which $\mathcal R_{\tau,r}=\mathcal B_\tau$.

Intuitively, $\mathcal R_{\tau,r}$ tells us everything that can be recovered from the intermediate representation using a polynomial readout of degree at most $r$.

This now lets us talk about how difficult extracting a structure is from a representation. Suppose we fix our program $v$ and consider some observable $f$ of the data such that

$$
f\in\mathcal F_{100}^X\setminus\mathcal F_{99}^X.
$$

That is, expressing $f$ requires us to consider interactions between at least 100 data atoms. Now suppose that at some point in our computation we have

$$
f\in\mathcal R_{\tau,1}^{(v)}.
$$

We have taken something which requires a hundred-body interaction in the original description of our system and made it available as a linear combination of the variables in our intermediate representation.

We can make this a little more precise by defining the **readout degree** of an observable at a particular point in the computation,

$$
\boxed{
d_\tau(f)
=
\min\{r:f\in\mathcal R_{\tau,r}\},
}
$$

where we take $d_\tau(f)=\infty$ if $f\notin\mathcal B_\tau$.

We can now follow a particular observable through the computation and ask how its readout degree changes. An observable might initially require a very high-degree polynomial to recover, become progressively easier to extract, eventually become available to a linear readout, or disappear from the representation entirely.

### The operator perspective
There is another important bit of mathematical machinery we are going to introduce here for future use. We can consider the algebra of linear operators

$$
\mathcal O=\operatorname{End}(\mathcal A).
$$

An element of this algebra is a linear transformation

$$
T:\mathcal A\longrightarrow\mathcal A.
$$

Just as we can expand any observable in the interaction basis, we can expand any linear operator in terms of how it acts on the interaction basis,

$$
TE_j=\sum_i T_{ij}E_i,
$$

where

$$
T_{ij}=\langle E_i,TE_j\rangle.
$$

Consequently,

$$
\boxed{
\widehat{Tf}_i=\sum_jT_{ij}\widehat f_j.
}
$$

We can interpret the entries of this matrix as describing how one interaction contributes to another under the operation.

This gives us two complementary descriptions of our system.

- **The interaction algebra** describes the structures that exist in our system and how they combine.
- **The operator algebra** describes transformations of those structures and how those transformations compose.

Given any observable $f\in\mathcal A$, define the multiplication operator

$$
M_f:\mathcal A\longrightarrow\mathcal A
$$

by

$$
M_fg=fg.
$$

From your existing definition of the structure constants, we immediately have

$$
\boxed{
(M_f)_{kj}=\sum_i\widehat f_iD_{ijk}.
}
$$

Furthermore,

$$
M_fM_g=M_{fg},
$$

and

$$
M_f1=f.
$$

Consequently, we have an injective algebra homomorphism

$$
\boxed{
\mathcal A\hookrightarrow\operatorname{End}(\mathcal A).
}
$$

This is called the *regular representation* of the algebra. The operator algebra means that **we can characterize a structure either by what it is or by how it interacts with every other structure in our system.**

There is also an interesting distinction between these two algebras. Recall that multiplication in our interaction algebra is commutative,

$$
fg=gf.
$$

Consequently, all of our multiplication operators commute,

$$
M_fM_g=M_gM_f.
$$

However, in general, given two operators $T,S\in\mathcal O$, we have

$$
TS\neq ST.
$$

This is a fairly intuitive property we would expect from a description of computation. The order in which we perform operations matters.


### Operators on the filtered interaction algebra

Now, we have spent quite a bit of time constructing a hierarchy of interactions in our algebra. A fairly natural question to ask is how our operators move us through this hierarchy.

Recall that we have the decomposition

$$
\mathcal A=\bigoplus_k\mathcal H_k,
$$

where $\mathcal H_k$ is the space of interactions of order $k$. Let $\Pi_k$ denote the orthogonal projection onto $\mathcal H_k$. That is, given some observable $f$, $\Pi_k f$ simply throws away every interaction in the expansion of $f$ except those of order $k$.

Given an operator $T$, we can then define

$$
\boxed{
T_{i\leftarrow j}
=
\Pi_iT\Pi_j.
}
$$

Intuitively, we isolate the interactions of order $j$, perform our operation, and then look at what interactions of order $i$ we have produced.

Since we can decompose any observable into its constituent interaction orders, we can similarly decompose any operator as

$$
\boxed{
T=\sum_{i,j}T_{i\leftarrow j}.
}
$$

We can also do the exact same thing with our bifiltration,

$$
\boxed{
T_{(p,q)\leftarrow(r,s)}
=
\Pi_{p,q}T\Pi_{r,s}.
}
$$

This lets us distinguish between operations which construct increasingly complicated structures in the data, increasingly complicated structures in the program, and increasingly complicated couplings between the two.

There is a rather nice result we can get almost immediately from this construction.

**Proposition (Locality of multiplication).** Suppose $f\in\mathcal F_r$. Then

$$
\boxed{
\Pi_iM_f\Pi_j=0
\qquad\text{whenever}\qquad
|i-j|>r.
}
$$

*Proof.* Recall that from our filtration we have

$$
\mathcal F_r\mathcal F_j
\subseteq
\mathcal F_{r+j}.
$$

Consequently,

$$
\Pi_iM_f\Pi_j=0
\qquad\text{if}\qquad
i>j+r.
$$

However, notice that with respect to our reference inner product,

$$
\begin{aligned}
\langle g,M_fh\rangle
&=\mathbb E_{\nu\otimes\mu}[gfh]\\
&=\langle M_fg,h\rangle.
\end{aligned}
$$

That is, our multiplication operators are self-adjoint. Consequently,

$$
(\Pi_iM_f\Pi_j)^*
=
\Pi_jM_f\Pi_i.
$$

Applying our previous argument in the opposite direction gives us

$$
\Pi_iM_f\Pi_j=0
\qquad\text{if}\qquad
j>i+r.
$$

Combining these two results gives us the proposition. $\square$

Notice that this is actually a stronger statement than the one we initially obtained from our filtration. Previously, we established that multiplication by an observable of order at most $r$ could increase the interaction order by at most $r$. We now know that it can also only decrease the interaction order by at most $r$.

For example, suppose we multiply some observable consisting entirely of $k$-body interactions by an observable consisting of first-order interactions. The only interactions we can possibly produce are of order

$$
k-1,\qquad k,\qquad k+1.
$$

There is therefore a sort of **locality in the space of interactions**. Even if there is absolutely no notion of spatial locality in our original system, multiplication by low-order observables is local with respect to our hierarchy of interaction orders.

We can make an analogous statement about our bifiltration. If $f\in\mathcal F_{a,b}$, then

$$
\boxed{
\Pi_{p,q}M_f\Pi_{r,s}=0
\quad\text{if}\quad
|p-r|>a
\quad\text{or}\quad
|q-s|>b.
}
$$

One particularly interesting consequence of this is that multiplication by a parameter alone cannot change the data interaction order, and multiplication by a data atom alone cannot change the program interaction order.

Recall our neural network from earlier,

$$
z_i^{\ell+1}
=
\sum_j W_{ij}^\ell h_j^\ell+b_i^\ell.
$$

Assuming each weight is a program atom, we can write the weighted contribution from each incoming neuron as

$$
W_{ij}^\ell h_j^\ell
=
M_{W_{ij}^\ell}h_j^\ell.
$$

Consequently, an interaction of order $(p,q)$ in $h_j^\ell$ can only contribute to interactions of order

$$
(p,q-1),\qquad
(p,q),\qquad
(p,q+1)
$$

through this multiplication, where we ignore orders outside the range of our system.

In fact, if this is a fresh weight which has not participated in the computation up to this point, its nonconstant atomic modes introduce exactly one additional program atom.

This gives us a slightly more precise understanding of what the different parts of our neural network are doing. The linear transformation can introduce new parameter interactions and combine existing contributions, but it cannot construct higher-order data interactions. For that, we need some operation which allows the existing data interactions to interact with one another. In our ordinary feedforward network, this is precisely the role played by the nonlinearity.

### Computation as an operator

There is another particularly important class of operators which we have actually been implicitly using throughout this post.

Suppose we have some computational step

$$
u:Z\longrightarrow Z',
$$

which takes our system from some state $z$ to a new state

$$
z'=u(z).
$$

Now suppose we have some observable $f$ of the new state. We can express this observable entirely in terms of the previous state by simply writing

$$
f(z')=f(u(z)).
$$

This defines an operator called the **pullback operator**, sometimes called a Koopman operator,

$$
\mathcal K_u:\mathbb R^{Z'}\longrightarrow\mathbb R^Z,
$$

given by

$$
\boxed{
\mathcal K_uf=f\circ u.
}
$$

There is something a little bit strange about this operator at first glance. Our computation moves us forward from $Z$ to $Z'$, while our operator takes observables of $Z'$ and moves them backwards to observables of $Z$.

Intuitively, we are asking the following question. If we measure something at the end of a computation, what exactly were we measuring in terms of the original system?

Importantly, we do not need to be able to invert our computation to do this. Our computation can have thrown away an arbitrary amount of information.

Now, suppose $u$ is some horribly complicated nonlinear computation. For any two observables $f,g$ and scalars $a,b$, we have

$$
\begin{aligned}
\mathcal K_u(af+bg)
&=(af+bg)\circ u\\
&=a(f\circ u)+b(g\circ u)\\
&=a\mathcal K_uf+b\mathcal K_ug.
\end{aligned}
$$

Furthermore,

$$
\begin{aligned}
\mathcal K_u(fg)
&=(fg)\circ u\\
&=(f\circ u)(g\circ u)\\
&=(\mathcal K_uf)(\mathcal K_ug).
\end{aligned}
$$

We also trivially have

$$
\mathcal K_u1=1.
$$

Consequently, **an arbitrarily complicated nonlinear deterministic computation induces a linear, multiplication-preserving transformation between our observable algebras.**

That is, every deterministic computational step induces an algebra homomorphism.

There is a small technical distinction here. If the input and output state spaces differ, we are dealing with operators between different observable algebras. When the state space is preserved, these operators belong to the operator algebra we defined previously.

One particularly useful consequence of preserving multiplication is that if we know how a computation transforms a collection of elementary observables, we immediately know how it transforms every interaction constructed from those observables,

$$
\boxed{
\mathcal K_u\left(\prod_i f_i\right)
=
\prod_i\mathcal K_uf_i.
}
$$

In the interaction basis this becomes

$$
\widehat{
\mathcal K_u\left(\prod_i f_i\right)
}
=
\widehat{\mathcal K_uf_1}
\star\cdots\star
\widehat{\mathcal K_uf_n}.
$$

We therefore only need to specify what happens to a generating set of our algebra to determine what happens to the entire algebra.

#### Recovering our intermediate representations

Recall our clocked computation, fixing the program $v$ for simplicity,

$$
x\longrightarrow g^1(x)
\longrightarrow g^2(x)
\longrightarrow\cdots
\longrightarrow g^T(x).
$$

Let $Z_\tau$ denote the state space at time $\tau$, and write

$$
\mathcal A_\tau=\mathbb R^{Z_\tau}
$$

for its observable algebra, with $\mathcal A_0=\mathcal A_X$.

Each computational step induces a pullback operator

$$
\mathcal K_\tau:
\mathcal A_\tau
\longrightarrow
\mathcal A_{\tau-1}.
$$

We therefore have a corresponding sequence of transformations of observable algebras running in the opposite direction,

$$
\mathcal A_X
\xleftarrow{\mathcal K_1}
\mathcal A_1
\xleftarrow{\mathcal K_2}
\mathcal A_2
\xleftarrow{\mathcal K_3}
\cdots
\xleftarrow{\mathcal K_T}
\mathcal A_T.
$$

Given some observable $f$ of the state at time $\tau$, its expression in terms of the original data is simply

$$
\boxed{
f(g^\tau(x))
=
(\mathcal K_1\cdots\mathcal K_\tau f)(x).
}
$$

Now recall that we previously defined $\mathcal B_\tau^{(v)}$ to be everything that could possibly be determined from the intermediate state at time $\tau$.

Well, this is precisely the collection of all observables of that state pulled back to the original input space,

$$
\boxed{
\mathcal B_\tau^{(v)}
=
\operatorname{im}
\left(
\mathcal K_1\cdots\mathcal K_\tau
\right).
}
$$

Our sequence of shrinking subalgebras now follows immediately from the fact that

$$
\operatorname{im}
\left(
\mathcal K_1\cdots\mathcal K_\tau
\mathcal K_{\tau+1}
\right)
\subseteq
\operatorname{im}
\left(
\mathcal K_1\cdots\mathcal K_\tau
\right).
$$

Similarly, let $\mathcal P_{\tau,\leq r}$ denote the space of polynomial observables of the intermediate state of degree at most $r$. We can recover our readout filtration as

$$
\boxed{
\mathcal R_{\tau,r}^{(v)}
=
(\mathcal K_1\cdots\mathcal K_\tau)
\mathcal P_{\tau,\leq r}.
}
$$

So the intermediate subalgebras and readout filtrations we constructed earlier both arise naturally from the action of our computational operators.

### How quickly can a computation construct a representation?

We are now in a position to ask a somewhat more interesting question.

Earlier, we discussed how a computation might take some hundred-body interaction in our original data and make it available to a linear readout in some intermediate representation. Are there any constraints on how quickly a computation can do this?

It turns out that we can get a fairly general result simply by restricting the kinds of operations our computation is allowed to perform at each step.

For simplicity, we will continue to fix our program and suppress the superscript $(v)$.

**Proposition (Rate of reduction in readout degree).** Suppose each intermediate variable at time $\tau+1$ can be expressed as a polynomial of degree at most $b_\tau$ in the intermediate variables at time $\tau$, where $b_\tau\geq1$. That is,

$$
g_i^{\tau+1}\in\mathcal R_{\tau,b_\tau}
$$

for every $i$. Then

$$
\boxed{
\mathcal R_{\tau+1,r}
\subseteq
\mathcal R_{\tau,b_\tau r}.
}
$$

*Proof.* Recall that $\mathcal R_{\tau+1,r}$ consists of linear combinations of products of at most $r$ intermediate variables at time $\tau+1$.

By assumption, each of these variables belongs to $\mathcal R_{\tau,b_\tau}$. Consequently, using our multiplication rule for the readout filtration,

$$
\prod_{j=1}^s g_{i_j}^{\tau+1}
\in
\mathcal R_{\tau,sb_\tau}
\subseteq
\mathcal R_{\tau,rb_\tau}
$$

whenever $s\leq r$. Taking arbitrary linear combinations gives us the result. $\square$

Recall that we defined the readout degree of an observable as

$$
d_\tau(f)
=
\min\{r:f\in\mathcal R_{\tau,r}\}.
$$

Consequently, if we can recover $f$ at time $\tau+1$ using a polynomial of degree $d_{\tau+1}(f)$, we must have been able to recover it at the previous step using a polynomial of degree at most $b_\tau d_{\tau+1}(f)$.

Rearranging gives us

$$
\boxed{
d_{\tau+1}(f)
\geq
\left\lceil
\frac{d_\tau(f)}{b_\tau}
\right\rceil.
}
$$

In other words, the degree of the operations we are allowed to perform places a bound on how quickly we can make a structure accessible.

Iterating this result gives us

$$
\boxed{
d_T(f)
\geq
\frac{d_0(f)}
{\prod_{\tau=0}^{T-1}b_\tau}.
}
$$

Suppose, for instance, that we are allowed to perform operations of degree at most $b>1$ at each step of our computation. If we want some nonconstant observable $f$ to become available to a linear readout, we must have

$$
\boxed{
T\geq
\left\lceil\log_b d_0(f)\right\rceil.
}
$$

Returning to our hundred-body interaction from earlier, suppose our initial representation consists of the individual data atoms, with all their local modes available. If our computation is only allowed to perform quadratic operations at each step, we require at least

$$
\left\lceil\log_2 100\right\rceil=7
$$

steps before this interaction can possibly become available to a linear readout.

Notice also what happens if we restrict ourselves to linear operations. In this case $b_\tau=1$ and consequently

$$
d_{\tau+1}(f)\geq d_\tau(f).
$$

An arbitrarily deep linear network can never make an observable accessible to a lower-degree polynomial readout than it was in the original representation.

There are a couple of important caveats here. First, this is a necessary condition. Simply performing seven quadratic transformations gives us no guarantee whatsoever that we have constructed the particular hundred-body interaction we care about. Second, an unrestricted nonlinearity can have an extremely high polynomial degree on the set of states it encounters. Consequently, this does not immediately give us a useful depth bound for arbitrary neural networks.

What it does give us is a fairly general relationship between the structure we are trying to extract, the operations available to our computational system, and the number of computational steps required to extract it.

### A brief aside about duality

There is one final bit of mathematical machinery worth mentioning here given how much time we have spent throughout this series thinking about distributions over data and programs.

Associated with our algebra $\mathcal A$ is its dual space $\mathcal A^*$, consisting of linear functionals

$$
\omega:\mathcal A\longrightarrow\mathbb R.
$$

We are actually already quite familiar with a particular collection of these objects. Given any probability distribution $\rho$ over our system, we can define a linear functional

$$
\omega_\rho(f)=\mathbb E_\rho[f].
$$

Now suppose we have some computation

$$
u:Z\longrightarrow Z'
$$

and a distribution $\rho$ over the original states. There are two ways we can go about calculating the expected value of some observable $f$ of the resulting system.

First, we can run our computation on the original distribution of states to obtain a new distribution $u_*\rho$, called the *pushforward* of $\rho$, and then take the expectation of $f$.

Alternatively, we can pull our observable back through the computation and take its expectation under the original distribution.

These give us exactly the same answer,

$$
\boxed{
\mathbb E_{u_*\rho}[f]
=
\mathbb E_\rho[\mathcal K_uf].
}
$$

In terms of our linear functionals,

$$
\boxed{
\omega_{u_*\rho}
=
\mathcal K_u^*\omega_\rho.
}
$$

That is, the operator which moves distributions forward through our computation is dual to the operator which moves observables backwards through our computation.

We can therefore study how the statistical structure of our system evolves throughout a computation either by following the distribution of states forward or by following the observables we care about backwards.

Given that a considerable portion of this series has been concerned with how statistical structure in the data becomes reflected in the structure of our programs, we will be making considerably more use of this duality in the future.

## Conclusion

So, we have introduced quite a bit of mathematical machinery here. What have we actually gotten out of it?

One of the things we have been trying to understand throughout this series is how complicated structures in the data become represented within a computational system. We now have three closely related questions we can ask about any particular structure.

1. How many atoms of our original system need to participate jointly to express this structure?
2. How complicated is it to extract this structure from a particular intermediate representation?
3. What operations, and how many computational steps, are required to make this structure accessible?

Our interaction filtration gives us a way of answering the first question. Our readout filtration gives us a way of answering the second. Studying how computational operators act on these filtrations allows us to start answering the third.

Perhaps the most interesting thing about this is that we have a fairly natural way of understanding what it means for a computation to construct a representation.

We might start with some horribly complicated interaction between hundreds of atoms in our original system. Through a sequence of computational steps, this interaction becomes increasingly easy to extract until eventually it might be represented by a single variable in our intermediate state. We can then use this variable as an elementary component in the construction of even more complicated structures.

At the same time, the total amount of information available to us throughout this process can only decrease or remain the same, assuming we have accounted for the entire computational state and fixed the program.

**A computation can therefore construct increasingly complicated representations of its inputs while progressively throwing information away.**

There is also a somewhat broader point worth making here. The fact that we can express an arbitrary finite computation in some basis is hardly surprising. We could have picked any number of bases in which to do this. What makes the interaction basis particularly interesting is that the multiplication rules, the atomic decomposition of our system, and the operations available to our computations collectively impose structure on how interactions can be constructed, transformed and eliminated.

It is this additional structure that allows us to start deriving results about entire classes of computations without needing to work out the details of any particular computation.

Of course, there is still a fairly substantial question we have yet to answer. Given some class of computations capable of constructing an enormous number of possible representations, **why do we end up constructing the particular representations that we do?**

For that, we need to return to learning.