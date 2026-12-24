

*Epistemic status: Assuming no major oversights in the math here, the core concept is broadly correct. Much of the math is applying basic concepts from Boolean fourier analysis and many-body physics. This is the first part in what is going to be a multi-part series.*

*LLM usage disclosure: This post is not written or heavily edited by an LLM. LLMs were used in research, to help pick better math notation, and double check calculations. Any math mistakes are my own. Also I think math heavy posts are just more likely to get flagged by the automated LLM detection system because math can sound robotic at times, which is unfortunate.*

## Introduction
Sometimes I feel bad for my colleagues who have to deal with the fact that eventually almost everything I work on becomes some sort of weird many-body problem. Obviously, you work with what you know so having been involved with quantum many-body junk over the years there's some predisposition towards it. That being said, this line of thinking actually did not start with me going "hey, what if I applied ideas from the quantum many-body problem to deep learning?" Instead, it went the other way. Thinking about learning naturally leads one to think about interactions between different pieces of information. [While I have written about this before](https://www.lesswrong.com/posts/NZAcgxszfezg84Chn/data-as-particles-and-mean-field-theory-abound), there is much more one can do by thinking this way. In fact, **many-body interactions are a generically useful description for learning in general.** In particular, we can actually build a pretty general many-body theory of computation and frame learning within this. This post is meant to present the first foundational piece of this. To motivate one actually reading this post, I would like to outline what it is we are going to do here.

1. **Given a hypothesis class $\mathcal{H}$ defined by an interpreter $U$ which takes in programs $p$ and datapoints $x$, each program $p$ can be written as many-body interactions between the bits when running on $x$ as the input.**
2. **For every $U(p,x)$, its many-body expansion can be written in terms of spins instead of bits.**
3. **Using the spin representation, we can show how all the different possible inputs couple to one another through the program $p$ based on how they respond to the changes in the bits/spins of $p$, meaning that $p$ defines a field mediated interaction between inputs.**
4. **From this, we can show that the bit-couplings and data couplings are dual objects**.
5. **We then can show that the difference between local learning (like steepest descent) vs. global methods (finding the global empirical risk minimizer) is matter of the highest degree of bit-correlation your algorithm can see.**
6. **We show that this holds in general given any hypothesis space with a well-defined notion of locality and any notion of local updates on them.**
7. **We relate all this to how locality handles the frequency of terms in the loss.**
8. **Finally, we discuss how the bit picture is effectively a spin generated field.**

This sounds like a lot, but we will see it is all surprisingly natural, and most of it can be done without a ton of sophisticated machinery.

**Author note**: Similar ideas have recently been explored in [Interpretability for Turing Machines](https://arxiv.org/pdf/2609.04661), which shows that tools from singular learning theory can detect algorithmic structure in Turing machines. That work, and the work done here are related, but are rather substantially different. That paper makes a machine's transition table have a degree of probabilistic fuzziness so that every time the machine reads its own instructions it might misread them. They then measure how the loss responds near one particular correct machine under some distribution of possible errors. Here we take the interpreter as a black box, then show that one can build a many-body expansion out of bit flips which turns out to be a spin system with its own natural couplings between parameters and between data points. There are a bunch of other differences as well, especially in the math used, the desired results, etc. but the main conceptual difference is how we handle the machine.

## The many-body expansion of computation
To start with, we want to assume that we have an interpreter $U$, which takes in programs and inputs. There is an important subtlety about this construction which is that we must have that $U(p,x)$ halts. There are different ways to enforce this, such as forcing the machine to halt at some fixed timestep. However, the natural one for learning is to fix the class of possible programs we can have, which creates a hypothesis class $\mathcal{H}$. So, we have an interpreter $U$, a set of programs $p \in \{0, 1 \}^n$ up to some length $n$ and inputs $x\in \{0, 1 \}^m$$ up to some length $m$ such that for all $p$ and $x$ the machine halts. In this case $U$ basically behaves like the "architecture" and $p$ is the set of parameters. However, we should not think of $U$ as fixing something like a neural network architecture. It could be as large as all computationally valid parameter-architecture pairs. In the following, as a shorthand we denote $U(p,x)$ as $f_p(x)$ and dually $F_x(p)$. Further, we denote flipping a bit value as $p^{\oplus j}=p\oplus e_j$.

Now to get the many-body expansion (that is, the expansion which defines bit interaction) we are going to start with a reference program $p_0$. Identify a nearby program with a mutation mask $z\in\{0, 1 \}^n$ by $p=p_0\oplus z$. For each input define
$$
 G_x(z;p_0)=f_{p_0\oplus z}(x).
$$
For $S\subseteq[n]=\{1,\ldots,n\}$, write $z_S=\prod_{j\in S}z_j$, with $z_\varnothing=1$, and let $\mathbf 1_A$ denote the indicator mask of $A\subseteq[n]$. That is, $S$ specifies the bits whose interaction we want to measure and $A$ specifies which bits we actually flip. This distinction matters because of how we construct the many-body/bit expansion. Below we are going to start by presenting it as a proposition and we will explore what it is actually saying and see it's not actually particularly complicated. 


> **Proposition 1 (Exact local interaction expansion).**
> For every input $x$ and program $p_0$, there is a unique collection of coefficients $c_S(x;p_0)$ for each subset $S \subseteq [n]$ such that
>
> $$
> G_x(z;p_0) = \sum_{S \subseteq [n]} c_S(x;p_0)\, z_S \qquad \text{for all } z \in \{0,1\}^n. \tag{6}
> $$
>
> with the coefficients are by
>
> $$
> c_S(x;p_0) = \sum_{A \subseteq S} (-1)^{|S|-|A|}\, f_{p_0 \oplus \mathbf 1_A}(x). \tag{7}
> $$

If you know what Mobius inversion on a boolean subset lattice is, this is a two line proof like "Evaluating 6 at $z=\mathbf 1_B$ yields
$G_x(\mathbf 1_B)=\sum_{S\subseteq B}c_S$. Mobius inversion on the
Boolean subset lattice gives 7, establishing both existence
and uniqueness" but this is bad and not particularly helpful. At first maybe this seems cursed, but it is actually a very simple construction, and kind of dumb. First, we start with our reference program $p_0$, which, for simplicity let's just consider the program given by $0^n$ (though this need not be the case, it just makes it simpler as the actual string and its perturbation correspond in this basis). Denote the output $f_{p_0}(x) = c_0$, which is simply a $0$ or a $1$. Now, suppose we change the bit in the first position $z_1$. If we do this, clearly either the output stays the same, our the output bit flips. Writing this down:
$$
f_{p_0 \oplus z_1}(x) = c_0 + c_1
$$
where $c_1$ is a "correction" that shifts either by $+1, -1$ or 0. Notice then that if we write $c_0 + c_1z_1$ with $z_1 = 1$ if we flip the bit or $0$ otherwise, we can simply plug in for $z_1$ to shift the computation. If we have a second bit that we could perturb we could take $c_0 + c_1z_1 + c_2z_2 + c_{12}z_1 z_2$. If we only perturb the first bit, $c_2z_2 + c_{12}z_1 z_2 = 0$, then if we only perturb the second bit, $c_1z_1 + c_{12}z_1 z_2 = 0$. If we perturb both bits, the only zero terms are ones where the perturbation does nothing. To really hammer home how dumb this is, it is simply the observation that we can always simply add some number to the original output turn it into the thing we want and the binary structure of the program gives us a natural encoding of this.

So we can see that if there are say $n$ different possible bits we can flip, there are $n$ different possible order 1 terms. So the first order "corrections" can be computed off of the expansion:
$$
G_x(p_0, z) = c_0 + \sum_i^n c_i z_i
$$
where only a single $c_n z_n$ is non-zero for a single bit flip. Now if we perturb two bits, then we need to work with the expansion
$$
G_x(p_0, z) = c_0 + \sum_i c_n z_n + \sum_{i,j} c_{i,j} z_i z_j
$$
where two of the first order terms are "active" as well as one second order term.

Continuing in this way we get that the full expansion is

$$
G_x(p_0, z) = c_0 + \sum_{i} c_i\, z_i + \sum_{i<j} c_{ij}\, z_i z_j + \sum_{i<j<k} c_{ijk}\, z_i z_j z_k + \cdots + c_{12\cdots n}\, z_1 z_2 \cdots z_n .
$$

The order-$r$ terms simply enumerate every way of choosing $r$ distinct bits,

$$
\sum_{i_1 < i_2 < \cdots < i_r} c_{i_1 i_2 \cdots i_r}\, z_{i_1} z_{i_2} \cdots z_{i_r},
$$

so the whole expansion is a sum over orders $r = 0, 1, \ldots, n$. These are essentially the "moments" of the computation.


### From bits to spins
So now we have something like a many-body expansion in bits. However, there are some aspects of this expansion that are not ideal, as we shall see. Consider a space of programs with two program bits. Suppose that on some input $x_a$, every program outputs the AND of its two bits. We get the following table:

| program $p$ | $z_1$ | $z_2$ | $z_1 z_2$ | $f_p(x_a)$ |
|---|:-:|:-:|:-:|:-:|
| 00 | 0 | 0 | 0 | 0 |
| 10 | 1 | 0 | 0 | 0 |
| 01 | 0 | 1 | 0 | 0 |
| 11 | 1 | 1 | 1 | 1 |


Now for any two functions $u$ and $v$ of the program we can take the dot product as:

$$
\langle u, v \rangle = \frac{1}{2^n} \sum_{p} u(p)\, v(p) .
$$

Since the perturbations are functions on the program we simply write $\langle z_i,  z_j \rangle$. However, using the monomials as a basis does not give us nice orthogonal components. From the table,

$$
\langle z_1, z_2 \rangle = \tfrac14, \qquad \langle 1, z_1 \rangle = \tfrac12 ,
$$

and in general $\langle z_S, z_T \rangle = 2^{-|S \cup T|}$, which is never zero. Every monomial overlaps with every other, so their coefficients interfere and can't be read as separate amounts, so it becomes very hard to separate effects. However, we can fix this, and the fix actually makes the whole many-body interpretation thing kind of natural because we can put it in ising land.

To do this, we simply recenter each bit 

$$
s_j = (-1)^{p_j} = 1 - 2p_j, \qquad p_j = 0 \mapsto s_j = +1, \quad p_j = 1 \mapsto s_j = -1 .
$$

For those familiar with the Ising model, the re-centring of each variable from $\{0, 1\}$ to $\{+1, -1\}$ is moving us from the world of bits to the world of spins! Doing this means that now $s_j$ is $+1$ for half the programs and $-1$ for the other half, so $\mathbb E[s_j] = 0$. The monomials in the bit picture now become products of spins:

$$
\chi_S(s) = \prod_{j \in S} s_j .
$$


$$
\chi_S = (-1)^{\sum_{j \in S} p_j} .
$$

So now monomial is the parity of a subset of bits, which is much nicer to work in. Furthermore, these monomials are like of sine waves. If we flip a single bit in $S$ then $\chi_S$ flips sign, which is the simplest possible oscillation. A larger $S$ means the function oscillates along more directions, which is essentially the same as having higher frequency. Thus we call the subset $S$ the *frequency*, and $|S|$ the *order*. What we have done here is essentially just employed a fourier transform on boolean functions. Now if we denote the output of the program on a fixed $x$ as $g_x(p_0, z_S) = g(S)$ we can take

$$
\hat g(S) = \langle g, \chi_S \rangle = \mathbb E_s[\, g(s)\, \chi_S(s)\,] .
$$

So $\hat g(S)$ is the *correlation between the output and the parity of the bits in $S$*, averaged over all programs. Going back to our AND table from earlier, we can write out he expansion in bit space. Each coefficient is the average over the four rows of $g$ times the relevant column:

$$
\begin{aligned}
\hat g(\varnothing) &= \tfrac14(1 + 1 + 1 - 1) = \tfrac12, \\
\hat g(\{1\}) &= \tfrac14(1 - 1 + 1 + 1) = \tfrac12, \\
\hat g(\{2\}) &= \tfrac14(1 + 1 - 1 + 1) = \tfrac12, \\
\hat g(\{1,2\}) &= \tfrac14(1 - 1 - 1 - 1) = -\tfrac12 .
\end{aligned}
$$

So

$$
g(s) = \tfrac12 + \tfrac12 s_1 + \tfrac12 s_2 - \tfrac12 s_1 s_2 .
$$
 We call this sort of expansion the Fourier expansion.

### Coupling through the loss
To introduce the loss function write $g_a = g_{x_a}$ for the spin output on input $a$, and $\tilde y_a = (-1)^{y_a}$ for its label as a spin. For simplicity we are going to use the 0-1 loss but this can be replaced with other loss functions, it is simply the natural one when the output is a single bit. On a single sample $x$, we can write the zero–one loss in our spin-monomial basis as:

$$
\ell_a(s) = \mathbb 1\{f_p(x_a) \neq y_a\} = \frac{1 - \tilde y_a\, g_a(s)}{2} .
$$

This says that if the output matches the label, $\tilde y_a g_a = 1$ and the loss is $0$; if not, $\tilde y_a g_a = -1$ and the loss is $1$. Averaging over the data and substituting each $g_a$'s expansion:

$$
L(s) = \frac12 - \frac{1}{2m} \sum_{a=1}^m \tilde y_a \sum_{S} \hat g_a(S)\, \chi_S(s) .
$$

We can then take the expansion $L = \sum_S a_S \chi_S$ (we drop the constant factor), with, for every nonempty $S$,

$$
a_S = -\frac{1}{2m} \sum_{a=1}^m \tilde y_a\, \hat g_a(S) .
$$

 Notice that each data point votes on each interaction term. its vote is how strongly its output depends on the parity $\chi_S$, signed by its label. So data points that agree on a term reinforce it and data points that disagree cancel it.

### The Data Coupling

Up to this point we mostly looked at how parameters couple together, but there is actually a dual to this, given by how parameters induce "field mediated coupling" between datapoints. For each data point $x_a$ and each set of program bits $S$, take 

$$
\widehat G_{aS} = \hat g_a(S) ,
$$

which says how strongly the output on $x_a$ depends on the parity $\chi_S$ of the spins. Notice that we can build a matrix/operator from this. Each row is a datapoint $x_a$ and each column is a set of program bits $S$.

$$
\widehat G =
\begin{array}{c|cccc}
 & \{1\} & \{2\} & \{1,2\} & \cdots \\ \hline
x_1 & \hat g_1(\{1\}) & \hat g_1(\{2\}) & \hat g_1(\{1,2\}) & \cdots \\
x_2 & \hat g_2(\{1\}) & \hat g_2(\{2\}) & \hat g_2(\{1,2\}) & \cdots \\
\vdots & \vdots & \vdots & \vdots &
\end{array}
$$

where we leave out the constant column $S = \varnothing$, which only shifts averages. This is actually a very dumb object, in that it literally just records the outputs of each possible program on the data. However, we can read off a ton of information from this thing. Above we saw how the loss couples parameters through the inner product $\hat g(S)$. We can now look at how the data points themselves get coupled.

Because the parity monomials are an orthogonal basis, the covariance between two outputs over random programs is

$$
K_{ab} = \operatorname{Cov}(g_a, g_b) = \sum_{S \neq \varnothing} \widehat G_{aS}\, \widehat G_{bS} .
$$

Two data points are coupled when their outputs depend on the same parities with the same signs. Keeping only the columns with $|S| = r$ gives the order-$r$ coupling $K^{(r)}_{ab}$, and these add up to the full covariance.

This gives us a duality between parameter coupling and data coupling. First is the the parameter coupling $\widehat G^{\top} \widehat G$ whose $(S, T)$ entry measures how often the interactions between bit sets $S$ and $T$ appear together across the data. We can then take the data coupling $\widehat G\, \widehat G^{\top}$ which is how strongly each pair of datapoints is coupled by the parameters. These must have the same nonzero eigenvalues, since both come from the singular value decomposition of $\widehat G$. This is cool because each singular value pairs a pattern over data points with a pattern over parameter interactions. This is an obvious fact, though I think maybe somewhat underappreciated. 

## Local vs. global learning
How does learning work in this picture? Imagine now we start at some reference program $p_0$, and we want to learn the program which gives the correct outputs given our set of possible inputs. What is the simplest thing we can possibly do to learn? The obvious answer is look at the programs right next to us and move to whichever one is best. However, we need to know what "right next to us" means. This is actually determined by the interpreter and whatever the geometry it puts on programs is. However, for simplicity we start by working with the Hamming distance which is simply the number of bit positions in which the bit string descriptions differ, so the neighbours of $p$ are the $n$ programs we get by flipping a single bit,

$$
\mathcal{N}(p) = \{\, p^{\oplus j} : j \in [n] \,\}.
$$

Starting with the simplest possible case of the zero-one loss we can write the empirical loss as a function of the program like

$$
L(p) = \frac{1}{m}\sum_{a=1}^{m} \mathbb{1}\{f_p(x_a) \neq y_a\}.
$$

Using this we can we can define a very simple learning algorithm.

**Definition (Bit descent).** Starting from $p_0$, iterate

$$
p_{t+1} = \arg\min_{q \in \mathcal{N}(p_t)} L(q),
$$

and stop as soon as no neighbour is strictly better, that is, when $\min_j L(p_t^{\oplus j}) \geq L(p_t)$. Ties are broken by some fixed rule, say the lowest index.


### Interaction order and learning

The main point of this section is actually kind of straightforward. Local versus global learning is really just a question of what order of bit correlation you can see. Bit descent only sees how flipping a single bit changes the loss, which is as local as it gets. Now imagine you could see how flipping every *pair* of bits changes the loss, and move accordingly. That is slightly less local. Keep going to higher and higher orders, and at the top you see everything and can go from the initial point to the minimum in one shot.

To formalize this we take radius-$r$ descent be like a generalized version of bit descent on the radius $r$-ball

$$
\mathcal{N}_r(p) = \{\, p \oplus \mathbf{1}_B : 1 \le |B| \le r \,\},
$$

Bit descent is $r = 1$, but we can in theory search all mutations of a program within radius $r$ and take the best one. Now recall that proposition 1 was stated for the output $f$, but nothing in it actually used anything about $f$ beyond it being a function of the program. This means we can use it for the loss. Taking the current program $p_t$ as the reference, writing $c^L_S(p_t)$ for the local coefficients of $L$ around $p_t$,

$$
L(p_t \oplus \mathbf{1}_B) = \sum_{S \subseteq B} c^L_S(p_t).
$$

The important thing now is that every move in the radius-$r$ ball has $|B| \leq r$, so radius-$r$ descent can use only the coefficients of order at most $r$. This lets us give the following proposition:

**Proposition 2 (Nested local minima).** Let $\mathrm{LocMin}_r$ be the set of programs where radius-$r$ descent stops. Then

$$
\mathrm{LocMin}_1 \supseteq \mathrm{LocMin}_2 \supseteq \cdots \supseteq \mathrm{LocMin}_n = \mathrm{GlobMin}.
$$

**Proof**: Since $\mathcal{N}_{r-1}(p) \subseteq \mathcal{N}_r(p)$, a program with no strictly better neighbour in $\mathcal{N}_r$ has none in $\mathcal{N}_{r-1}$ either. And $\mathcal{N}_n(p)$ is every other program, so having no strictly better neighbour there means it must be a global minimum. $\blacksquare$

Why is this interesting? Well, each order of correlation you can see removes exactly the things that trapped you because you simply couldn't see to high enough order. This should be sort of unsurprising though! Suppose that you know your function is of order $n$ and you have evaluated $L$ on every program. From this you can construct the global empirical risk minimizer, jumping directly into the optimal basin. 

There is one subtlety to address before we move on, which is that radius-$r$ descent naturally puts two things together. Namely, seeing the order-$r$ correlations and moving $r$ bits at a time. These are, strictly speaking, not really the same thing.  Suppose the loss only has terms up to order two. Then the coefficients of order at most two around any single program determine the entire landscape. After $\sum_{k \le 2}\binom{n}{k}$ evaluations you would know the entire landscape, and could in principle jump straight to the global minimum. However radius-2 descent does not do this. It still only moves within the 2-ball and can still get stuck when there are no good moves to make. 

### Bit descent in spins

Now we are going to move from the bit descent picture to the spin descent picture as it lets us write everything out into a nice, neat form. This is straightforward since flipping bit $j$ sends $s_j \mapsto -s_j$, so this negates exactly the parities $\chi_S$ with $j \in S$. So from $L(s) = \sum_S a_S \chi_S(s)$,

$$
L(s^{\oplus j}) - L(s) = -2\sum_{S \ni j} a_S\, \chi_S(s) = -2\, s_j\, h_j(s), \qquad h_j(s) = \sum_{S \ni j} a_S\, \chi_{S \setminus \{j\}}(s).
$$

The quantity $h_j$ is the *local field* on spin $j$. This is the sum of every interaction that spin $j$ feels, with the other spins in each interaction frozen at their current values. A flip lowers the loss exactly when $s_j h_j(s) > 0$. That is, when the spin points against its field. So, local descent is trying to slowly align each spin with the field it feels. For those familiar with Ising models/spin glasses this is kind of what one would expect this. Furthermore, we can actually write this in the familiar many-body Hamiltonian form. For illustration we keep only the terms with $|S| \le 2$, giving

$$
L(s) = a_\varnothing + \sum_i a_i s_i + \sum_{i<j} a_{ij}\, s_i s_j, \qquad h_j(s) = a_j + \sum_{i \neq j} a_{ij}\, s_i.
$$

This is literally a sort of spin glass, and $h_j$ is an external field plus the field produced by every other spin through the couplings $a_{ij}$. Bit descent is then single-spin-flip dynamics. At each step we flip the spin most misaligned with its field, and stop when every spin is aligned. The places it stops are the states where no single flip will decrease the loss/energy anymore. The fact that a spin glass has enormous numbers of these is exactly the rugged landscape problem.

### Beyond Hamming: local descent on any neighbourhood

Nothing about bit descent actually used the fact that the neighbours were given by single bit flips. It just needs a rule saying which programs count as adjacent to which. In a future post we are going to make this a bit more explicit but to see that it is indeed a general construction. We simply let $\mathcal{H}$ be any hypothesis class and pick a neighbourhood map $\mathcal{N} : \mathcal{H} \to 2^{\mathcal{H}}$ (or equivalently a graph on $\mathcal{H}$). The natural way to get thus is from a metric $d$ then taking the ball

$$
\mathcal{N}_r(h) = \{\, h' \in \mathcal{H} : 0 < d(h, h') \le r \,\}.
$$

So we now give the basic definition of local descent:

**Definition (Local descent).** Starting from $h_0$, iterate $h_{t+1} = \arg\min_{h' \in \mathcal{N}(h_t)} L(h')$, stopping when no neighbour is strictly better.

Bit descent is the case $d$ = Hamming, $r = 1$. Unsurprisingly, GD is effectively a type of local learning under this definition. For $\theta \in \mathbb{R}^n$, take a small ball $\mathcal{N}_\epsilon(\theta)$ under some norm (usually $L^2$) $\|\cdot\|$. As $\epsilon \to 0$, the best move in the ball becomes steepest descent with respect to that norm.

### Looking forward
Let's consider what we actually did here. If we put it in more mathy language, let $A$ be the adjacency operator of the Hamming graph, so the graph bit descent walks on $(Au)(s) = \sum_j u(s^{\oplus j})$. Flipping bit $j$ negates $\chi_S$ when $j \in S$ so

$$
A\,\chi_S = (n - 2|S|)\,\chi_S, \qquad \Delta\,\chi_S = 2|S|\,\chi_S \quad \text{where } \Delta = nI - A.
$$

The parities are exactly the eigenfunctions of the graph Laplacian of the hypercube, and the order $|S|$ is literally its frequency. It turns out that this basis actually provides in some sense the most natural basis for studying what it is that an algorithm "knows" about the data. Furthermore actually much more general though than just the Hamming graph. For any neighbourhood graph on $\mathcal{H}$ we can take the eigenbasis of its graph Laplacian as the natural basis. We explore this in a depth in the next post.

