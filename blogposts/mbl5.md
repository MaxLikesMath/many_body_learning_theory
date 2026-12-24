## Introduction
In the first 4 parts of this series we really focused on finding a good basis to write the model in to study the interactions between units, and how this relates to interactions between datapoints. It turns out that we can actually go farther than this and look not just at interactions between entire datapoints, but how parameters in the model encode interactions between components of individual datapoints. That is, before we treated things as telling us how say, changing a parameter jointly changes the behaviour on a picture of a cat and a picture of a dog. We can see what parameters force coupling between them. But, it turns out we can use the same "modes" trick we have been using on the models on the datapoints themselves where each datapoint gets writing as interactions between its internal units (pixels, tokens, etc.) and we can then look for these interactions in our model parameters so we can see that inputs interact because they both share similar internal interactions between their units that activate the model parameters. We formalize all of this below.


## Data as interacting units
In the first two parts of this series we wrote out the program as monomials. Recall that really all we had was a function of two sets of parameters $U(p,x)$ for program $p$ and input $x$. We started with the program because the program space inherits some natural geometry that is important for behaviour. However, while the input space $X$ doesn't strictly always have a natural geometry (for example, consider pictures of dogs that might be far away under a Euclidean metric but are close in some embedding space that better captures their concepts) we can still play the same basis game and write inputs in a frequency basis.

> **Definition (Data units and data modes).** An input is $x=(x_1,\dots,x_D)$ with each $x_j$ in a finite set $X_j$. The $x_j$ are the *data units* (e.g tokens, pixels). Choose a product reference measure $\nu=\prod_j\nu_j$ with full support, and for each unit an orthonormal basis $\psi_{j,0}=1,\psi_{j,1},\psi_{j,2},\dots$ of $L^2(\nu_j)$. The *data modes* are
>
> $$
> \Psi_\kappa(x)=\prod_{j=1}^D\psi_{j,\kappa_j}(x_j),\qquad \operatorname{supp}\kappa=\{j:\kappa_j\neq0\},
> $$
>
> and $\lvert\operatorname{supp}\kappa\rvert$ is the *data order* of the mode, i.e. the number of units the pattern involves.

Let's consider this definition in terms of tokens with a fixed context length. A natural choice then of the product measure comes from using the positional unigram statistics (note that you technically have to smooth it as the product measure must have some non-zero probability for every token at every position). Think of a data mode as asking something like "does this pattern show up more or less than the unigram baseline predicts?" With $\nu$ set to the unigram marginals, we can consider what each of the orders $\kappa$ represents. First, order zero is just a constant. Order one is just a function $\psi_j(x_j)$ on position $j$ that averages to $0$ under that positions unigram frequencies. A mode on $\{i, j\}$ is a product $\psi_i(x_i)\,\psi_j(x_j)$.  It captures only what the pair says beyond what each token says alone, which is basically something like "adjective at $i$ *and* noun at $j$, beyond what the adjective rate and the noun rate predict separately". Order $r$ interactions are patterns over $r$ positions after every lower-order part has been taken out.

In our previous parts we talked about the $G$ table a lot. We can now join our data to the table in this new basis

> **Definition (Joint table).** With $\mu$ the product reference measure on programs and $\Phi_\alpha$ its orbitals (Parts 2 and 3),
>
> $$
> \widehat{G}_{\kappa\alpha}=\mathbb{E}_{x\sim\nu,\;v\sim\mu}\big[\,U(v,x)\,\Psi_\kappa(x)\,\Phi_\alpha(v)\,\big].
> $$

Next we actually get a nice proposition which, to be fair, is somewhat immediate if you have a two parameter function but I think now it has a nice interpretation

> **Proposition 9 (The interpreter is a bilinear form).** For every program $v$ and input $x$,
>
> $$
> U(v,x)=\sum_{\kappa,\alpha}\widehat{G}_{\kappa\alpha}\,\Psi_\kappa(x)\,\Phi_\alpha(v)=\Psi(x)^\top\,\widehat{G}\,\Phi(v).
> $$
>
> In particular, fixing the sample recovers the table of Parts 2–4, $G=\Psi_X\widehat{G}$ with $(\Psi_X)_{a\kappa}=\Psi_\kappa(x_a)$. Fixing the program gives its expansion over input patterns,
>
> $$
> g_v(x)=\sum_\kappa c_\kappa(v)\,\Psi_\kappa(x),\qquad c(v)=\widehat{G}\,\Phi(v).
> $$
>

**Proof:** The products $\Psi_\kappa(x)\Phi_\alpha(v)$ are an orthonormal basis of $L^2(\nu\otimes\mu)$, which is finite dimensional because of finite precision, and $\widehat{G}_{\kappa\alpha}$ is the coefficient of $U$ on it. $\blacksquare$

Proposition 9 is the dual of Part 1. There, fixing an input made the output a sum over program modes. Here, fixing a program makes the output a linear combination of input patterns with coefficients $c(v)=\widehat{G}\Phi(v)$. For the exponential-family losses of Part 2 the output is the natural parameter, so for a classifier

$$
\log\frac{p(y=1\mid x,v)}{p(y=0\mid x,v)}=\sum_\kappa c_\kappa(v)\,\Psi_\kappa(x),
$$

and $c_\kappa(v)$ is literally how much the presence of pattern $\kappa$ moves the log-odds. So every program is a log-linear model over input patterns, and the interpreter decides the coefficients.

The state tensor of Part 4 gets the same extra axis, $\widehat{G}^\tau_{\kappa q\alpha}=\mathbb{E}_{\nu\otimes\mu}[g^\tau_q\,\Psi_\kappa\,\Phi_\alpha]$, where $q$ indexes the entries of the state at time $\tau$. (We write $q$ for the state index because Part 4’s $\nu$ is now the data reference measure, because I am bad at picking symbols) There is a data-side version of Proposition 5.

> **Proposition 10 (Receptive fields).** For a clocked class, let $\mathrm{RF}_\tau(q)$ be the set of units $j$ such that the state entry $g^\tau_q$ depends on $x_j$ for at least one program. Then
>
> $$
> \widehat{G}^\tau_{\kappa q\alpha}=0\qquad\text{unless }\operatorname{supp}\kappa\subseteq\mathrm{RF}_\tau(q).
> $$
>

**Proof:** If $j\in\operatorname{supp}\kappa$ lies outside the receptive field, then $\Psi_\kappa$ contains the factor $\psi_{j,\kappa_j}(x_j)$, which under the product measure $\nu$ is independent of everything else in the expectation and has mean zero. $\blacksquare$

So a pattern cannot show up in a state entry before that entry has read all of the pattern’s units, in the same way that a program mode cannot exist before its atoms have been read. Convolutions, causal masks and local receptive fields all show up as zero blocks of $\widehat{G}^\tau$. Again, this is not some like crazy deep result but is sort of something you would hope the formalism would capture.

## The Data Moments
Now note that we did a similar trick to what we did with programs where the reference $\nu$ is a product measure, but real data has highly correlated structures. In part 3 we dealt with exactly this problem on the program side. There, the posterior is not a product, and the fix was to keep the product basis and put all of the correlation into an overlap matrix $C$. We do the same thing for the data.

> **Definition (Data moment matrix).** Let $P$ be the distribution of inputs. Define
>
> $$
> M_{\kappa\kappa'}=\mathbb{E}_{x\sim P}\big[\Psi_\kappa(x)\,\Psi_{\kappa'}(x)\big],\qquad \pi_\gamma=\mathbb{E}_{x\sim P}\big[\Psi_\gamma(x)\big],
> $$
>
> and for a sample $x_1,\dots,x_m$ the empirical version $\widehat{M}=\tfrac1m\Psi_X^\top\Psi_X$.

So $M$ is just a big matrix of correlations. Each entry is an average, over all the data the world produces, of a product of features of a *single* input. In other words $M$ literally encodes how the parts of a data point co-vary over all possible data points, at every order. Furthermore, if $P$ is the data distribution then $M$ is the inner product of $L^2(P)$ in mode coordinates. That is if $f=\sum\hat f_\kappa\Psi_\kappa$ and $h=\sum\hat h_\kappa\Psi_\kappa$, then $\mathbb{E}_P[fh]=\hat f^\top M\hat h$. Now because $M$ is a matrix you can do all sorts of cool stuff with it, but we are going to push that aside for now.

### Labels

We take a second to see where the data labels enter. Recall from Part 2 that an exponential-family loss has the form $\ell_a=\mathcal{A}(g_a)-\bar{y}_a\,g_a$, up to terms that only depend on the labels. The output $g_a$ is the natural parameter, $\bar{y}_a$ is the sufficient statistic of the label, and $\mathcal{A}$ is the log-partition function (the log of the normalizing constant that turns the model's output into a probability distribution over labels). The derivative $\mathcal{A}'$ maps natural parameters to mean parameters. For squared error it is the identity, for binary cross-entropy it is the sigmoid.

Labels enter through their own spectrum. Define the *label spectrum*

$$
\hat{\bar{y}}_\kappa=\frac1m\sum_{a=1}^m\bar{y}_a\,\Psi_\kappa(x_a),
$$

which is the correlation over the sample between the label statistic and pattern $\kappa$. In the population, write $f^*(x)=\mathbb{E}[\bar{y}\mid x]$ (this is really just the average label under the distribution) for the *label mean*, with spectrum $f^*=\sum_\kappa\hat{f}^{*}_\kappa\Psi_\kappa$. Then since $M$ gives the inner product,

$$
\hat{\bar{y}}\;\longrightarrow\;\mathbb{E}_P\big[\bar{y}\,\Psi\big]=\mathbb{E}_P\big[f^*\,\Psi\big]=M\hat{f}^{*} .
$$

Notice that $\hat{f}^{*}$ lives in *mean* parameters (for a classifier, $f^*(x)$ is a probability), while the program's spectrum $c(v)$ lives in *natural* parameters (a logit). The two coordinate systems are linked by $\mathcal{A}'$. 

> **Proposition 11 (The loss in mode coordinates).** For any exponential-family loss, with $c=c(v)=\widehat{G}\Phi(v)$:
>
> (i) *Exact form.* The empirical loss is $L(v)=-\hat{\bar{y}}^\top c+\frac1m\sum_a\mathcal{A}\big(\Psi(x_a)^\top c\big)$, and the population loss is $-(M\hat{f}^{*})^\top c+\mathbb{E}_P\big[\mathcal{A}(\Psi^\top c)\big]$, up to constants. In particular the source couplings are exactly $a^{\rm src}=-\widehat{G}^\top\hat{\bar{y}}$.
>
> (ii) *Residual spectrum.* The gradient in coefficient space is
>
> $$
> \nabla_c\mathcal L=\mathbb{E}_P\big[(\mathcal{A}'(g_v)-\bar{y})\,\Psi\big]=M\big(\hat m_v-\hat{f}^{*}\big),\qquad m_v=\mathcal{A}'\circ g_v ,
> $$
>
> where $\hat m_v$ is the spectrum of the model's mean prediction. On the sample, the first expression holds with $\mathbb{E}_P$ the sample average.
>
> (iii) *Expansion.* Around any coefficient vector $c_0$ with output $g_0=\Psi^\top c_0$,
>
> $$
> \begin{aligned} \mathcal L(c)={}&\mathcal L(c_0)+\nabla_c\mathcal L(c_0)^\top(c-c_0)+\tfrac12(c-c_0)^\top{M_{\mathcal{A}}}(g_0)\,(c-c_0)\\
> &+\sum_{k\ge3}\frac1{k!}\,\mathbb{E}_P\big[\mathcal{A}^{(k)}(g_0)\,\langle\Psi,c-c_0\rangle^k\big], \end{aligned}
> $$
>
> with the *weighted moment matrix* ${M_{\mathcal{A}}}(g_0)=\mathbb{E}_P\big[\mathcal{A}''(g_0(x))\,\Psi(x)\Psi(x)^\top\big]$.


**Proof:** (i) The source term is $-\frac1m\sum_a\bar{y}_ag_v(x_a)=-\frac1m\sum_a\bar{y}_a\Psi(x_a)^\top c=-\hat{\bar{y}}^\top c$, which agrees with Part 2 because $\frac1mG^\top \bar{y}=\widehat{G}^\top\hat{\bar{y}}$. (ii) Differentiate; then $\mathbb{E}_P[(m_v-f^*)\Psi]=M(\hat m_v-\hat{f}^{*})$ by Proposition 11(i). (iii) Taylor-expand $\mathcal{A}$ pointwise in $g$ and use $g-g_0=\langle\Psi,c-c_0\rangle$. $\blacksquare$

Now the labels enter exactly linearly through $\hat{\bar{y}}=M\hat{f}^{*}$, and the inputs enter through $\mathcal{A}$ evaluated on the program's output.

### The posterior and the output

So far we looked at a single program. Under a posterior $\rho$ the coefficients become random variables with

$$
\mathbb{E}_\rho[c]=\widehat{G}\,\mathbb{E}_\rho[\Phi],\qquad \operatorname{Cov}_\rho(c)=\widehat{G}\,C\,\widehat{G}^\top ,
$$

where $C$ is the mode covariance of Part 3. The mean says which input patterns the model relies on on average given the posterior. The covariance says which pattern weights are still uncertain/ which trade off against each other.  By Proposition 11(i) the posterior is

$$
\rho(v)\;\propto\;\rho_0(v)\exp\!\Big(-\beta m\Big[\tfrac1m\textstyle\sum_a\mathcal{A}\big(\Psi(x_a)^\top\widehat{G}\Phi(v)\big)-\hat{y}^\top\widehat{G}\,\Phi(v)\Big]\Big),
$$

so given the architecture, the dataset reaches the posterior through the label spectrum $\hat{y}$ and the empirical distribution of the input features $\Psi(x_a)$. So we get something like

$$
\underbrace{(\text{inputs},\ \hat{y}\,)}_{\text{data structure}}\ \xrightarrow{\ \text{likelihood through }\widehat{G}\ }\ \underbrace{\rho,\ C}_{\text{posterior}}\ \xrightarrow{\ \widehat{G}\ }\ \underbrace{\text{distribution over }c}_{\text{which patterns set the output}} .
$$

## How does the structure in the data get into the program?

There is actually quite a bit going on in the first arrow in the relationship. Let's go back to our example with tokens and suppose we know that adjectives tend to be followed by nouns. What, if anything, does this tell us about the relationship between two weights in a neural network trained on this data? Well, presumably we need to know what the weights do. This is exactly the thing we spent the last four posts constructing the $G$ table to tell us.

Suppose we give the model some text and ask it whether the next token is going to be “is” or “are” (assume for now these are the only two possibilities). Write $\bar y=1$ for “is” and $\bar y=0$ for “are”. If $g$ is the log-odds of “is”, then the cross-entropy loss on one example is

$$
\ell(g,\bar y)=\log(1+e^g)-\bar y g,\qquad p=\sigma(g).
$$

Where $\sigma$ is the sigmoid function. Now imagine that we have two knobs on the model. Turning the first changes the logit according to whether there is an adjective at position $i$. Turning the second does the same thing for a noun at position $i+1$. To keep this simple assume we can tell the part of speech from the token alone. Take the indicators for these two things, subtract their respective unigram frequencies and call the results $A(x)$ and $B(x)$. Starting from some program $v_0$ with output $g_0$, we have

$$
g_{s,t}(x)=g_0(x)+sA(x)+tB(x).
$$

How would we check if these parameters interact? Well, suppose we are trying to figure out which way to change the second parameter to decrease the loss, and we decide to see how it reacts if we change the first one.  Writing this down mathematically we get the first derivative

$$
\frac{\partial\mathcal L}{\partial t}
=\mathbb E[(p_{s,t}(x)-\bar y)B(x)],
\qquad p_{s,t}=\sigma(g_{s,t}).
$$

To see how fast this changes we differentiate once more and evaluate at the starting prediction $p_0=\sigma(g_0)$,

$$
\left.\frac{\partial^2\mathcal L}{\partial s\,\partial t}\right|_{s=t=0}
=\mathbb E_P[p_0(x)(1-p_0(x))A(x)B(x)].
$$

Suppose the model starts off guessing “is” and “are” with equal probability on every input. Then this is just

$$
\frac14\big[P(E\cap N)-P(E)P(N)\big],
$$

where $E$ is the event that we have an adjective at $i$ and $N$ the event that we have a noun at $i+1$. **The rate at which one parameter changes the gradient on the other is, in this case, a quarter of the covariance between two things in the text.**

Now let the model learn for a bit. Suppose it has figured out that the sequence “the very small dogs” is generally followed by “are” in our dataset. If it puts probability $0.01$ on “is”, the factor multiplying $A(x)B(x)$ for this example has gone from $0.25$ to $0.0099$. The adjective and the noun are still there. What has changed is how much moving the first parameter affects the pressure on the second one.

Incidentally, we get exactly the same factor if the model is very confidently *wrong*. If the answer is “are” and the model puts probability $0.99$ on “is”, the derivative of the loss with respect to the logit is $0.99$. We can have a very large incentive to change a prediction even when the incentive itself changes very slowly.

Recall that fixing the input in Proposition 9 gives us the old $G$ table. Write

$$
G_\alpha(x)=\sum_\kappa\widehat G_{\kappa\alpha}\Psi_\kappa(x),
\qquad
g_v(x)=\sum_\alpha G_\alpha(x)\Phi_\alpha(v).
$$

The function playing the role of $A(x)$ is just column $\alpha$ of $G$. Write $z=\Phi(v)$ and for a second allow ourselves to turn the $z_\alpha$ independently. Substituting $c=\widehat G z$ in Proposition 11(i), we get the population loss

$$
\mathcal L(z)=-h^\top z+\mathbb E_P\left[
\log\left(1+\exp(\Psi^\top\widehat G z)\right)\right],
\qquad h=\widehat G^\top M\hat f^*.
$$

There is our source term from Part 2. It's linear in $z$, so when we differentiate twice all that survives is the self-energy. Doing the same calculation as before for every pair of columns gives

$$
\begin{aligned}
J_{\alpha\alpha'}(v_0)
&=\left.\frac{\partial^2\mathcal L}{\partial z_\alpha\,\partial z_{\alpha'}}\right|_{z=\Phi(v_0)}\\
&=\mathbb E_P[p_0(1-p_0)G_\alpha(x)G_{\alpha'}(x)]\\
&=\sum_{\kappa,\kappa'}\widehat G_{\kappa\alpha}
\big[M_{\mathcal A}(g_0)\big]_{\kappa\kappa'}
\widehat G_{\kappa'\alpha'}.
\end{aligned}
$$

So the weighted moment matrix we introduced in Proposition 11(i) gives us the coupling

$$
\boxed{J(v_0)=\widehat G^\top M_{\mathcal A}(g_0)\widehat G},
\qquad
M_{\mathcal A}(g_0)=\mathbb E_P[p_0(1-p_0)\Psi\Psi^\top].
$$

When the model is guessing uniformly between the two tokens, $M_{\mathcal A}(g_0)=M/4$. More generally we can read the expression for $J$ from right to left. Pick a program mode. Because $\widehat G$ is effectively the coupling between data points and modes of the parameter field the rightmost $\widehat G$ tells you which input patterns this mode contributes to. The middle matrix $M_{\mathcal A}(g_0)$ is the loss-weighted coupling matrix between modes of the data. It tells you which of those patterns occur together, weighted by how sensitive the current prediction is to changes in the logit. The leftmost $\widehat G^\top$ then tells us which program modes contribute to these resulting input patterns, and how strongly. In this way, two program modes can interact through the statistical structure of the data, even if they contribute to entirely different input patterns. Note that this is a local construction.

### A small language model
In the previous post we talked about defining circuits/features and here we are going to look at how we can do this. To start with however, we are going to build an example. Suppose we train a model to predict the next token given a context of length four. We are going to have a pretty limited vocabulary. At the first position we get either “this” or “these”, at the second “cat” or “cats”, at the third “that” or “those” and at the fourth “dog” or “dogs”. For simplicity each word is one token and we pick independently and uniformly at each position.

The fifth token is either **SAME** or **DIFFERENT**. What we want to know is whether the two determiner–noun pairs have the same agreement status. Let's look at a few examples.

| Four-token context | Next token | Why |
|---|---|---|
| this cat those dogs | SAME | Both pairs agree in number |
| these cat that dogs | SAME | Both pairs have an agreement error |
| these cats those dog | DIFFERENT | Only the second pair has an error |

The second example is there on purpose. We want to be able to tell whether the program is doing anything with the relationship *between* tokens, so we are going to let it see all 16 possible contexts, including the ones which would make for some pretty awful English.

As usual we can make everything spins. Write $x_j=+1$ if the token at position $j$ is singular and $x_j=-1$ if it is plural. Since there are only two possible tokens at each position we haven't lost any information in doing this. One fairly obvious way of solving the problem is to check agreement in each pair,

$$
a=x_1x_2,\qquad b=x_3x_4.
$$

We get $+1$ for agreement and $-1$ for disagreement. Encoding SAME as $+1$ and DIFFERENT as $-1$, the answer is $y=ab$, which is a simple circuit. Here $y$ is the sign of the answer. The indicator $\bar y$ in the cross-entropy loss is $(1+y)/2$.

There is a slightly weirder solution. Check whether the two determiners have the same number, $c=x_1x_3$, and whether the two nouns have the same number, $d=x_2x_4$. Then output $cd$. For example, in “this cat those dogs” the determiners differ in number and so do the nouns, so we get $(-1)(-1)=+1$. In fact

$$
ab=(x_1x_2)(x_3x_4)=x_1x_2x_3x_4=(x_1x_3)(x_2x_4)=cd.
$$

So we can solve the entire problem without ever checking whether a determiner agrees with the noun that follows it.

Now suppose our program actually computes

$$
g^1(v,x)=(a,b,c,d)
=(x_1x_2,x_3x_4,x_1x_3,x_2x_4)
$$

and the last step returns $ab$. So for whatever reason we also compared the two determiners and the two nouns and then did absolutely nothing with this information. If we want probabilities, we can use $\lambda ab$ as the log-odds of SAME for some $\lambda>0$. Both programs will then give the same probabilities for every $\lambda$.

There are two slightly annoying things about trying to figure out what this program does by looking at its activations. First, $a$ tells us nothing about $y$ on its own, because whatever value $a$ takes, half the time $b$ is positive and half the time it is negative. Second, if we tried to predict the output from the activations, we would find that $cd$ predicts the output perfectly. In fact we can replace the last step by one which returns $cd$ and **neither the hidden activations nor the output on any sequence will change**. However we would still like to be able to say that the first program uses agreement within each pair and the second compares tokens across pairs. 

## Modes of the state
In Part 4 we made a fairly arbitrary decision. We gave every neuron its own $G$ table. We also pointed out that we could take a linear combination of neurons and give this its own $G$ table. But we didn't really do this there to avoid making the whole thing a bit too hard to follow but we don't really have a choice here. This is because information can be stored in the relationships between neurons, even when none of the individual neurons contain that information on their own. So, the following definition should probably look familiar:

> **Definition (State modes).** Write $s=g^\tau(v,x)$ for the state after step $\tau$. Pick its units (neurons, registers, cells, etc.) and a full-support product reference measure on their joint space. With $\theta^\tau_{j,0}=1,\theta^\tau_{j,1},\ldots$ an orthonormal basis on unit $j$, set
>
> $$
> \Theta^\tau_\gamma(s)=\prod_j\theta^\tau_{j,\gamma_j}(s_j).
> $$
>
> The *state order* of the mode is $|\operatorname{supp}\gamma|$.

This just says that we perform the same decomposition on the state space that we previously performed on program space and input space.

For binary neurons for example, the state modes are simply
$$
\Theta(s)=
\begin{pmatrix}
1\\
s_1\\
s_2\\
s_3\\
s_1s_2\\
s_1s_3\\
s_2s_3\\
s_1s_2s_3\\
\vdots
\end{pmatrix}.
$$
Each state mode corresponds to a particular pattern of activity involving some subset of neurons.

The state tensor is now

$$
T^\tau_{\gamma\kappa\alpha}
=\mathbb E_{\nu\otimes\mu}
\left[\Theta^\tau_\gamma(g^\tau(v,x))\Psi_\kappa(x)\Phi_\alpha(v)\right].
$$

All we have done is take the $G$ table of every state mode instead of every neuron. For a fixed program we can sum over the program index,

$$
B^\tau_{\gamma\kappa}(v)
=\sum_\alpha T^\tau_{\gamma\kappa\alpha}\Phi_\alpha(v),
\qquad
\Theta^\tau(g^\tau(v,x))=B^\tau(v)\Psi(x).
$$

## How does the structure in the data get into the intermediate computation?

Let's go back to our very small language model and make a slight modification. Recall that the answer to our next token prediction problem was

$$
y=x_1x_2x_3x_4.
$$

Suppose that instead of always giving the correct answer we sample the next token according to

$$
P_\epsilon(y\mid x)=\frac12(1+\epsilon yx_1x_2x_3x_4),
$$

where $\epsilon\in[0,1]$. So when $\epsilon=0$ the next token is completely random and when $\epsilon=1$ we recover our original problem. Notice that we haven't changed the distribution of any of the input tokens. In fact we haven't even changed the marginal distribution of the fifth token. All we have done is change the strength of a single five-body interaction in the data distribution.

Now let's consider a slightly different program with two spin parameters $v_1,v_2\in\{-1,+1\}$ which computes

$$
\begin{aligned}
s_1&=v_1x_1x_2,\\
s_2&=v_2x_3x_4,\\
g_v(x)&=\lambda s_1s_2,
\end{aligned}
$$

where $\lambda>0$ is some fixed constant and $g_v$ is again the log-odds of SAME. Basically all we have done is allowed the program to decide whether agreement in each pair is represented by a $+1$ or a $-1$. Presumably if we want to get the answer right we don't particularly care which convention the program picks as long as it picks the same one for both pairs.

Suppose we put a uniform prior over the four possible programs. What happens to the relationship between the two parameters as we increase $\epsilon$? Well, writing out the population cross-entropy loss we get

$$
\begin{aligned}
\mathcal L(v)
&=\mathbb E_{P_\epsilon}\left[\log(1+e^{-yg_v(x)})\right]\\
&=\mathbb E_{P_\epsilon}\left[\log\left(2\cosh\frac{g_v(x)}{2}\right)-\frac12yg_v(x)\right]\\
&=\log\left(2\cosh\frac{\lambda}{2}\right)-\frac{\lambda}{2}\epsilon v_1v_2,
\end{aligned}
$$

where in the last line we just used the fact that $\cosh$ is even and $\mathbb E_{P_\epsilon}[yx_1x_2x_3x_4]=\epsilon$. For simplicity let's use the population loss in our Gibbs posterior, giving us

$$
\rho_\epsilon(v)=\frac{1}{Z_\epsilon}\exp\left(\frac{\beta m\lambda\epsilon}{2}v_1v_2\right).
$$

This should look somewhat familiar to anyone who has done statistical mechanics. We literally have two interacting spins where the strength of the interaction is determined by the strength of an interaction in the data. In fact we can just sum over the four possible programs to get

$$
\mathbb E_{\rho_\epsilon}[v_1]=\mathbb E_{\rho_\epsilon}[v_2]=0,
$$

but

$$
\boxed{
\mathbb E_{\rho_\epsilon}[v_1v_2]=\tanh\left(\frac{\beta m\lambda\epsilon}{2}\right).
}
$$

I think this is quite nice. **We have introduced a five-body interaction in the data and induced a two-body interaction between parameters in the program without changing the marginal distribution of a single parameter.**

Now what about the intermediate computation? Let's fix some input $x$ and average the activations of the two neurons over the posterior. We get

$$
\mathbb E_{\rho_\epsilon}[s_1]=x_1x_2\mathbb E_{\rho_\epsilon}[v_1]=0,
\qquad
\mathbb E_{\rho_\epsilon}[s_2]=x_3x_4\mathbb E_{\rho_\epsilon}[v_2]=0.
$$

However if we look at the two-body state mode we get

$$
\begin{aligned}
\mathbb E_{\rho_\epsilon}[s_1s_2]
&=x_1x_2x_3x_4\mathbb E_{\rho_\epsilon}[v_1v_2]\\
&=\tanh\left(\frac{\beta m\lambda\epsilon}{2}\right)x_1x_2x_3x_4.
\end{aligned}
$$

So as we increase the strength of the interaction in the data we increase the coefficient of a four-body data mode in a two-body state mode averaged over the posterior. If we had just looked at the posterior mean activation of each neuron individually we would have completely missed this.

It's worth pointing out that every single program in our little example already checks agreement in both pairs. We built this into the architecture. What the data taught the program was how to coordinate the two checks.

### The susceptibility of the intermediate computation

Now we can actually do something quite a bit more general than this. Suppose I want to know how changing the pressure to fit some pattern $\kappa'$ at the output changes the extent to which some other pattern $\kappa$ shows up in an interaction between neurons somewhere in the middle of the network.

Recall that

$$
B^\tau_{\gamma\kappa}(v)=\sum_\alpha T^\tau_{\gamma\kappa\alpha}\Phi_\alpha(v)
$$

is the coefficient of data mode $\kappa$ in state mode $\gamma$ at step $\tau$ of program $v$. So really what we are asking is how the posterior average of this quantity changes as we vary an entry of the label spectrum $\hat{\bar y}$. If we look back at the expression for the posterior we wrote down earlier we can see that $\hat{\bar y}$ is playing exactly the role of an external field. We can therefore play the same susceptibility game we played in Part 4.

> **Proposition 12 (Susceptibility of the intermediate computation).** Write $T^\tau_\gamma$ for the matrix obtained by fixing the state mode $\gamma$ in the state tensor, so that $B^\tau_\gamma(v)=T^\tau_\gamma\Phi(v)$ is the column vector of data coefficients of this state mode. Holding the inputs and reference bases fixed and treating the label spectrum as a source, we have
>
> $$
> \boxed{
> \frac{\partial\mathbb E_\rho[B^\tau_\gamma]}{\partial\hat{\bar y}^\top}
> =\beta m T^\tau_\gamma C\widehat G^\top.
> }
> $$

**Proof:** Differentiating the posterior average gives

$$
\begin{aligned}
\frac{\partial\mathbb E_\rho[B^\tau_{\gamma\kappa}]}{\partial\hat{\bar y}_{\kappa'}}
&=\beta m\operatorname{Cov}_\rho(B^\tau_{\gamma\kappa},c_{\kappa'})\\
&=\beta m\sum_{\alpha,\alpha'}T^\tau_{\gamma\kappa\alpha}\operatorname{Cov}_\rho(\Phi_\alpha,\Phi_{\alpha'})\widehat G_{\kappa'\alpha'}\\
&=\beta m\sum_{\alpha,\alpha'}T^\tau_{\gamma\kappa\alpha}C_{\alpha\alpha'}\widehat G_{\kappa'\alpha'}.
\end{aligned}
$$

$\blacksquare$

Again we can read this expression from right to left. Pick some pattern in the data that we would like the model to put more weight on at the output. The rightmost $\widehat G^\top$ tells us which interactions between parameters contribute to this pattern. From Part 3 we know that these interactions are themselves correlated with a whole bunch of other interactions between parameters under the posterior. This is what the $C$ in the middle tells us. Finally $T^\tau_\gamma$ tells us which patterns in the data these parameter interactions contribute to in our particular interaction between neurons.

Notice that there is absolutely no requirement here that $\kappa=\kappa'$. For example, we could ask how increasing the pressure on the model to correctly predict the fifth token in our little language model changes the extent to which the interaction between the first two tokens shows up in a particular neuron.

There is a fairly nice symmetry between two of the expressions we have arrived at in this post. Earlier we had

$$
J=\widehat G^\top M_{\mathcal A}\widehat G,
$$

which tells us how interactions between parameters are coupled through the statistical structure of the data in the local geometry of the loss. Now we have

$$
\chi^\tau_\gamma=\beta m T^\tau_\gamma C\widehat G^\top,
$$

which tells us how changing the pressure to fit one interaction in the data changes the representation of another interaction in the intermediate computation through the statistical structure of the posterior.

In both cases we have essentially just put a correlation structure between two tables describing the computation and data/

## Looking forward

We now have a way of talking about interactions between data units, interactions between parameters, interactions between neurons and how all three of these things are related. So it seems rather like we can use this sort of thing to try formalizing the idea of features/circuits. We will explore this in a future post, but unsurprisingly it is not straightforward. While our current framework does let us say something about parameters encoding interactions in the data, there are many subtleties that need to be handled and choices to be made if we want to give some kind of meaningful definition. However, even without this the framework we have presented so far has a lot to say so before writing the next part, we are going to give a summary of what has been done so far to hopefully clarify the construction up to this point.

