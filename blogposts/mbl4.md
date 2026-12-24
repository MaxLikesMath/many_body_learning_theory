# Introduction
In the past 3 posts, we have been working to build out a many-body theory of learning. The first two posts ([here](https://www.lesswrong.com/posts/8P5hrkDo7DXJmz3oP/the-learning-theory-many-body-correspondence-part-1) and [here](https://www.lesswrong.com/posts/LSujcA9vq3MZjsn3C/the-learning-theory-many-body-correspondence-part-2)) really come down to showing that given a model and a dataset, we can write the loss as a many-body Hamiltonian of parameter interactions. Then, in [part 3](https://www.lesswrong.com/posts/rSsiHoywJEtEYEs7x/the-learning-theory-many-body-correspondence-part-3) we show how to construct the natural choice of basis given our model's natural units which retains their meaning while allowing us to meaningfully encode interactions in an interpretable way, and show that this looks a lot like what we do in quantum chemistry. Here, we are going to show how some computations introduce natural "layers" in the computation and how these layers give extra structure to the computation.

Most of this post is largely building structures that become useful later on down the line, near the end of this post we explain in more detail the relationship with some of what is going on here and singular learning theory by explaining that resolution of singularities simply looks like a choice of basis that attempts make everything as close to one-body as possible for the purpose of theory while throwing away the natural basis we might wish to use. We then discuss a link between SLT and tensor programs, as well as where the series is headed.

## Clocked classes
Back in the first post, when we introduced the idea of a hypothesis class of programs $p$ and an interpreter $U$ that halts for every input in our input space $x$, we left the class very general. Now we are going to look at a special kind of class of programs which we are going to call a "clocked class" (because I can't think of a better name to be honest).

**Definition (Clocked class).** A hypothesis class is *clocked* if there is a number of steps $T$, state spaces $\mathcal S_0, \dots, \mathcal S_T$ and step maps $U_\tau : \mathcal S_{\tau-1} \times \mathcal H \to \mathcal S_\tau$ such that for every program $v$ and every input $x_a$
$$
g^0_a = x_a, \qquad g^\tau_a(v) = U_\tau\big(g^{\tau-1}_a(v),\, v\big), \qquad g_a(v) = g^T_a(v).
$$

So the interpreter is a composition of $T$ steps, and $g^\tau_a(v)$ is the state of the program $v$ on the input $x_a$ after $\tau$ steps. The important thing is that every program on every input produces the same "kind" of state at time $\tau$ (not the same state) as this allows us to meaningfully compare intermediary states. We write the state in coordinates as $g^\tau_a = (g^\tau_{a1}, \dots, g^\tau_{a d_\tau})$, where $d_\tau$ is the number of entries of the state at time $\tau$. There are a few natural examples of this. First are  **Feedforward networks.** $\tau$ is the layer, $g^\tau_a$ is the vector of activations after layer $\tau$, and $d_\tau$ is the width of that layer. another rather powerful example is **Cellular automata.** $\tau$ is the timestep, $g^\tau_a$ is the configuration of the cells, and the program is the update rule. It's likely that most classes admit some form of clock, but it may not be "natural". There's probably some formal definition of natural here, but for now it's fine to just use the "we sort of know what we mean" definition.

The other thing is that the definition lets every step read the whole program, and different classes use this to differing extents. At one extreme are the *strictly layered* classes, where the atoms split into groups (layers) $P_1, \dots, P_T$ and step $\tau$ only reads the atoms in $P_\tau$, so that $U_\tau(\eta, v) = U_\tau(\eta, v_{P_\tau})$.  At the other extreme are the *shared* classes, where every step reads the same atoms. RNNs and cellular automata are like this. We write $P_{\le\tau} = P_1 \cup \dots \cup P_\tau$ for the atoms that have been read by time $\tau$, and similarly $P_{<\tau}$ and $P_{>\tau}$.

## The state tensor
Here we introduce the natural object which generalizes our table $G$ when we include the intermediary states. 

**Definition (State tensor).** For a clocked class with a product measure $\mu$ and its orbitals $\Phi_\alpha$,
$$
G^\tau_{a\nu\alpha} = \big\langle g^\tau_{a\nu},\, \Phi_\alpha \big\rangle_\mu = \mathbb E_{v\sim\mu}\big[g^\tau_{a\nu}(v)\,\Phi_\alpha(v)\big], \qquad g^\tau_{a\nu}(v) = \sum_\alpha G^\tau_{a\nu\alpha}\,\Phi_\alpha(v) .
$$

With $v$ a program. This is a similarly dumb construction to the original $G$ table as it literally is just recording all the states on all the inputs, recorded into a (ragged) tensor. Now, let's think about what this tells us for a second. $g_{a \nu}^\tau(v)$ is the entry $\nu$ of the state at time $\tau$ when the program $v$ is run on $x_a$. However what the $G^\tau_{a\nu\alpha}$ does is provide us with a change of basis from programs to modes so programs and modes are dual to each other in the same way positions and frequencies are. 

Exactly what $\alpha$ means probably still feels a bit weird. For neural networks however we can make it feel a bit more familiar. If we take our measure to be a gaussian ball around a parameter choice, the value $\alpha_i$ on each of weights says how many times we differentiate with respect to it. So $\alpha = 0$ is the activation itself (averaged over nearby weights). A mode with one weight at $\alpha_i = 1$ is the gradient entry $\partial g / \partial w_i$. A mode with one weight at $\alpha_i = 2$ is the curvature in that weight. A mode with two weights each at $1$ is an off-diagonal Hessian entry $\partial^2 g / \partial w_i \partial w_j$, which says how much the effect of $w_i$ on this activation depends on the value of $w_j$. In general each column of $G$ is one entry of a higher derivative tensor of the activation with respect to the weights, smoothed over the local measure. So consider $\alpha$ as describing the taylor expansion of the model.

Now we give a rather simple result, which is kind of intuitive.

> **Proposition 5 (Causality).**
> For a layered class and a product measure $\mu$,
> $$
> G^\tau_{a\nu\alpha} = 0 \qquad \text{unless } \mathrm{supp}(\alpha) \subseteq P_{\le\tau} .
> $$

**Proof:** The state $g^\tau_{a\nu}$ is a function of the atoms in $P_{\le\tau}$ only. If $\mathrm{supp}(\alpha)$ contains an atom $j$ outside $P_{\le\tau}$, then $\Phi_\alpha$ contains the factor $\phi_{j,\alpha_j}(v_j)$, which under a product measure is independent of everything else inside the expectation and has mean zero. $\blacksquare$

Every mode has a time at which it is born, which is the latest step any of its atoms belongs to, and before that time its column is zero. Intuitively, if a thing is built out of a bunch of components, it can't really exist until the components are built. Next we are going to look at what we can do with this new tensor we have.

## Contractions and correlations
In the first post because we had a matrix we had two ways of contracting. First, over the modes gave the data coupling $\widehat G\,\widehat G^\top$, and second over the data gave the parameter coupling $\widehat G^\top \widehat G$. This new tensor has more indices so we now get more contractions.  The first one is where we contract over the modes
$$
K^{\tau\tau'}_{a\nu,\,b\nu'} = \sum_{\alpha \neq 0} G^\tau_{a\nu\alpha}\, G^{\tau'}_{b\nu'\alpha} = \mathrm{Cov}_\mu\big(g^\tau_{a\nu},\, g^{\tau'}_{b\nu'}\big),
$$
It says how entry $\nu$ of the state at time $\tau$ on input $x_a$ moves together with entry $\nu'$ of the state at time $\tau'$ on input $x_b$ as the program varies. Or, in a neural network, this would be how much one neuronal output in one layer moves with respect to another on datapoints as perturb the weights.

Now if we set the times equal and trace over the state index instead,
$$
K^\tau_{ab} = \sum_\nu K^{\tau\tau}_{a\nu,\,b\nu} = \sum_\nu \mathrm{Cov}_\mu\big(g^\tau_{a\nu},\, g^\tau_{b\nu}\big).
$$
This is the data coupling at time $\tau$, and $K^T$ is the data coupling from the previous posts. intuitively, in neural network language this takes one neuron, varies the program, and asks whether that neuron's responses on $a$ and on $b$ move together.

Set the times equal and trace over the data instead,
$$
\Sigma^\tau_{\nu\nu'} = \sum_a K^{\tau\tau}_{a\nu,\,a\nu'}, \qquad u^\top \Sigma^\tau u = \sum_a \mathrm{Var}_\mu\big(u \cdot g^\tau_a\big).
$$
This is a matrix on the state space, and its top eigenvectors are the directions in the state space which move the most as the program varies. More generally, for any direction $u \in \mathbb R^{d_\tau}$ we can contract the state index with $u$ to get
$$
G^{\tau,u}_{a\alpha} = \sum_\nu u_\nu\, G^\tau_{a\nu\alpha} = \big\langle u \cdot g^\tau_a,\ \Phi_\alpha \big\rangle_\mu ,
$$
Now this essentially says that **every direction in the state space gets its own $G$ table**, which says on which data that direction varies and which parameter interactions it is built out of. This is very heavily related to our earlier work on the [2RDM](https://arxiv.org/html/2603.29805v2).

We can also set the times equal and trace over both the data and the state, $\sum_{a,\nu} G^\tau_{a\nu\alpha}\, G^\tau_{a\nu\alpha'}$. This is the parameter coupling at time $\tau$, which measures how often the modes $\alpha$ and $\alpha'$ show up together in the state at time $\tau$.

Finally we can take $\tau < \tau'$. By Proposition 5 the earlier slice only has columns supported on $P_{\le\tau}$, so those are the only terms that survive in the sum. So $K^{\tau\tau'}$ measures how much of the structure that the computation had built by time $\tau$ is still there at time $\tau'$.

## Hierarchical composition
There is clearly hierarchical structure in the sort of algorithms we are thinking about. For a layered class we can say exactly what this looks like. Fix an incoming state $\eta \in \mathcal S_{\tau-1}$. Then $U_{\tau,\nu}(\eta, \cdot)$ is a function of the atoms in $P_\tau$, so we can expand it in the modes of those atoms,
$$
U_{\tau,\nu}(\eta, v_{P_\tau}) = \sum_\zeta \hat U^\zeta_{\tau,\nu}(\eta)\, \Phi_\zeta(v_{P_\tau}), \qquad \hat U^\zeta_{\tau,\nu}(\eta) = \mathbb E_\mu\big[U_{\tau,\nu}(\eta, v_{P_\tau})\, \Phi_\zeta(v_{P_\tau})\big],
$$
where $\zeta$ runs over the multi-indices supported on $P_\tau$. This might look kind of cursed, but it's really not that awful. The idea here is to hold the incoming state fixed and look at the step only as a function of its own parameters. Once $\eta$ is frozen, $U_{\tau,\nu}(\eta, \cdot)$ is just some function of $P_\tau$, so we can expand it in their mode basis. The coefficient $\hat U^\zeta_{\tau,\nu}(\eta)$ then tells us given that the step was given input $\eta$, how much does the output $\nu$ depend on $\zeta$. So the expansion splits one step into a sum of simple maps, one per pattern of its "weights", each tagged with the weights it uses. $\zeta = 0$ is the step averaged over its own parameters. Each $\zeta \neq 0$ is a correction that shows up only when that particular combination of weights is involved. Next we are going to give a similarly weird reading but intuitively obvious result.


> **Proposition 6 (Composition).**
> For a layered class and a product measure $\mu$, split each $\alpha$ supported on $P_{\le\tau}$ as $\alpha = (\gamma, \zeta)$, with $\gamma$ supported on $P_{<\tau}$ and $\zeta$ supported on $P_\tau$. Then
> $$
> G^\tau_{a\nu(\gamma,\zeta)} = \big\langle \hat U^\zeta_{\tau,\nu} \circ g^{\tau-1}_a,\ \Phi_\gamma \big\rangle_\mu .
> $$

**Proof:** We have $\Phi_{(\gamma,\zeta)} = \Phi_\gamma\, \Phi_\zeta$, where $\Phi_\gamma$ and $g^{\tau-1}_a$ depend only on the atoms in $P_{<\tau}$ and $\Phi_\zeta$ depends only on the atoms in $P_\tau$. Under a product measure the two groups of atoms are independent, so we can average over $P_\tau$ first with everything else held fixed, which turns $U_{\tau,\nu}(g^{\tau-1}_a, v_{P_\tau})\,\Phi_\zeta$ into $\hat U^\zeta_{\tau,\nu}(g^{\tau-1}_a)$. What is left is the average over $P_{<\tau}$ against $\Phi_\gamma$. $\blacksquare$

One way to read this is as a measurement in two stages. The expansion splits the step into channels $\hat U^\zeta$, one per pattern of the steps weights. Proposition 6 says that to find out how much the output depends on the combined pattern $(\gamma, \zeta)$, you pass the actual previous state through channel $\zeta$ and then ask how much of what comes out depends on the past pattern $\gamma$. There are two important cases of this sort of recursion like thing, and between them they cover most of what a neural network does.

Suppose the step is linear in the incoming state, $g^\tau_a = w_\tau\, g^{\tau-1}_a$, with a weight matrix $w_\tau$ that depends on the atoms in $P_\tau$. Then the coefficient functions are linear too, and Proposition 6 closes on the previous slice,
$$
G^\tau_{a\nu(\gamma,\zeta)} = \sum_{\nu'} \hat w^{\zeta}_{\tau,\nu\nu'}\, G^{\tau-1}_{a\nu'\gamma}, \qquad \hat w^{\zeta}_{\tau,\nu\nu'} = \big\langle w_{\tau,\nu\nu'},\, \Phi_\zeta \big\rangle_\mu .
$$
So a linear step does two things. With $\zeta = 0$ it carries the existing modes forward through the average weights, and with $\zeta \neq 0$ it takes an existing mode and attaches a new atom to it (so every term is "old mode + one weight"). Either way, the inter-atomic order goes up by at most one. A stack of linear steps is then a product of these matrices like
$$
G^T_{a(\zeta_1, \dots, \zeta_T)} = \hat w^{\zeta_T}_T \cdots \hat w^{\zeta_1}_1\, x_a ,
$$
which those with a many-body background will recognize as a matrix product state, with the hidden state as the bond. Linear layers give paths through a network. for example, take 2 inputs, 2 hidden neurons and 1 output:
$$
y = v_1(w_{11}x_1 + w_{12}x_2) + v_2(w_{21}x_1 + w_{22}x_2).
$$
which gives
$$
y = v_1 w_{11}\,x_1 \;+\; v_1 w_{12}\,x_2 \;+\; v_2 w_{21}\,x_1 \;+\; v_2 w_{22}\,x_2 .
$$
There are four terms, and each one is a *path*, and they never interact multiplicatively. Physically this is basically linear optics. That is, there is a network of mirrors and beam splitters can send light from every input port to every output port. This fully mixes everything, but still photons don't interact. The output amplitude is then a sum over paths through the optics. To make photons affect each other you need to introduce a nonlinear medium. Linear layers are the beam splitters and nonlinearities are the nonlinear crystal. 

Now suppose the step has no parameters, $g^\tau_a = \sigma(g^{\tau-1}_a)$ for some fixed map $\sigma$, so $P_\tau = \varnothing$. Then there is no $\zeta$, no new atoms can appear, and Proposition 6 just says $G^\tau_{a\nu\gamma} = \langle \sigma_\nu \circ g^{\tau-1}_a, \Phi_\gamma \rangle_\mu$. However, non-linearities are actually what introduce interactions here. To see this in an actual ReLU layer, take a single neuron with two incoming weights, which we take to be spins $s_1, s_2$, and an input $x_a = (x_{a1}, x_{a2})$ of spins. The linear step gives the pre-activation $h_a = s_1 x_{a1} + s_2 x_{a2}$, which only has the two first-order modes $\{1\}$ and $\{2\}$, one for each path into the neuron. Now apply the ReLU. Writing $\mathrm{ReLU}(h) = \tfrac12 h + \tfrac12 |h|$, the first half is linear and just carries the two paths forward, while for spins the kink part is $|h_a| = 1 + s_1 s_2\, x_{a1} x_{a2}$, so
$$
\mathrm{ReLU}(h_a) = \tfrac12 + \tfrac12\, s_1 x_{a1} + \tfrac12\, s_2 x_{a2} + \tfrac12\, s_1 s_2\, x_{a1} x_{a2} .
$$
The mode $\{1,2\}$ did not exist before we applied ReLU. So an elementwise nonlinearity fuses the paths that meet at a neuron. This is actually related to an [old post of mine from 2023](https://maxlikesmath.github.io/2023/03/26/An-Algebraic-Perspective-On-ReLU-Networks.html) which constructs an information algebra for ReLU networks. If we put this in physics language again, nonlinearities are on-site interactions. A network is a lattice where particles hop for a step and then interact wherever they've landed.

We also note that nothing in Proposition 6 needed the step to be a single step. We can cut the computation at any time $\tau$ and treat everything after the cut as one big step $U_{>\tau} = U_T \circ \cdots \circ U_{\tau+1}$, which reads the atoms in $P_{>\tau}$. 

## Interpreting the correlations
In part 3, we looked at how the posterior couples couples parameters. We did this by putting all the correlation into the mode covariance $C_{\alpha\alpha'} = \mathrm{Cov}_\rho(\Phi_\alpha, \Phi_{\alpha'})$. The expansion $g^\tau_{a\nu} = \sum_\alpha G^\tau_{a\nu\alpha}\Phi_\alpha$ holds whatever measure we use, so
$$
\mathrm{Cov}_\rho\big(g^\tau_{a\nu},\, g^{\tau'}_{b\nu'}\big) = \sum_{\alpha,\alpha' \neq 0} G^\tau_{a\nu\alpha}\, C_{\alpha\alpha'}\, G^{\tau'}_{b\nu'\alpha'}, \qquad \mathrm{Cov}_\rho\big(g^\tau_{a\nu},\, \Phi_\alpha\big) = \sum_{\alpha' \neq 0} G^\tau_{a\nu\alpha'}\, C_{\alpha'\alpha} .
$$

Let's think about this in terms of neural networks (though we are free to consider other models), and let's consider our (potentially local) Bayesian posterior $\rho$. So this defines a distribution around some reference network $p_0$. All the statistics we compute then come from this distribution. Thinking about what our indices mean we have that $a$ picks an input $x_a$, $\tau$ picks a layer, $\nu$ picks a neuron in that layer, so $g^\tau_{a\nu}$ is "the activation of neuron $\nu$ in layer $\tau$ on input $a$." Now because we are sampling over $\rho$ this is a random variable.

What are the modes $\alpha$ then? A mode $\Phi_\alpha$ is a basic way a network in the cloud can differ from the reference $p_0$. These kind of just look like derivatives. **First-order modes**, one per weight, are roughly the normalized nudge $(w_i - w_i^0)/\sigma_i$. We can have **Higher-degree modes on a single weight** which are things like $\delta w_i^2$ minus its mean. They capture how a neuron responds nonlinearly to one weight (curvature, etc). **Multi-weight modes** are cross terms things like $\delta w_i\,\delta w_j$ or $\delta w_i\,\delta w_j\,\delta w_k$. "Move these weights together." A neuron can respond to the joint move beyond the sum of its responses to each weight alone.

The modes are built to be uncorrelated under the reference product measure $\mu$, where each weight jiggles independently. That makes them a clean coordinate system on to measure the ways a network can differ from $p_0$.

$G^\tau_{a\nu\alpha}$ **is thus a response** which says says how strongly neuron $\nu$ in layer $\tau$, on input $a$, responds to knob $\alpha$. Causality (Proposition 5) is the obvious fact that a layer-3 neuron has zero derivative with respect to layer-5 weights.

So what is $C$? Well, since $C$ has two mode indices, it's actually given by the block matrix
$$
C = \begin{pmatrix} C^{(1,1)} & C^{(1,2)} & \cdots \\ C^{(2,1)} & C^{(2,2)} & \cdots \\ \vdots & \vdots & \ddots \end{pmatrix}
$$
where the blocks follow the following pattern. $C^{(1,1)}$ is the first-order block. Entries are $\mathrm{Cov}_\rho(\delta w_i, \delta w_j)$, normalized, the ordinary posterior covariance of the weights. If you approximated the cloud as a tilted ellipse, this block is the whole description. $C^{(1,2)}$ are entries like $\mathrm{Cov}_\rho(\delta w_i,\ \delta w_j\,\delta w_k)$, which are third moments. They're nonzero when the cloud is lopsided or bent, so that one weight's position tells you something about the product or square of others.  $C^{(2,2)}$ are entries like $\mathrm{Cov}_\rho(\delta w_i\,\delta w_j,\ \delta w_k\,\delta w_l)$, which are fourth moments. They say how joint moves co-vary so $C$ encodes the moments of the posterior in the mode basis.

### $C$ and singular structure

Because the modes form a basis, the mode means and $C$ together determine the posterior, so in principle $C$ contains all of its structure. In a regular model the posterior becomes Gaussian as $n$ grows, so $C^{(1,1)}$ shrinks like $1/n$ in every direction and the higher cumulants vanish, which is why regular models are so nice. In a singular model however, this is not the case. The posterior keeps spreading along curved valleys, and because the mode basis is aligned with individual weights, a curved valley shows up as high order correlations. Some singular learning theory quantities actually are built out of our $C$. In the WBIC regime ($\beta \sim 1/\log n$) we know that $\lambda \approx \beta^2\,\mathrm{Var}_\beta(nL_n)$. Expanding the loss in modes, $nL_n = \sum_\alpha \ell_\alpha \Phi_\alpha$, gives $\lambda \approx \beta^2\,\ell^\top C^{(\beta)} \ell$ with $C^{(\beta)}$ being the mode covariance with temperature $\beta$. This is more or less why the learning coefficient is like a heat capacity as well. Note you don't really need clocked classes for this.

Now one of the nice things our theory gives us is a nice physical way to think about the resolution of singularities used in SLT.

#### Resolution of singularities physically
Now this is going to be a bit informal and is sort of meant for people who are already familiar with the use of RoS in singular learning theory. As such, we are going to stick with the standard Watanabe notation here.

Writing the parameters in resolved coordinates $w = g(u)$ we get that the KL divergence is a monomial, $K(g(u)) = \prod_j u_j^{2k_j}$. Now, if we simply take the log, this becomes a sum like
$\log K = \sum_j 2k_j\log|u_j|$. In log-scale coordinates $x_j = -\log|u_j|$, so each $u_j$ adds its own term to the log of $K$, so resolution is the coordinate change that makes $\log K$ a one-body energy.  

Now denote  $x_j = -\log|u_j|$. The posterior $\propto \varphi(w)\,e^{-n\beta K(w)}$ depends on $K$, though, not on $\log K$,
$$
\rho(x) \propto b\,\prod_j e^{-(h_j+1)x_j}\cdot \exp\!\big(-n\beta\, e^{-2S}\big), \qquad S = \sum_j k_j x_j .
$$
So in resolved log coordinates the posterior is a product measure times a function of a single collective variable $S$. All of the interaction between coordinates passes through that one variable.

In resolved log coordinates $x_j = -\log|u_j|$, the prior and Jacobian enter the posterior as $\prod_j e^{-(h_j+1)x_j}$. Each exponent $h_j$ is therefore a linear field acting on a single coordinate. Differentiating $\langle x_i\rangle$ with respect to $h_j$ brings down $-x_j$, so
$$
\frac{\partial \langle x_i \rangle}{\partial h_j} = -\mathrm{Cov}(x_i, x_j).
$$
The posterior covariance is the system's linear response to pressure on individual parameters. Make it slightly more expensive for coordinate $j$ to shrink and every other coordinate shifts on average by an amount set by its covariance with $x_j$. The covariance matrix in these coordinates is a susceptibility matrix in physics as it records how the parameters rearrange when one of them is disturbed.

In the language we have been using, the mode covariance $C$ in the atom basis is this same susceptibility, seen through the nonlinear map from atoms to resolved coordinates. That map is why a response that is simple in these log coordinates appears in the atom basis as correlations at every order. Furthermore, the data coupling $G C G^\top$ pushes the susceptibility forward to the outputs. It simply says how pressure on the fit to one data point propagates through the compensating rearrangements of the parameters to the fit on every other data point. So, what we have done (Hartree–Fock, natural orbitals) **are linear choices of the best product basis**. That is, we keep the original parameters as coordinates and pick the best product measure for them, so the residual interaction $W$ can still couple the atoms in any combination at every order. Resolution instead changes the coordinates nonlinearly and locally, chart by chart, until the prior becomes a product and the only interaction left is through the single collective variable $S = \sum_j k_j x_j$ (in log coordinates), and this basically makes it possible to write everything as one-body terms plus a single, linear interaction term. So, it's kind of just like ultimate basis. Horribly uninterpretable though.

## Looking forward
Out of all the posts so far this one actually gives us the most to follow up on directly which we will do in the coming posts. First, **it gives a bridge between singular learning theory and tensor programs**. The state tensor $G$ and the mode covariance $C$ are exact objects at finite width $N$ and finite data $m$. Tensor Programs (TP) and singular learning theory (SLT) are asymptotic theories of these where **TP is the large-width theory of $G$.** Its reference measure is the initialization, which is a product over weights, so $C = I$ throughout. It sums over the mode index and keeps a theory of neurons. Going the other way,**SLT is the large-data theory of $C$.** These two theories must then meet at $G\,C\,G^\top$. Every posterior coupling we have looked at has this form, and each theory evaluates it in a limit where one of the two factors becomes simple. So we can look at this.

And, potentially more interestingly, **we can seemingly give a more mathematically rigorous definition of features and circuits**. This is obviously a big claim, so we hesitate to say it is necessarily the right definition but we are able to use it to derive results. The rough intuition is that a feature is something about the hidden state that the rest of the computation makes use of, and a circuit is the way features get built out of earlier features and parameters. The structure then comes from $G$ and $C$ and the staircase structure we mentioned earlier. We will attempt to go over these in the coming posts. However, before we do this, our next post is going to show how we can write the data in a mode basis which lets us talk about structures inherent to the data, as we need this to really talk about features.