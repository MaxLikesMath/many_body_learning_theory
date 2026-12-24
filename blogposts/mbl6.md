## Introduction
In the previous posts in the series we have built up a bunch of machinery which gives a many-body perspective on learning theory. Now a common strategy in many-body physics is to describe a system in terms of effective low-energy degrees of freedom, whose parameters are renormalized by interactions. Can we do this for our learning theory? It turns out that we can and that this actually tells us what kind of intermediary representations are preferred by the Bayesian posterior.


## The effective Hamiltonian

Let's start with the simple model from the end of Part 5. As usual we make everything spins. Write $x_j=+1$ for a singular token and $x_j=-1$ for a plural token. The model has two parameters $v_1,v_2\in\{-1,+1\}$ and computes

$$
s_1=v_1x_1x_2,\qquad s_2=v_2x_3x_4,\qquad g_v(x)=\lambda s_1s_2,
$$

where $\lambda>0$ is fixed and $g_v$ is the log-odds of SAME. Recall that all the parameters do is decide whether to represent agreement by a $+1$ or a $-1$ in each of the two neurons.

Suppose we give you the value of $g_v(x)$ on all 16 inputs. How many of the two bits in the program have we told you?

Well, you know that

$$
g_v(x)=\lambda v_1v_2x_1x_2x_3x_4,
$$

so you know $v_1v_2$. In fact we could have just given you the output on “this cat that dog” and saved ourselves the trouble of writing down the other 15 numbers. If we picked the program uniformly at random, you still have absolutely no idea what $v_1$ is. However, as soon as we tell you $v_1$ you know the entire program. So we have told you one bit. It's just that we haven't told you *either of the two bits we started with*.

So what is the point we are making here? Recall from Proposition 9 of the previous post that

$$
g_v(x)=\Psi(x)^\top c(v),\qquad c(v)=\widehat G\Phi(v).
$$

Since we kept all of the data modes, specifying $c$ is exactly equivalent to giving the output of the program on every possible input. We will refer to this as specifying the computation. We are being a bit loose with the word computation here as we are deliberately forgetting *how* the program computed the function. We will put some of this information back in shortly.

As in the previous posts we work at finite precision. Let $\rho_0$ be our prior over programs and write $L(v)=\mathcal L(c(v))$ for the average loss on our $m$ datapoints. All we need here is that the loss depends on the program through its outputs. Our Gibbs posterior at inverse temperature $\beta>0$ is

$$
\rho(v)=\frac1Z\rho_0(v)e^{-\beta mL(v)},\qquad
Z=\sum_v\rho_0(v)e^{-\beta mL(v)}.
$$

Suppose we want to know how likely we are to get some particular $c$ if we sample a program from the posterior. Well, we just add up the probabilities of all the programs that give us $c$. Below we state this as a very obvious result:

> **Proposition 13 (Integrating out the program).** Let
>
> $$
> \Omega(c)=\sum_{v:\widehat G\Phi(v)=c}\rho_0(v).
> $$
>
> Then the posterior over computations is
>
> $$
> \boxed{\rho_{\mathrm{out}}(c)=\frac1Z\Omega(c)e^{-\beta m\mathcal L(c)}},
> \qquad Z=\sum_c\Omega(c)e^{-\beta m\mathcal L(c)}.
> $$

**Proof.** Grouping terms in the partition function gives

$$
\begin{aligned}
Z&=\sum_c\sum_{v:c(v)=c}\rho_0(v)e^{-\beta mL(v)}\\
&=\sum_c e^{-\beta m\mathcal L(c)}
\sum_{v:c(v)=c}\rho_0(v).
\end{aligned}
$$

The summand in the outer sum divided by $Z$ is the probability of getting $c$. $\blacksquare$

This is absolutely not a deep or interesting result. However, consider what happened to the Hamiltonian. Writing $\rho_{\mathrm{out}}(c)\propto e^{-\beta H_{\mathrm{eff}}(c)}$ we get

$$
H_{\mathrm{eff}}(c)=m\mathcal L(c)-\frac1\beta\log\Omega(c).
$$

Suppose we have a uniform prior over all $2^n$ programs of length $n$ and $N(c)$ of them implement $c$. Then $\Omega(c)=N(c)/2^n$ so up to a constant we have

$$
H_{\mathrm{eff}}(c)=m\mathcal L(c)-\frac1\beta\log N(c).
$$

For those with a physics background, $\log N(c)$ is just the entropy associated with the macrostate $c$. The microstates are the programs. For example, if we have two functions with exactly the same loss and there are a million times as many programs computing the first one, we are a million times as likely to get the first one. This is the case even though every individual program in the two groups is equally likely under the posterior. The interpretation of implementations as microstates and the function itself as a macrostate is not by itself novel either, but this makes it more mathematically precise.

## How many bits does a computation cost?

Let's go back to our $n$-bit programs. Suppose we want to tell you which program we picked. We could send you $n$ bits. Alternatively, we could tell you which function it computes and then tell you which of the $N(c)$ programs computing that function we picked. Once you know the function, the second part costs $\log_2 N(c)$ bits under the uniform prior. So how much of the original $n$ bits did we use up specifying the function?

$$
\boxed{\mathcal K(c)=-\log_2\Omega(c)=n-\log_2 N(c).}
$$

Here and below we are allowing ourselves ideal code lengths so we don't have to worry about rounding things to an integer number of bits. For a general prior we still use the first equality. $\mathcal K(c)$ is the surprisal of the function under the prior that the interpreter and the distribution over programs induce. If we average this over functions drawn from $\Omega$ we get the Shannon entropy of the output function.



## What if we only care about part of the computation?

So far we have done a fairly good job of getting rid of the exact thing we said we wanted to study at the start of the post. Both ways of solving our language modelling problem have the same $c$. How are we supposed to use this to figure out which one the model is doing?

Well, there was nothing particularly special about our choice to keep $c$ when we summed over the programs. We could have kept the value of a single weight, the activation of a neuron on some input, or the coefficient $B^\tau_{\gamma\kappa}$ from the last post which tells us how much of a particular pattern in the data shows up in an interaction between neurons.

Call the thing we decide to keep $R(v)$. Define the free energy at $R=a$ in the standard stat mech way

$$
e^{-\beta F_R(a)}
=\sum_{v:R(v)=a}\rho_0(v)e^{-\beta mL(v)}.
$$

Then just as before $\rho(R=a)=e^{-\beta F_R(a)}/Z$. There is one slight annoyance. If we tell you what a single neuron does you presumably can't tell us the loss of the entire neural network. So we can't pull the loss out of the sum like we did in Proposition 13. What we can do is multiply and divide by the prior probability of getting $R=a$, assuming it is nonzero. Taking the log we get

$$
F_R(a)=
-\frac1\beta\log\rho_0(R=a)
-\frac1\beta\log
\mathbb E_{\rho_0}\left[e^{-\beta mL(v)}\mid R=a\right].
$$

The first term we have seen already, up to a change of units. The second one is a bit more interesting. Suppose we tell you that a neuron in a language model checks whether a determiner agrees with the noun that follows it. We then sample the rest of the model according to the prior conditional on this being true. How well do we do at predicting the next token? For $\beta=1$ and the negative log-likelihood loss, the thing inside the second log is the probability this mixture of models assigns to the entire sequence of observed labels given the inputs.

For the clocked classes we introduced in Part 4 there is a particularly nice way of looking at this.

### Integrating out the past and the future

Suppose we have a feedforward neural network and we stop the computation at layer $\tau$. We take every datapoint in our dataset, run it up to this layer and stick all the activations in a big table

$$
S^\tau(v_{\leq\tau})=
\begin{pmatrix}
g^\tau_1(v_{\leq\tau})^\top\\
\vdots\\
g^\tau_m(v_{\leq\tau})^\top
\end{pmatrix}.
$$

Here $g^\tau_a$ is the vector of activations on datapoint $a$ as in Part 4. Now suppose we give you this table and all the weights of the remaining layers. Can you compute the loss? Well, yes, assuming we also give you the labels. Do you need to know a single weight in any of the earlier layers? No. In fact we could have gotten rid of the original inputs as well.

This is just the strictly layered case of Part 4. We cut the program into two pieces $v_{\leq\tau}$ and $v_{>\tau}$ and everything the second piece needs to know about the first one is in the state. If we have a skip connection crossing the cut we have to remember to include whatever goes along it in the state as well.

Suppose the two pieces are independent under the prior. We can now do two sums.

First, how likely are we to have produced this particular table of activations in the first place?

$$
\Omega_\tau(S)=
\sum_{v_{\leq\tau}:S^\tau(v_{\leq\tau})=S}
\rho_{0,\leq\tau}(v_{\leq\tau}).
$$

Second, given this table of activations, what happens when we sum over all possible ways of finishing the computation?

$$
Z_{>\tau}(S)=
\sum_{v_{>\tau}}\rho_{0,>\tau}(v_{>\tau})
e^{-\beta m L(S,v_{>\tau})}.
$$

Note that we use the *same* weights to finish the computation on every datapoint. 

> **Proposition 14 (The posterior over intermediate representations).** For a strictly layered class with a prior that factorizes across the cut,
>
> $$
> \boxed{\rho_\tau(S)=\frac1Z\Omega_\tau(S)Z_{>\tau}(S)},
> \qquad Z=\sum_S\Omega_\tau(S)Z_{>\tau}(S).
> $$

**Proof.** Fixing $S$ in the sum over programs gives

$$
\begin{aligned}
Z\rho_\tau(S)
&=\sum_{v_{\leq\tau}:S^\tau(v_{\leq\tau})=S}
\rho_{0,\leq\tau}(v_{\leq\tau})
\sum_{v_{>\tau}}\rho_{0,>\tau}(v_{>\tau})
e^{-\beta m L(S,v_{>\tau})}\\
&=\Omega_\tau(S)Z_{>\tau}(S),
\end{aligned}
$$

since the inner sum is the same for every choice of the early weights giving us $S$. $\blacksquare$

Writing $F_{>\tau}(S)=-\frac1\beta\log Z_{>\tau}(S)$ for the free energy of the remaining computation, we get the effective free energy of the representation

$$
\boxed{F_\tau(S)=-\frac1\beta\log\Omega_\tau(S)+F_{>\tau}(S).}
$$

We have integrated out the past in the first term and the future in the second. Here past and future refer to time in the computation, since we haven't let a single parameter move in this calculation.

For $\beta=1$ and the negative log-likelihood loss we can say the whole thing in terms of bits again by dividing by $\log 2$. How many bits does it cost us to specify the intermediate representation given the inputs, and then how many bits does it cost us to specify the labels given that representation? For the second part we get to use the predictions of the mixture over the remaining layers.

There is actually a fairly obvious way to make the first term as small as possible. Make the first half of the network always output a bunch of zeros regardless of the input or the parameters. We know exactly which table we are going to get so it costs us zero bits to specify it. Presumably we have made things a bit difficult for the second half of the network, so the free energy goes up.

What can this tell us about intermediary representations under the Bayesian posterior? Write $K_\tau(S)=-\log\Omega_\tau(S)$ for the cost of specifying the entire table of activations at layer $\tau$. We are going to use natural logs for a bit so we just divide by $\log 2$ whenever we want the answer in bits. Taking the ratio of the probabilities of two representations at the same layer in Proposition 14 gives

$$
\log\frac{\rho_\tau(S')}{\rho_\tau(S)}
=
\beta\big[F_{>\tau}(S)-F_{>\tau}(S')\big]
-\big[K_\tau(S')-K_\tau(S)\big].
$$

So for $\beta=1$ and the negative log-likelihood loss we get a fairly nice answer to our question. Suppose it costs us an extra bit to specify $S'$ instead of $S$. **The posterior prefers $S'$ exactly when it saves us more than one bit on the labels.** As before we are using the mixture over the remaining layers to encode the labels.

Suppose we give you $S$. Write $w=v_{>\tau}$ for all the remaining parameters. We can see that

$$
q_S(w)=\rho(v_{>\tau}=w\mid S^\tau=S)
=\frac{\rho_{0,>\tau}(w)e^{-\beta mL(S,w)}}{Z_{>\tau}(S)}.
$$

How much has knowing the labels changed the distribution of the remaining parameters, given that we already know $S$? A fairly natural way to measure this is the KL divergence $D_{\mathrm{KL}}(q_S\Vert\rho_{0,>\tau})$. Recall that $D_{\mathrm{KL}}(q\Vert p)=\mathbb E_q[\log(q/p)]$.

> **Proposition 15 (The cost of an intermediate representation).** Under the assumptions of Proposition 14, for any $S$ with positive posterior probability,
>
> $$
> \boxed{
> \begin{aligned}
> \beta F_\tau(S)
> ={}&K_\tau(S)\\
> &+D_{\mathrm{KL}}(q_S\Vert\rho_{0,>\tau})\\
> &+\beta m\mathbb E_{w\sim q_S}[L(S,w)].
> \end{aligned}
> }
> $$

**Proof.** Taking the log of the expression for $q_S$ and averaging over $q_S$ gives

$$
\begin{aligned}
D_{\mathrm{KL}}(q_S\Vert\rho_{0,>\tau})
&=-\beta m\mathbb E_{q_S}[L(S,w)]-\log Z_{>\tau}(S)\\
&=-\beta m\mathbb E_{q_S}[L(S,w)]+\beta F_{>\tau}(S).
\end{aligned}
$$

Substituting this into our expression for $F_\tau(S)$ gives the result. $\blacksquare$

So if the two representations give us the same *posterior average* loss, we can say exactly how much extra complexity we are willing to put into the earlier layers. We can spend up to the amount we save in KL divergence in the later layers before we break even. Notice that having the same *best possible* loss doesn't guarantee that the average losses are the same.

Recall that $\Omega_\tau$ is the distribution over tables of activations we get by sampling programs from the prior and $\rho_\tau$ is the distribution we get by sampling from the posterior. Let's look at how much this distribution has changed,

$$
\mathcal I_\tau=D_{\mathrm{KL}}(\rho_\tau\Vert\Omega_\tau)
=\mathbb E_{\rho_\tau}[K_\tau(S)]-H(\rho_\tau),
$$

where $H(\rho_\tau)=-\sum_S\rho_\tau(S)\log\rho_\tau(S)$. So we sample the representation from the posterior, work out how much it costs on average to specify it using our original code and subtract off how much uncertainty we still have about which representation we got. If every representation is just as likely as it was before we saw the data, these two terms cancel regardless of how many bits it takes to write down the activations. Throughout this section when we say how much we learned we mean this change from the prior for our particular dataset.

Now suppose we move the cut forward one layer. What happens to $\mathcal I_\tau$? This seems a bit weird to ask because we could have a million neurons in one layer and a single neuron in the next one. It turns out we can say which way this quantity goes anyway.

> **Proposition 16 (Moving the cut).** Suppose we have a strictly layered class with a prior $\rho_0(v)=\prod_{j=1}^T\rho_{0,j}(v_j)$. Write $F=-\frac1\beta\log Z$ for the free energy of the entire model. Then at every cut,
>
> $$
> \boxed{
> \mathcal I_\tau+\beta\mathbb E_\rho[F_{>\tau}(S^\tau)]=\beta F.
> }
> $$
>
> Furthermore, writing $\rho_{<\tau}$ for the marginal posterior over the parameters before layer $\tau$,
>
> $$
> \begin{aligned}
> \mathcal I_\tau-\mathcal I_{\tau-1}
> &=\mathbb E_{\rho_{<\tau}}
> D_{\mathrm{KL}}\big(
> \rho(v_\tau\mid v_{<\tau})\Vert\rho_{0,\tau}
> \big)\\
> &\geq 0.
> \end{aligned}
> $$
>
> At the input we take $\mathcal I_0=0$ and $F_{>0}(S^0)=F$ since the inputs are fixed.

**Proof.** Suppose we pick some particular set of weights $v_{\leq\tau}$ for the first $\tau$ layers. Summing over the remaining weights gives us the marginal posterior $\rho_{\leq\tau}$. For $S=S^\tau(v_{\leq\tau})$ we have

$$
\frac{\rho_{\leq\tau}(v_{\leq\tau})}{\rho_{0,\leq\tau}(v_{\leq\tau})}
=\frac{Z_{>\tau}(S)}{Z}
=\frac{\rho_\tau(S)}{\Omega_\tau(S)},
$$

where the last equality is Proposition 14. Take logs and average all three expressions over programs drawn from the posterior to get

$$
D_{\mathrm{KL}}(\rho_{\leq\tau}\Vert\rho_{0,\leq\tau})
=\beta F-\beta\mathbb E_\rho[F_{>\tau}(S^\tau)]
=\mathcal I_\tau.
$$

Now the parameters up to layer $\tau$ are just the parameters up to layer $\tau-1$ together with $v_\tau$. Since the prior factorizes, the log of the ratio of the two probabilities of the early weights splits into

$$
\log\frac{\rho_{<\tau}(v_{<\tau})}{\rho_{0,<\tau}(v_{<\tau})}
+
\log\frac{\rho(v_\tau\mid v_{<\tau})}{\rho_{0,\tau}(v_\tau)}.
$$

Averaging the first term gives $\mathcal I_{\tau-1}$ and averaging the second gives the conditional KL term above. $\blacksquare$

The slightly surprising part of the proof is that we can get exactly the same KL divergence by looking at a table of activations as we get by looking at *all the parameters which produced it*. Why does this work? Well, if two choices of the early weights produce the same table, every single way of finishing the computation gives the same loss for both choices. So the data have no way of changing the relative probabilities of those two sets of weights. Any change in their probabilities relative to the prior is completely accounted for by the change in probability of the table.

Since we get the same $F$ wherever we put the cut, we have

$$
\boxed{
\begin{aligned}
&\mathbb E_\rho[F_{>\tau-1}(S^{\tau-1})]
-\mathbb E_\rho[F_{>\tau}(S^\tau)]\\
&\qquad=\frac1\beta(\mathcal I_\tau-\mathcal I_{\tau-1})\geq 0.
\end{aligned}
}
$$

At the output all that is left of the original free energy $F$ in the remaining computation is $m\mathbb E_\rho[L]$. **Each time we move the cut forward one layer, the drop in expected remaining free energy is exactly $1/\beta$ times the information in nats we gained about that layer given the previous ones.**

This all actually tells us something that is somewhat intuitive but now is formally true. Early layers favour features that are cheap to produce and give the later layers many ways to get the answer right. 

### Renormalization

There is one other thing worth pointing out here. Recall from Part 4 that we can write the evolution of our table of activations as

$$
S^\tau=U_\tau(S^{\tau-1},v_\tau).
$$

Well, suppose we have already integrated out everything after layer $\tau$. What happens if we integrate out one more layer? We get

$$
\boxed{
F_{>\tau-1}(S)
=-\frac1\beta\log
\mathbb E_{v_\tau\sim\rho_{0,\tau}}
\left[
e^{-\beta F_{>\tau}(U_\tau(S,v_\tau))}
\right].
}
$$

This is actually quite interesting. We can start with the loss function at the output of the model and successively integrate out layers of the model, producing a new effective energy function at every step. Eventually we get rid of the entire model and are left with the free energy we started this post with.

Those of you familiar with statistical mechanics might recognize this as looking an awful lot like renormalization. We have some collection of degrees of freedom, we integrate out some subset of them and we get a new effective theory describing the remaining degrees of freedom. The strictly layered structure of our programs gives us a particularly natural order in which to do this.

Now recall that our original loss function is just a sum of losses over individual datapoints. However, when we integrate out a layer we have to use the same weights for every datapoint. As a result, the effective energy function we get is generally no longer a sum of independent terms for each datapoint. We have generated interactions between them.

## Conclusion
So we have come back to one of the things that motivated this series in the first place. We started with a collection of datapoints and a model which we suggested we could think of as a field mediating interactions between them. We can now integrate out this field, one layer at a time, and study how the interactions between datapoints change as we do so.

This is going to be the final post for the first half of this series. The first half has really been meant to establish what is effectively the groundwork for the equilibrium picture. The second half of the series is going to look more at actual learning dynamics and how the many-body interpretation naturally lends itself to studying this regime. Before that however, we are going to do a post summarizing all of the stuff we have done so far to hopefully make it all make a bit more sense.