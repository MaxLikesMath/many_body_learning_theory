# The learning theory many-body correspondence, Part 7. When does a prediction of learning wear out?

*Proposed continuation. AI-assisted draft. The mathematical details, experiments, and negative results are linked at the end.*

## Introduction

Suppose I give you a neural network in the middle of training. You get the weights, all the data, the optimizer and everything the optimizer remembers. I get to pick the next minibatch at random.

How much can you tell me about what the network is about to learn?

There is a slightly annoying thing about doing this experiment. If you tell me that the loss will go down, there are circumstances in which you can be very successful without my ever giving you the network. So let's ask something a little more specific.

Take the neurons in a hidden layer and fit the best linear reader of the labels. Now let the reader multiply pairs of neurons together. How much does this help? Call the difference $G$. Do this at each of three layers. I want you to tell me which layer is going to see the largest *increase* in $G$. If they all go down, you get credit for picking the one that goes down least.

In [the earlier experiment](../results_descriptions/optimizer-dynamics.md), we could do this about 72.5% of the time one step ahead. At 32 steps we were down to 49.4%. Our estimates of the size of the change were getting rather embarrassing by this point.

One fairly reasonable explanation is that I keep getting to pick new minibatches. If we wait long enough, surely I can make your prediction wrong.

It turns out there is a fairly simple way to check this.

## Train the same network 32 times

Stop training. Make 32 copies of the entire program, including Adam's buffers if we're using Adam. Train each copy with independently drawn batches. Now there are 32 answers to the question.

Take the first sixteen answers. Have them vote on which layer wins. See how often this agrees with the other sixteen. We do this at three points in each of 96 training runs. We reuse the digit recognition and Abalone problems and the same networks from the previous study.

At 256 updates the vote got **85.8%** right.

This is quite a bit of agreement. It's also an expensive way to make a prediction. The reason to do it is that whatever information lets us predict this well was already available at the point where we made the copies. All the randomness we used to come up with our answer was independent of the randomness used to grade it.

You can actually have more disagreement about the network's weights at a later time and *less* disagreement about what is happening to a representation. For example, two copies may make somewhat different improvements to the linear reader at a layer. If the typical improvement is getting large compared to that difference, it can be quite easy to tell which way it's going.

![Which predictions survive as training continues?](../experiments/effective_dynamics/results/forecast.png)

There's an important qualification here. Large changes early in training account for a lot of the signal in these averages. At our latest checkpoint almost half the mean squared 32-step change in $G$ was attributable to future batch randomness. At our earliest checkpoint it was less than two percent. You really do want to ask *when* you're making the prediction.

## What is it that changes?

Recall from [Part 5](mbl5.md) that we can expand the data in interactions between data units and the program in interactions between program units. A weight is in a rather interesting position in this construction. It gets to see one computation on the way in and another one on the way out.

Let $h$ be the input to this weight, and $s$ be how much the eventual output cares about a change just after the multiplication. The derivative of the output with respect to the weight is $hs$. So a pattern $a$ in the data exerts a pressure

$$
 F_i(a)=\langle a,h s\rangle.
$$

The point of having gone to all the trouble of constructing a multiplication tensor is that we can ask which interactions in $h$ can combine with which interactions in $s$ to produce something the pattern cares about. And if $a$ is invisible to the old linear readers, a constant $s$ is of no use here. It would only give us another multiple of $h$.

Now suppose two patterns both care about the same weights. If we push the network to fit $b$, how much does that help it fit $a$? For a small gradient step, with positive scales $\rho_i$ on the weights, we get our old data coupling

$$
 C(a,b)=\sum_i \rho_i F_i(a)F_i(b).
$$

Here is a slightly more interesting question. Suppose we spend some time learning a *third* pattern $c$. How much does that change how helpful $b$ is to $a$?

Write $V_c=\sum_i \rho_i F_i(c)\partial_i$. The answer to first order is

$$
 V_c C(a,b)=\sum_i\left[
 (V_c\rho_i)F_i(a)F_i(b)+
 \rho_i(V_c F_i(a))F_i(b)+
 \rho_i F_i(a)(V_c F_i(b))\right].
$$

Even when we leave the scale alone there are two fields to change. And to change each field there are two computations to change, since $V_c(hs)=(V_c h)s+h(V_c s)$. This last term is easy to forget. A weight can get exactly the same inputs tomorrow and have a completely different effect on the output.

We can now ask what learning $d$ does to *that*. This rapidly becomes an awful lot of stuff to keep track of. In special coordinates we have arrived at the [neural tangent hierarchy](https://proceedings.mlr.press/v119/huang20l.html). Our interaction basis gives us some extra questions to ask about the terms. Which are forbidden by the atoms involved? Which have zero measured moments? Which can return to affect a reader that we care about?

## Throwing things away

In [Part 6](mbl6.md) we integrated out parts of a program to get an effective energy. Here there's a funny consequence of doing the analogous thing to the dynamics. We can give SGD a memory.

Suppose we measure some collection of observables. For any observable $f$, let $Kf$ be its average value after one training step, as a function of the current program. Let $P$ project onto the functions we are keeping and $Q=I-P$.

Start with one of the things we keep. Apply $K$ twice and look at the part we keep at the end. We get

$$
 PK^2P=(PKP)^2+PKQKP .
$$

I like this equation because you can see pretty much the entire problem in it. If we had thrown away the other interactions after the first step we would have missed the second term. Something we care about can depend on something we don't measure, which in turn depends on something we do measure.

If the excursion lasts longer we get terms like $PKQ(QKQ)^j QKP$. Keeping track of them gives a memory equation. Nothing in this argument required an optimizer with a momentum buffer.

Does the memory help? We fit a little model advancing six reader scores and six auxiliary measurements every sixteen steps. We then eliminated the auxiliaries. We can compare keeping the information from their initial values with also allowing them to pick up information from the readers and send it back.

At 256 steps including the returns reduced the normalized magnitude error from 0.784 to 0.683. It helped even on ordinary SGD in that comparison. But on SGD we could do a bit better still by leaving out the auxiliaries altogether. You can find a real effect inside an approximate model and still have a bad reason for making the model more complicated.

## How much can we safely throw away?

There is a useful trick here. Imagine expanding one observable in program interactions. Give each coefficient a cost which increases exponentially with the number of atoms it touches. Suppose we can show that one training update doesn't increase the total absolute coefficient mass, or the total cost. We can check both statements on individual basis functions.

If we throw away every interaction of order greater than $r$, each unit we throw away has cost at least $m^{r+1}$, where $m>1$ is our cost per atom. Once we've paid for discarding a term, we don't have to pay for it again. Its descendants can come back into the low orders, but they cannot have more total mass than what we already paid for.

Starting with an order-$p$ basis function, our error in absolute coefficient mass is consequently at most $m^{p-r-1}$, **for as many steps as we want**. The [proof](../results_descriptions/effective-dynamics.md#7-an-order-sensitive-sufficient-condition) also handles a growing budget. There's a little example where a randomly selected site multiplies itself by a neighbor and occasionally sites get reset. You can work out how much resetting suffices to get this bound.

I would very much like to be able to tell you the numbers for a real neural network here. We don't have them. Checking a few forecasts along a trajectory is a substantially easier problem than controlling what every basis function can do to every other one.

## A surprise about three layers

There is another way you might think higher orders should get small. Change three layers by a small amount $e$. Measure everything that happens when you change each one separately, and everything extra that happens when you change them in pairs. Surely what's left from changing all three should go like $e^3$?

It does beautifully if you hold the ReLU gates fixed. Let the gates change and we measured an exponent around **1.69** for the size of the three-layer term on our one-step digit MLP updates.

Here's a tiny calculation that makes this less mysterious. Take a single ReLU,

$$
 (x+v_1+v_2+v_3)_+ .
$$

Start all three parameters at zero and try setting each to $e$. If $-3e<x<-2e$, the neuron only turns on if we change all three. The entire effect is a three-body term. On a good fraction of that interval it's of size comparable to $e$.

With a smooth positive density there are order $e$ examples in this window as a fraction of the data. Square the effect, average, then take a square root. We get $\sqrt{e^2 e}=e^{3/2}$. And the same argument works if you put five parameters in the sum.

![What escapes a low-order description, and what happens when gates switch](../experiments/effective_dynamics/results/structure.png)

A finite data table will eventually run out of examples sufficiently close to zero if it has a positive minimum margin. The interesting question is which regime we're actually in at the size of step the optimizer takes.

## So can we make the prediction?

We tried two fairly different things. The first is to rebuild the interaction products and update the error on the whole dataset at every proposed step. For Adam we can also work out the second moment of the pressure from a random minibatch. This matters because squaring the average pressure misses the fluctuations that enter Adam's denominator.

At 256 steps this got **78.3%** of winning layers right, compared to **46.3%** with the old frozen approximation on these checkpoints. But it cost more than simply training the network. In fact running *one* independent stochastic copy and using its answer got **81.5%**.

The second idea was to keep three numbers for each reader. How well does it work? How much did that change over the past sixteen steps? And how much would today's optimizer direction help it? Use other training runs to learn how those numbers predict the next change at this stage of training.

This got **62.8%**. The size of the prediction error was about 48% of the size of the change, compared with almost twenty times the size of the change for the frozen calculation. At this horizon the little regression even got the magnitudes slightly better on average than rebuilding the fields. But simply using an extra measurement from the past in place of the current pressure got 60.4% of the layers right. We can't confidently distinguish those two layer accuracies here.

There is a sense in which I think the most interesting result is still the first experiment. We gave the future sixteen votes, and the other sixteen futures mostly agreed with them. There is enough structure in the present program to tell us quite a lot about the future organization of the computation. The open question is how much of the program we have to look at to see it.

[Mathematical notes](../results_descriptions/effective-dynamics.md) · [Results and counterexamples](../results_descriptions/effective-evidence.md) · [Code and data](../experiments/effective_dynamics/README.md) · [Lean formalizations](../MBL/Dynamics.lean)
