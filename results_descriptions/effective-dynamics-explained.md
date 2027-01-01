# How much of learning can we predict?

Imagine pausing a neural network during training. In some layers, a weighted sum of neuron activities already tells us a lot about the answer. In others, it helps to look at which neurons fire together. Can we predict where that extra benefit will grow most over the next 256 updates?

**On the two tasks we tested, much of that change was predictable.** Our original method picked the right layer 46% of the time. Updating the interactions as training progressed raised that to 78%. The catch is that the second method still had to follow every weight. Can we get the same result by tracking just a few quantities? So far, we have a partial answer.

## What changed inside the network?

Suppose we want to tell which digit an image contains. We pause training and give a separate predictor, called a *reader*, the activity of the neurons in one hidden layer.

- A **linear reader** can add up neuron activities with different weights.
- A **quadratic reader** can also use products such as $h_1 h_2$. This lets it pick up signals that depend on how two neurons behave together.

At layer $\tau$, we call their scores $A_{\tau,1}$ and $A_{\tau,2}$. A score of $0$ means the reader did no better than a constant guess. A score near $1$ means it recovered almost all the target signal. The extra benefit of products is

$$
G_\tau = A_{\tau,2} - A_{\tau,1}.
$$

Suppose the linear score rises from $0.50$ to $0.60$ and the quadratic score rises from $0.70$ to $0.75$. Both readers improved. But the advantage of products fell from $0.20$ to $0.15$. **The simpler reader caught up a little.** This is one way a representation can become easier to use.

We forecast the change over $H$ updates,

$$
\Delta_H G_\tau = G_\tau(t+H) - G_\tau(t),
$$

and pick the layer with the largest signed change. If the three changes are $-0.05$, $-0.01$ and $-0.03$, layer two wins because it lost the least. All the accuracy figures below refer to picking this layer.

## How much can random minibatches change the answer?

We trained networks with three hidden layers to recognize digits or predict the number of rings in an abalone shell. We tried three ways to update the weights, SGD, momentum and Adam.

At three checkpoints in each of 96 training runs, we copied the weights and optimizer state **32 times**. Each copy continued with independently sampled minibatches. We let 16 copies vote on the winning layer, then checked their vote against the other 16.

At 256 updates, **the vote was right 85.8% of the time**. Even as the weights of different copies drifted apart, they often agreed about which layer would win. That tells us the original forecast missed a lot of predictable structure. The vote is an expensive reference and gives no exact ceiling on accuracy.

Timing mattered. For a 32-update forecast starting early in training, random minibatches accounted for about 2% of the mean squared change in $G$. Starting at step 256, they accounted for about 48%. The large early changes make the overall results look more predictable than some later stages were.

## Why did the original forecast go wrong?

In the many-body picture, a data pattern $a$ can influence many weights. For each weight $v_i$, its **interaction field** is

$$
F_i(a) = \left\langle a,\frac{\partial f}{\partial v_i}\right\rangle.
$$

Imagine nudging one weight and watching the network's output $f$ change across many examples. The field measures how closely that change lines up with the pattern. When two patterns favor the same changes to shared weights, learning one can help the other. When they pull in opposite directions, they can compete.

Training changes both the signal arriving at a weight and how strongly later layers respond to it. So **learning one pattern can change how two other patterns interact**.

The original forecast kept today's fields and reader sensitivities fixed while advancing the optimizer's memory. The refreshed forecast recomputed the fields at each proposed step and measured the readers again at the end. For Adam it also accounted for how gradients vary across minibatches.

| Updates ahead | Frozen fields | Refreshed fields | Small fitted forecast | One independently trained copy |
|---:|---:|---:|---:|---:|
| 1 | 74.8% | 75.5% | 72.3% | 66.6% |
| 8 | 64.2% | 77.2% | 54.8% | 70.4% |
| 32 | 53.6% | 76.7% | 53.5% | 72.9% |
| 256 | 46.3% | 78.3% | 62.8% | 81.5% |

These comparisons use the same checkpoints and scoring copies. The earlier study averaged over more starting times, which is why its frozen scores differ.

**Getting the size of the change right is a separate test.** At 256 updates, the frozen forecast made almost 20 times as much absolute error as simply predicting zero change. Refreshing cut that to about half the error of predicting zero. Several things changed together in that calculation, so we cannot attribute the whole gain to updating the fields alone.

One clue came from comparing measurements 16 updates apart. Runs with an unusually high $G$ tended to stay high relative to other runs. An unusually fast rise in $G$ told us little about how fast it would rise later. The median correlation was $0.93$ for the level and just $0.03$ for its changes.

## Can a few measurements do the job?

The small forecast used three numbers per score. It took the current value, its change over the past 16 updates and the change suggested by today's interaction field and optimizer. We fitted a separate rule for each horizon using other training runs, accounting for the training stage.

At 256 updates it picked the layer less reliably than refreshing, yet estimated the size of changes slightly better. In a representative digit experiment, it cost about **70 training steps** to compute, excluding the earlier work of fitting it. Refreshing cost **867 steps**. Continuing one copy and measuring its readers cost **404 steps**.

How much did the interaction field add? Replacing it with another recent change gave 60.4% accuracy versus 62.8% with the field. The uncertainty in that difference includes zero. At 32 updates the evidence was stronger, with a gain of 4.2 percentage points and a 95% bootstrap interval from 1.8 to 6.5 points.

## What does the mathematics establish?

A stronger goal is to find a short list of measurements that lets us **predict the next values on the list, then repeat**. This property is called *closure*.

Let $K$ give the expected value of a measurement after one training step. Let $P$ keep the part we can express using our chosen list, and let $Q=I-P$ keep the rest. There is an exact identity,

$$
P K^2 P = (P K P)^2 + P K Q K P.
$$

The first term predicts twice using only the list. The second term captures information that leaves the list on one step and matters again on the next. This creates a kind of memory even in plain SGD, where the optimizer itself stores no momentum.

If $QKP=0$, the list is closed. Repeating the exact one-step rule then gives the correct average over possible futures. The proofs also bound error when little escapes and later steps limit how much errors grow. **We have yet to verify those conditions for these networks.**

We tested this idea by fitting a single rule and repeating it every 16 updates. Including returning information helped on average. For SGD alone, it gave no clear advantage over simply leaving out the extra variables.

## How far does the evidence go?

- **Products can give advance warning.** Knowing the quadratic scores improved predictions of later linear gains. We have no evidence that every feature must pass through a quadratic stage before becoming linearly readable.
- **Pairs explain a lot locally.** In a separate digit experiment, accounting for pairs of changed layers cut reconstruction error from 3.38% to 0.99% after one update. After 256 updates it fell from 57.61% to 18.13%. This test supplied the final weights. It measures how layers worked together after the fact.
- **The reader matters.** The main test fitted and scored readers on the same labeled examples held out from network training. Fitting and scoring on separate examples preserved only 66% of the winning layers. We should be cautious about inferring what the network itself uses or what generalizes to new examples.

The strongest evidence is that copies of the same network can agree on how a representation will change even as their weights diverge. A small set of measurements captures some of that regularity. The open question is whether one rule can keep updating those measurements accurately through training, across stages and on new tasks.

[Forecast plots](../experiments/effective_dynamics/results/forecast.png) · [Full experimental evidence](effective-evidence.md) · [Mathematical results and proofs](effective-dynamics.md)
