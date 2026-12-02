# CrossEntropyLoss

## Key points:

What it does for one sample: it takes the softmax prop of the label indicated output.
Why: 
   - Problem: with 60 000 samples the product is tiny (like 10⁻⁵⁰⁰⁰). Floats can't store it, and a product is hard to work with.
   - take the probability the model gives to the correct class for each sample, and multiply them all, meaning what's the prob of all samples give the right ans? and that's the prod. of all one-hot probs
   



## What it does

`nn.CrossEntropyLoss` measures how wrong a classifier's prediction is.

- Input: raw scores (logits) per class, shape `[batch, classes]`, and the true
  class index per sample, shape `[batch]`.
- It applies softmax to the logits, which turns them into probabilities that sum to 1.
- It takes the probability `p` of the true class and returns `-log(p)`.
- It averages this over the batch.

How the loss changes with `p`:

| p of true class          | loss  |
| ------------------------ | ----- |
| 1.0 (sure and right)     | 0     |
| 0.5                      | ≈0.69 |
| 0.01 (sure and wrong)    | ≈4.6  |

Confident wrong answers cost a lot.

Common mistakes:

- Do not put softmax at the end of the model. The loss already does softmax inside.
- Targets are class indices (`3`), not one-hot vectors.

Sanity check: a random model starts at about `log(num_classes)`. For 10 classes
(MNIST, CIFAR-10) this is ≈2.30.

## Why `-log(p)` and not e.g. `1/p - 1`

The main reason is the gradient. With softmax in front:

- `-log(p)`: the gradient with respect to the logits is `p - y`, where `y` is
  the one-hot target.
  - It always stays between -1 and 1.
  - It is large when the model is wrong and goes to 0 when the model is right.
- `1/p - 1`: the gradient for the true class is `-(1-p)/p`.
  - At p = 0.001 this is about -1000. The gradient explodes.
  - Training becomes unstable. Very wrong samples dominate the update.

Other reasons:

- It follows from maximum likelihood (next section). `1/p - 1` does not come
  from any goal like this.
- It is numerically stable: log-softmax can be computed safely with the
  log-sum-exp trick, so softmax never underflows to 0.

## Where it comes from: maximum likelihood

1. Goal: the model should give high probability to the correct answer on every
   training sample.
2. One number for the whole dataset: multiply the probabilities of the correct
   class over all samples.
   - Example: p₁ = 0.9, p₂ = 0.8, p₃ = 0.5 → 0.9 × 0.8 × 0.5 = 0.36.
   - This number is the "likelihood": the chance that the model predicts the
     whole dataset correctly.
   - "Maximum likelihood" means changing the weights to make it as big as possible.
3. Problem: with 60 000 samples the product is tiny (like 10⁻⁵⁰⁰⁰). Floats
   can't store it, and a product is hard to work with.
4. Fix: take the log.
   - log turns a product into a sum: log(a·b·c) = log a + log b + log c.
   - log only goes up when its input goes up, so making the log bigger makes
     the product bigger too.
5. Flip the sign, because optimizers minimize:
   - minimize −(log p₁ + log p₂ + log p₃ + …)
   - Each term is `-log(p)` for one sample. That is cross-entropy. PyTorch
     takes the mean instead of the sum, which only scales it.

So `-log(p)` is not an arbitrary choice. It is "maximize the probability of the
whole dataset", rewritten so it is easy to compute.

## The independence assumption

Step 2 multiplies probabilities, so it assumes the samples are independent. The
predictions all come from the same network, but this is not a problem. The
independence is about the data:

- Fix the weights. Then the model gives a probability for each sample.
- For fixed weights, the label of sample 1 says nothing extra about the label
  of sample 2. Whatever the samples share is already in the weights.
- Statisticians call this "independent given the parameters" (conditional
  independence).

Coin example:

- One coin, with unknown bias θ (the chance of heads).
- All flips come from the same coin, just like all predictions come from the
  same network.
- For a fixed θ, the flips are still independent: P(H, H, T) = θ · θ · (1−θ).
- Maximum likelihood finds the θ that makes this product largest.
- The network's weights play the role of θ. There are just millions of them.

Where it fails: it is an assumption about how the data was collected (i.i.d. =
"independent and identically distributed"). It breaks when samples depend on
each other, for example frames of one video, words in one sentence, or
duplicate images. The loss is still used, but the "probability of the dataset"
story is then only approximately true.
