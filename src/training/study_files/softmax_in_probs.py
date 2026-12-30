"""
Softmax converts unnormalized logits z into a probability distribution p:

    p_i = exp(z_i - m) / sum_j exp(z_j - m),   where m = max(z)

Subtracting m caps the largest exponent at exp(0) = 1, preventing exp() overflow.
In log space, the quotient rule ln(A / B) = ln(A) - ln(B) turns division into
subtraction

    log_probs_i = ln(p_i) = (z_i - m) - ln(sum_j exp(z_j - m))

Cross-entropy loss is the negated log-probability at the target class y:

loss = -log_probs[y]

log_exp_sum = torch.log(exp_sum) # ~0.5921 -> log-normalizer that we can subtract from shifted logits to get log-probabilities
This is the key of this computation: we are computing the denominator in log space so that our operations are stable and result in correct log-softmax outputs

Extra notes on euler's number e and numerical stability:

- Raw logits can be negative, zero, or arbitrarily large, so you can't just divide them by their sum to get valid probabilities.

- Raising e to each shifted logit (exp(z_i - m)) maps every score into the
    strictly positive domain (0, +inf) while preserving relative gaps as
    multiplicative ratios: exp(a) / exp(b) = exp(a - b).

- Because all terms are now strictly positive, their sum exp_sum = sum_j exp(z_j - m) is a valid normalizer that we can use
dividing by exp_sum gives probabilities, and subtracting log(exp_sum) from the shifted logits gives log-probabilities.
"""

import torch

torch.manual_seed(42)

logits = torch.tensor([0.1353, 1.0, 0.0498])  # raw scores; convention: unnormalized log-space
target = 1

m = logits.max()  # 1.0 -> max logit for shift-invariance
logits_shifted = logits - m  # [-0.8647, 0.0000, -0.9502] -> max pinned at 0
exp_sum = torch.exp(logits_shifted).sum()  # ~1.8078 -> total shifted mass (>= 1.0)
log_exp_sum = torch.log(exp_sum)  # ~0.5921 -> log-normalizer that we can subtract from shifted logits to get log-probabilities
log_probs = logits_shifted - log_exp_sum  # [-1.4568, -0.5921, -1.5423] -> log-softmax outputs
loss = -log_probs[target]  # ~0.5921 -> cross-entropy loss for class 1

# Quick verification against the docstring example
probs = torch.exp(log_probs)  # [0.2330, 0.5532, 0.2138] -> sums to 1.0
assert torch.isclose(probs.sum(), torch.tensor(1.0))
assert torch.isclose(loss, -torch.log(probs[target]))

"""
Additional insight: pairwise differences are invariant.

The differences from class 1 to the other classes are the same before and after
log_softmax:

    pair                    logits difference            log_probs difference
    class 1 - class 0       1.0000 - 0.1353 = 0.8647.     -0.5921 - (-1.4568) = 0.8647
    class 1 - class 2       1.0000 - 0.0498 = 0.9502.     -0.5921 - (-1.5423) = 0.9502

Log_softmax subtracts one scalar offset Cfrom every logit:

    C = m + ln(sum(exp(z_j - m))) log_probs = logits - C

For these logits, C = 1.0000 + 0.5921 = 1.5921.

Subtracting C changes each class's absolute log probability, but it preserves
pairwise margins: log_probs_i - log_probs_j = (logits_i - C) - (logits_j - C) = logits_i - logits_j

Consequently, softmax/log_softmax preserve rankings, argmax, and relative
probability ratios. The important change is that the log probabilities now
satisfy the normalization contract: sum(exp(log_probs)) = 1

The normalization is also what makes cross-entropy meaningful.

The forward result is only half of the story. For target class y, cross-entropy
is

    L = -log(p_y)

where p = softmax(z). We can derive the gradient by writing p_y explicitly:

    p_y = exp(z_y) / sum(exp(z_j))
    L = -z_y + log(sum(exp(z_j)))

For each logit z_i,

    dL/dz_i = p_i - y_i


For the logits in this script:

    p = [0.2330, 0.5532, 0.2138]
    y = [0,      1,      0]
    
    dL/dz = p - y = [-0.2330, 0.4470, -0.2138]

The middle value is negative because class 1 is the target. During gradient
descent, z <- z - learning_rate * dL/dz, so a negative target gradient moves
the target logit upward. The rival gradients are positive, so their logits move
downward.

The log-softmax formulation exposes this cancellation naturally and also
avoids computing exp(z) directly in the loss. Call .backward() after
L = -log_probs[target] to obtain dL/dz, but the returned tensor is a gradient,
not the updated logits. PyTorch optimizers apply the update.

"""