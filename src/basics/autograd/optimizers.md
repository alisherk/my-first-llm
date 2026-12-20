# Optimizers

PyTorch optimizers use gradients to update a model's parameters and reduce its loss.

## SGD optimizer

Basic stochastic gradient descent (SGD) is a simple starting point. It uses the
current gradient to move each parameter in the direction that reduces the loss:

```text
new_parameter = old_parameter - learning_rate * gradient
```

For example, if `w1=2.2`, its gradient is `-0.0898`, and the learning rate is
`0.1`:

```text
w1 = 2.2 - 0.1 * (-0.0898)
   = 2.20898
```

The negative gradient makes `w1` increase. In PyTorch, the training step looks
like this:

```python
optimizer = torch.optim.SGD([w1, b], lr=0.1)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Basic SGD uses the current gradient only; unlike Adam, it does not keep moving
averages of past gradients.

## Adam optimizer

Adam combines two ideas:

- **Momentum:** remember the recent direction of the gradients.
- **Adaptive learning rates:** scale each parameter's update using its recent gradient sizes.

For each parameter, Adam keeps two moving averages (`g` is the current gradient):

1. `m` tracks the average gradient (the update direction). Smoothes the gradient direction over time.
2. `v` tracks the average squared gradient (the recent gradient size). v smoothes the squared gradient over time.
       (imagine gradient suddently becames very large; without v, the update could be too big and destabilize training)

At each training step, Adam:

1. Gets the current gradient from `loss.backward()`.
2. Updates `m` and `v` using the current gradient and their previous values.
3. Corrects these averages for their initial zero values, giving `m_hat` and `v_hat`.
4. Updates the parameter:

   ```text
   parameter -= learning_rate * m_hat / (sqrt(v_hat) + epsilon)
   ```

In short, Adam moves each parameter in a smoothed gradient direction and adapts
the step size based on that parameter's recent gradients. `epsilon` prevents
division by zero.

Common defaults are `beta1=0.9`, `beta2=0.999`, and `epsilon=1e-8`.

### One-weight example

Assume the only parameter is `w1`, starting at `2.2`, and its gradient is
`-0.0898` (as in `torch_autograd.py`). Use the same input `x1=1.1` and target
`y=1`, keep `b=0`, and set the learning rate to `0.1`. Adam starts with `m=0`
and `v=0`.

On the first step, using the default `beta1=0.9` and `beta2=0.999`:

```text
m = 0.1 * -0.0898 = -0.00898 -> tracks the average gradient
v = 0.001 * (-0.0898)^2 = 0.000008064 -> tracks the average squared gradient

m_hat = m / (1 - 0.9)     = -0.0898
v_hat = v / (1 - 0.999)   =  0.008064

w1 = 2.2 - 0.1 * m_hat / (sqrt(v_hat) + epsilon)
   ≈ 2.3
```

The negative gradient makes Adam increase `w1` in this step. The optimizer
stores `m` and `v`; the corrected values `m_hat` and `v_hat` are recalculated
each step.

On the second step, `w1` is now about `2.3`. The forward pass and loss are
recomputed, giving a new gradient:

```text
g = x1 * (sigmoid(w1 * x1 + b) - y)
  = 1.1 * (sigmoid(2.3 * 1.1) - 1)
  ≈ -0.08116
```

Adam uses this gradient and the previous `m` and `v`:

```text
m = 0.9 * -0.00898 + 0.1 * -0.08116
  ≈ -0.01620
v = 0.999 * 0.000008064 + 0.001 * (-0.08116)^2
  ≈ 0.00001464

m_hat = m / (1 - 0.9^2)       ≈ -0.08525
v_hat = v / (1 - 0.999^2)     ≈  0.007325

w1 = 2.3 - 0.1 * m_hat / (sqrt(v_hat) + epsilon)
   ≈ 2.40
```

So each step gets a fresh gradient, updates the stored `m` and `v`, then uses
their newly bias-corrected values to update `w1`.
Adam smooths the gradient direction over time with  m , while  v  adjusts each parameter’s 
update scale using recent squared-gradient magnitudes. So it can make training updates less jumpy than plain SGD

## AdamW optimizer

AdamW uses Adam's `m` and `v`, but applies **weight decay** separately from
the gradient update. Weight decay gently pulls parameters toward zero, which
can help reduce overfitting. It does not necessarily make a weight smaller
on every step: the gradient update can move it in the opposite direction.

For comparison:

- **Adam:** by default, adds the weight decay term to the gradient before
  updating `m` and `v`.
- **AdamW:** uses the loss gradient to update `m` and `v`, and applies weight
  decay directly to the parameter. This is called *decoupled weight decay*.

The AdamW update is:

```text
new_parameter = old_parameter
                - learning_rate * weight_decay * old_parameter
                - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
```

### One-weight example

Use the first Adam step above: `w1=2.2`, learning rate `0.1`, and a gradient
update of approximately `+0.1`. With `weight_decay=0.01`:

```text
weight decay    = 0.1 * 0.01 * 2.2 = 0.0022
new w1          = 2.2 - 0.0022 + 0.1
                = 2.2978
```

The gradient update increases `w1`, while weight decay pulls it toward zero.
Without weight decay, the same Adam update would give approximately `2.3`.

In PyTorch, create the optimizer once and reuse it across training steps:

```python
optimizer = torch.optim.AdamW([w1], lr=0.1, weight_decay=0.01)

# For each training step, recompute loss, then:
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

With `weight_decay=0`, AdamW behaves like Adam when their other settings match.
PyTorch defaults differ: AdamW uses `weight_decay=0.01`, while Adam uses `0`.
