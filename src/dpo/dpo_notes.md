# Direct Preference Optimization (DPO) Notes

Direct Preference Optimization (DPO) is a training method that aligns an AI model with human preferences by directly adjusting the model's probabilities—pushing up the likelihood of preferred answers and pushing down the likelihood of rejected answers—without needing a separate reward model or a reinforcement learning loop.

## Quick Analogy

Think of training a chef:

- RLHF (PPO): Hire a food critic (reward model), have the chef cook dishes, ask the critic to score them, and use trial-and-error coaching (RL) to improve.

- DPO: Hand the chef pairs of dishes side-by-side—"This one is better than that one"—and directly adjust their recipes so they favor the better dish over the worse one, without needing a separate critic at all.

## Formula

The DPO objective can be expressed as:

```math
\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]
```

Specifically, $`\mathcal{L}_{\text{DPO}}`$ is the loss function that outputs a scalar value each step to drive backpropagation. Minimizing it increases the implicit reward margin of the preferred response ($`y_w`$) over the rejected one ($`y_l`$) relative to the frozen reference model ($`\pi_{\text{ref}}`$), shifting $`\theta`$ toward the better response without needing a separate reward model.

Inside sigma function $`\sigma(\cdot)`$, we compute the ratio and log scaling operation twice: once for the preferred response $`y_w`$ and once for the rejected response $`y_l`$. And then we subtract the rejected copy from the winning copy to get the final logit that goes into the sigmoid.

### Step-by-Step Inside the Brackets

- Ratio (divide): $`\dfrac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}`$ compares how likely your trainable model ($`\pi_\theta`$) is to output $`y`$ versus the frozen reference model ($`\pi_{\text{ref}}`$).
- Log: Turns that ratio into a log-ratio (and in code, division becomes subtraction: $`\log \pi_\theta - \log \pi_{\text{ref}}`$).
- Scale by $`\beta`$: Controls the strength of the KL anchor. (KL stands for Kullback-Leibler divergence or relative entropy, which measures how much one probability distribution diverges from a reference distribution.)
- Subtract: Winning minus losing gives the margin.

### What $`\log \sigma(\text{margin})`$ Does to That Difference

- Big positive margin ($`y_w`$ much stronger than $`y_l`$): $`\sigma(\text{margin}) \to 1`$, so $`\log \sigma(\text{margin}) \to 0`$ (and with the leading minus sign, loss $`\to 0`$).
- Zero margin (tie): $`\sigma(0) = 0.5`$, so $`\log(0.5) \approx -0.693`$ (loss $`\approx +0.693`$).
- Negative margin ($`y_l`$ still beating $`y_w`$): $`\sigma(\text{margin})`$ is small and negative in log-space, so loss grows large and pushes gradients to widen the gap.

## Quick Symbol Key

- $`(x, y_w, y_l) \sim \mathcal{D}`$—$`\sim`$ means "is distributed as" or "is sampled from." as in "the preference pairs $`(x, y_w, y_l)`$ are drawn from the dataset $`\mathcal{D}`$."
- $`\mathcal{L}`$: The DPO loss function.
- $`x`$: The input prompt.
- $`y_w`$ / $`y_l`$: The winning (preferred) and losing (rejected) responses from your dataset $`\mathcal{D}`$.
- $`\pi_\theta`$: The language model you are currently training (updating weights $`\theta`$).
- $`\pi_{\text{ref}}`$: The frozen reference model (usually the SFT model before alignment) used as an anchor so $`\pi_\theta`$ doesn't drift too far.
- $`\beta`$: A hyperparameter (typically 0.1 to 0.5) controlling how strongly to penalize drifting from $`\pi_{\text{ref}}`$.
- $`\sigma`$: The sigmoid function, $`\sigma(z) = \frac{1}{1 + e^{-z}}`$.
- $`\mathbb{E}`$: The expectation (average) taken over all preference pairs in your dataset/batch.
- $`\mathcal{D}`$: The dataset of preference pairs $`(x, y_w, y_l)`$.

## Advantages of DPO

DPO is a very strong alternative to classic RLHF (PPO). It gives you the same core goal—shifting preferences away from rejected toward chosen relative to $`\pi_{\text{ref}}`$—with far less engineering overhead.

### Why It Often Wins as an Alternative

- Much lighter infrastructure: No separate reward model to train, host, or debug, and no critic/value network competing for VRAM.
- More predictable optimization: Because it behaves like a preference log-likelihood objective rather than an online RL loop, you spend less time fighting policy collapse or reward-model exploitation early on.
- Fast iteration on custom stacks: As you saw with your PreferenceDataset and collate_dpo wrapper in utils.py, it fits cleanly onto an existing PyTorch SFT checkpoint.