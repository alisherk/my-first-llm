"""Feed Forward Network (FFN) module also known as MLP for Transformer blocks."""

import torch

from src.model.config import MODEL_CONFIG


class Gelu(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor):
        return (
            0.5
            * x
            * (
                1
                + torch.tanh(
                    torch.sqrt(torch.tensor(2 / torch.pi)) * (x + 0.044715 * x**3)
                )
            )
        )


class FeedForwardNetwork(torch.nn.Module):
    def __init__(self, config: dict):
        super().__init__()

        activation_func = Gelu()

        self.layers = torch.nn.Sequential(
            torch.nn.Linear(config["emb_dim"], 4 * config["emb_dim"]),
            activation_func,
            torch.nn.Linear(4 * config["emb_dim"], config["emb_dim"]),
        )

        """FeedForwardNetwork consists of two linear layers with a GELU activation in between.
        The first linear layer expands the embedding dimension by a factor of 4, and the second
        linear layer projects it back to the original embedding dimension.

        This plays a crucial role in enhancing the model's capacity to capture complex patterns and relationships within the input data and generalize the data effectively.
        """

    def forward(self, x: torch.Tensor):
        return self.layers(x)


# the following example will init a feed forward network with the token embedding size of 768 and
# feed it a batch input with 2 samples and three tokens each
ffn = FeedForwardNetwork(MODEL_CONFIG)
batch_input = torch.randn(2, 3, MODEL_CONFIG["emb_dim"])
output = ffn(batch_input)
"""
output -> torch.Size([2, 3, 768])
tensor([[[ 0.0545,  0.1397, -0.0778,  ...,  0.1699,  0.1774, -0.0668],
         [ 0.3353,  0.1004, -0.1236,  ..., -0.1590,  0.0604,  0.1161],
         [-0.0537,  0.2474,  0.2489,  ...,  0.1768, -0.1269,  0.6216]],

        [[-0.1869,  0.2919,  0.1023,  ...,  0.0615,  0.1569,  0.0821],
         [-0.2333,  0.4061, -0.5104,  ...,  0.2439,  0.1407,  0.0711],
         [-0.5972, -0.1761, -0.0744,  ..., -0.1442, -0.0370, -0.2590]]],
       grad_fn=<UnsafeViewBackward0>)
"""

"""
Step 1: First Linear Layer (768 -> 3072) — Brainstorming & Expanding
torch.nn.Linear(768, 4 * 768) multiplies the token's 768 features by 3,072 learned feature detectors.

Creating "Working Space": After Attention blends context from earlier words into a token's 768-dimensional vector, everything is packed tightly together. Expanding it 4× wider (768 → 3,072 dimensions) gives the model breathing room to untangle and separate complex combinations of features. Why 4× wider? It gives the token a spacious 3,072-dimensional "scratchpad" to test thousands of specific hypotheses simultaneously (e.g., "Is this word a past-tense verb?", "Is this part of a Python function?", "Does this relate to travel?").

Non-Linear Feature Detection (GELU): In that wider 3,072-dimensional space, each neuron acts like a specialized pattern detector (for example, detecting "this token is a city name in a historical context")`

• Output shape: [batch, tokens, 3072] — filled with raw positive and negative scores for all 3,072 detectors.

Step 2: Gelu() Activation (3072 -> 3072) — The Selective Gate

This is where your Gelu class steps in. It looks at every single one of those 3,072 numbers independently (element-by-element) and decides which detectors get to fire:
• Strong positive matches (e.g., +2.5): Gelu lets them pass right through at full strength (~2.49) — "Yes, this pattern is definitely present!"
• Weak/ambiguous matches (e.g., -0.3): Gelu gently dampens them to -0.11 instead of slamming them to 0, preserving subtle nuance and smooth gradients for training.
• Strong mismatches (e.g., -3.5): Gelu squashes them down to ~0.0 — turning those irrelevant detectors completely off.
• Output shape: Still [batch, tokens, 3072], but now sparsely filtered so only the relevant feature detectors remain active.
- we basically create small curves with activations functions acting like hinges for bending the curve in the desired direction, allowing the network to model complex, non-linear relationships in the data.

Intuition: 
- First Linear + Gelu (Creates 3,072 individual bent curves): The first linear layer shifts and tilts the input so every neuron's GELU hinge sits at a different spot, giving you 3,072 separate bent curves.

- Second Linear (Sums them to sculpt the final pattern): The second linear layer multiplies each curve by a learned weight (making some taller, some flatter, or flipping some upside down with negative weights) and adds them all together—sculpting the exact complex, non-linear shape needed to understand language.

Refer to activation_summation for a visual: 
activation_summation.jpg


Step 3: Second Linear Layer (3072 -> 768) — Synthesizing & Compressing

torch.nn.Linear(4 * 768, 768) takes those 3,072 filtered activations and compresses them back down into the original 768 dimensions.
• What it does: It combines all the active detectors into a clean, enriched 768-dimensional update vector that fits right back into the Transformer's residual stream (x = x + ffn(x)).
• Output shape: [batch, tokens, 768] (exact same shape it started with!).

"""
