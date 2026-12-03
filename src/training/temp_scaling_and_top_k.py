# Previously, we always sampled the token with the highest probability as the next token using torch.argmax
# To add variety, we can sample the next token using orch.multinomial(probs, num_samples=1), sampling from a probability distribution

import torch

vocab = {
    "closer": 0,
    "every": 1,
    "effort": 2,
    "forward": 3,
    "inches": 4,
    "moves": 5,
    "pizza": 6,
    "toward": 7,
    "you": 8,
}

inverse_vocab = {v: k for k, v in vocab.items()}

# Suppose input is "every effort moves you", and the LLM
# returns the following logits for the next token:
next_token_logits = torch.tensor(
    [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
)
# Convert logits to probabilities using softmax
probs = torch.softmax(next_token_logits, dim=0)
next_token_id = torch.multinomial(probs, num_samples=1).item()
next_token = inverse_vocab[next_token_id]  # Next token sampled: forward

# Lets now use multinomial sampling multiple times to see the variety in sampled tokens
torch.manual_seed(123)
next_token_id = torch.multinomial(probs, num_samples=1).item()
# output is also forward

# let's sample multiple times to see the variety
for _ in range(5):
    next_token_id = torch.multinomial(probs, num_samples=1).item()
    """
    Print the sampled token for each iteration to observe the variety.
    forward
    toward
    toward
    toward
    toward
    """

# from the output below that forward is not always sampled, showing the variety introduced by multinomial sampling

# we can further control the distribution and selection process via a concept called temperature scaling. By adjusting the temperature, we can make the distribution sharper (lower temperature) or flatter (higher temperature), influencing the randomness of the sampled tokens.


def softmax_with_temperature(logits: torch.Tensor, temperature: float):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=0)


# Temperature values
temperatures = [1, 0.1, 5]  # Original, higher confidence, and lower confidence

# Calculate scaled probabilities
scaled_probas = [softmax_with_temperature(next_token_logits, T) for T in temperatures]
"""
Temperature=1: baseline distribution; logits are unchanged before softmax.
Probabilities: tensor([6.0907e-02, 1.6313e-03, 1.0019e-04, 5.7212e-01, 3.4190e-03, 1.3257e-04, 1.0120e-04, 3.5758e-01, 4.0122e-03])

Temperature=0.1: lower temperature sharpens the distribution, concentrating probability on the highest logit.
Probabilities: tensor([1.8530e-10, 3.5189e-26, 2.6890e-38, 9.9099e-01, 5.7569e-23, 4.4220e-37,
        2.9718e-38, 9.0133e-03, 2.8514e-22])

Temperature=5: higher temperature flattens the distribution, spreading probability more evenly.
Probabilities: tensor([0.1546, 0.0750, 0.0429, 0.2421, 0.0869, 0.0454, 0.0430, 0.2203, 0.0898])
"""

# Now lets talk about top-k sampling when combined with temperature scaling, it can improve the diversity of generated tokens while still focusing on the most probable ones. In top-k sampling, we only consider the top k tokens with the highest probabilities and renormalize their probabilities before sampling.

# Top-k approach replaces all nonselect logits with negative infinity, effectively setting their probabilities to zero after softmax.

top_k = 3
top_logits, top_pos = torch.topk(next_token_logits, top_k)
"""
Top logits: tensor([6.7500, 6.2800, 4.5100])
Top positions: tensor([3, 7, 0])
"""

# we can implement top-k filtering by setting all logits outside the top-k to negative infinity. This ensures that only the top-k tokens have non-zero probabilities after applying softmax.
new_logits = torch.where(
    condition=next_token_logits < top_logits[-1],
    input=torch.tensor(float("-inf")),
    other=next_token_logits,
)
# print(new_logits) tensor([4.5100,   -inf,   -inf, 6.7500,   -inf,   -inf,   -inf, 6.2800,   -inf])

# Lastly, lets apply the softmax function to the filtered logits to obtain the final probabilities.
top_k_probas = torch.softmax(new_logits, dim=0)
# print(top_k_probas) tensor([0.0615, 0.0000, 0.0000, 0.5775, 0.0000, 0.0000, 0.0000, 0.3610, 0.0000])

# we will apply these techniques in text_utils.py to improve the generate_text_simple function