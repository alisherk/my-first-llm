# The model training aims to increase the softmax probabilities of the correct tokens in the output sequence.
import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.text_utils import text_to_token_ids

tokenizer = tiktoken.get_encoding("gpt2")
text1 = "every effort moves"
text2 = "I really like"

token_ids1 = text_to_token_ids(text1, tokenizer)
token_ids2 = text_to_token_ids(text2, tokenizer)

target_text1 = text1 + " you"
target_text2 = text2 + " chocolate"
target_ids1 = text_to_token_ids(target_text1, tokenizer)[:, 1:]
# [:, 1:] -> : selects all rows, 1: selects all columns except the first column
# tensor([[10, 20, 30, 40]])[:, 1:] -> tensor([[20, 30, 40]])
target_ids2 = text_to_token_ids(target_text2, tokenizer)[:, 1:]

inputs = torch.cat([token_ids1, token_ids2], dim=0)
targets = torch.cat([target_ids1, target_ids2], dim=0)
"""
Inputs: tensor([[16833,  3626,  6100], [40, 1107, 588]])
Targets: tensor([[3626,  6100,  220], [1107, 588,  257]]) 
Target ids are shifted one position forward compared to the inputs. 
This is crucial for training model to predict the next token in the sequence.
"""
model = LLM(MODEL_CONFIG)

with torch.no_grad():
    logits = model(inputs)

probas = torch.softmax(logits, dim=-1)# probas shape torch.Size([2, 3, 50257])
token_ids = torch.argmax(probas, dim=-1)

"""
print("Target batch 1:", token_ids_to_text(target_ids1.squeeze(0), tokenizer))
print("Outputs batch 1:", token_ids_to_text(token_ids[0], tokenizer))   
Target batch 1:  effort moves you
Outputs batch 1:  bub scanners dB
Matches: tensor([False, False, False])
"""

# for each of the input texts, we can print the initial softmax probabality scores corresponding to the target tokens: 
"""
probas has shape [batch, position, vocabulary]. The final line indexes all three dimensions:

for each prediction position, the model produces probabilities for all 50K+ possible next tokens. You can retrieve the probability for a candidate token using its token ID:

target_probas1 = torch.stack([
    probas[0, 0, 3626],  # Probability of " effort"
    probas[0, 1, 6100],  # Probability of " moves"
    probas[0, 2, 345],   # Probability of " you"
])
"""
# Select a text in the batch and the positions of its target tokens.
text_idx = 0
size = targets.size(1)
# Pair each position with its target token ID to select its probability # probas shape torch.Size([2, 3, 50257])
target_probas1 = probas[text_idx, torch.arange(size), targets[text_idx]]


text_idx = 1
target_probas2 = probas[text_idx, torch.arange(size), targets[text_idx]]
"""
Target probabilities for text 1: tensor([1.1519e-05, 1.7890e-05, 1.0546e-05])
Target probabilities for text 2: tensor([2.9669e-05, 1.7396e-05, 5.8503e-06])

Probabilities shown here for text1 for these tokens are quite low
0.00115%, 0.00179%, and 0.00105%.

The goal of the training is to increase these probabilities, so that the model assigns higher likelihood to the correct next tokens in the sequence.
"""

# now we will proceed with applying the log function to the target probabilities to obtain log-probabilities.
# using logs pf probability scores helps in numerical stability and
log_probas = torch.log(torch.concat([target_probas1, target_probas2]))
"""
tensor([-10.8932, -11.3470, -12.0183, -10.8906, -10.3670, -11.0976])
"""

# Now lets combine these log-probabilities into a single score by computing the average
avg_log_probas = torch.mean(log_probas)
# Average log-probability: torch.tensor(-11.1553)

"""
it's a standard convention to minimize the negative average log-probability value; this means we 
would minimize 10.7722 so that it approaches 0

neg_avg_log_probas = avg_log_probas * -1 -> This is called the cross-entropy loss in deep learning

Because probabilities are between 0 and 1 (excluding 0), their natural log is negative:
log(0.01) approx -4.61 -> e^-4.61
log(0.50) approx -0.69 -> e^-0.69
log(0.99) approx -0.01 -> e^-0.01
log(1.0) approx 0 -> e^0

The pattern we see here that small numbers like 0.01 gives higher exponent values while large numbers like 1.0 gives lower exponent values so want want larger numbers to make sure logs go closer to 0, which corresponds to higher probabilities.

| Target Token Probability | log(prob) | -log(prob) (Loss) | What Happens During Training       |
|--------------------------|-----------|-------------------|------------------------------------|
| 0.01 (poor)              | -4.61     | 4.61              | High penalty; optimizer pushes it  |
|                          |           |                   | down                               |
| 0.50 (better)            | -0.69     | 0.69              | Smaller penalty; probability moves |
|                          |           |                   | up                                 |
| 0.99 (strong)            | -0.01     | 0.01              | Near-zero loss; probability is     |
|                          |           |                   | near 1                             |

so logs need to go up to 0 while the flip side of the negative log-probabilities (loss) need to come down
We are looking at both sides of one coin: the log-probabilities and the negative log-probabilities (loss).
"""
neg_avg_log_probas = avg_log_probas * -1

"""
# tensor(11.1620)
In deep learning, this negative average log-probability is commonly referred to as the cross-entropy loss, which is minimized during training to improve the model's predictions.



"""

# Now cross entropy can do all of this automatically by computing the negative log-likelihood of the correct tokens and averaging over the batch and sequence dimensions.
# Before we apply the cross_entropy function, let's check the shape of the logits and targets
"""
print("Logits shape:", logits.shape)
print("Targets shape:", targets.shape)

Logits shape: torch.Size([2, 3, 50257])
Targets shape: torch.Size([2, 3])
"""
# For the cross_entropy function in PyTorch, we want to flatten these tensors by combining them over the batch dimension:
logits_flat = logits.flatten(0, 1)  # Combine batch and sequence dimensions -> Logits flat shape: torch.Size([6, 50257])
targets_flat = targets.flatten(0, 1)  #  -> Targets flat shape: torch.Size([6])

# Now we can apply the cross_entropy function
loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
# Cross-entropy loss: tensor(11.3908)

"""
Perplexity is a common metric used to evaluate language models. It is defined as the exponential of the cross-entropy loss.
A lower perplexity indicates that the model is assigning higher probabilities to the correct tokens, which means it is performing better.
Perplexity measures how well the probability distribution predicted by the model aligns with the actual distribution of the target tokens. The perplexity is simply the exponential of the cross-entropy loss
"""
perplexity = torch.exp(loss) # Perplexity: tensor(62834.9883)
# A perplexity of 62,834 means the model is, on average, choosing from roughly 62,834 possibilities per token.

"""
In summary, we evaluate the loss for all sequences in one go by flattening the batch and sequence dimensions and computing the overall cross-entropy loss.

Sequence 1 (Batch Item 0): The model makes predictions for all 3 tokens in this sequence. The loss for Sequence 1 is calculated by averaging the individual losses of these 3 tokens.

Sequence 2 (Batch Item 1): The model makes predictions for all 3 tokens in this sequence. The loss for Sequence 2 is calculated by averaging the individual losses of these 3 tokens.

When you flatten the tensors and calculate the overall cross-entropy, the final scalar value (11.3908) represents the grand average loss across all tokens in both sequences combined.

Why do we do this?
If we calculated a completely separate loss value for Sequence 1 and Sequence 2, we would have two gradients pointing in slightly different directions.

By combining them into a single batch loss, we calculate one "compromise" gradient that represents the average direction we need to adjust the model's weights to improve its predictions for all sequences in that batch simultaneously."""