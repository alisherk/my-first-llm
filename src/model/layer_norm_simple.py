# layer normalization is needed due to vanishing/exploding gradients in deep networks. It helps stabilize training by normalizing the inputs to each layer.

# In the context of transformers, it ensures that the input to each attention and feed-forward block has a consistent scale, which improves convergence and overall model performance. It adjust activations(outputs) of a layer to have a mean of 0 and a standard deviation of 1 aka unit variance. 

# It is typically applied before and after the multi-head attention module 
import torch
from torch import nn

torch.manual_seed(42)
batch_example = torch.randn(2, 5)  # Example batch with 2 samples, 4 tokens each, and embedding size 768
layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU()) # simple feed-forward layer taking input of size 5 and outputting size 6
output = layer(batch_example) 
""""
tensor([[0.0000, 0.1842, 0.0052, 0.7233, 0.0000, 0.5298],
        [0.0000, 0.0000, 0.0000, 0.2237, 0.0000, 0.7727]],
       grad_fn=<ReluBackward0>)
"""

# Lets examine the mean and variance of the output before applying layer normalization
output_mean = output.mean(dim=-1, keepdim=True)
output_var = output.var(dim=-1, keepdim=True)
"""
The way this code works: 
output.shape == (2, 6)  # 2 samples in the batch, each with 6 output features
row 1: [0.0000, 0.1842, 0.0052, 0.7233, 0.0000, 0.5298]
row 2: [0.0000, 0.0000, 0.0000, 0.2237, 0.0000, 0.7727]

dim=-1 means operate across the final dimension—the six features.
keepdim=True preserves shape (2, 1), allowing broadcasting.

Output mean: tensor([[0.2404],[0.1661]], grad_fn=<MeanBackward1>)
there are 2 values in the first row. Each value corresponds to the mean of the output for each sample in the batch. Similarly, the second row corresponds to the second sample in the batch. Each row's mean is computed across its 6 features. The same logic applies to the variance calculation.

Output variance: tensor([[0.0982],[0.0963]], grad_fn=<VarBackward0>)
"""

# Lets apply layer normalization to the output to the layer output. The operation consists of sustracting the mean and dividing it by the square root of the variance (standard deviation) for each sample.
# Subtraction centers each row around mean 0
# Division scales each row to unit variance
out_norm = (output - output_mean) / torch.sqrt(output_var)  # Normalized output
mean = out_norm.mean(dim=-1, keepdim=True)
var = out_norm.var(dim=-1, keepdim=True)
"""
out_norm: tensor([
[-0.7672, -0.1794, -0.7506,  1.5410, -0.7672,  0.9234],
[-0.5351, -0.5351, -0.5351,  0.1857, -0.5351,  1.9546]],
grad_fn=<DivBackward0>)

mean: tensor([[9.9341e-09], [1.9868e-08]], grad_fn=<MeanBackward1>)
e-09 = multiply by (10^{-9})
9.9341e-09 ≈ 0.0000000099341
1.9868e-08 ≈ 0.000000019868

Normalized output variance: tensor([[1.0000], [1.0000]], grad_fn=<VarBackward0>)
Row 1 normalized variance: 1.0000
Row 2 normalized variance: 1.0000
"""

# Lets encapsulate the process in a class 
class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False) # unbiased=False tells PyTorch to divide by N instead of N-1 for variance calculation
        """
        • unbiased=True (PyTorch default): var = sum((x - mean)^2) / (n - 1)
        • unbiased=False (Biased / Population variance): var = sum((x - mean)^2) / n

        In LayerNorm, you aren't estimating a larger population from a random sample—you are normalizing all n features of that token's embedding vector directly. Dividing by n gives the true variance of that vector.
        """
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


torch.set_printoptions(sci_mode=False)  # Set the precision for printing tensors
ln = LayerNorm(emb_dim=5)  # Example usage with embedding dimension 5
out_ln = ln(batch_example)
mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, keepdim=True, unbiased=False)
""""
Normalized output mean: tensor([[0.0000], [0.0000]], grad_fn=<MeanBackward1>)
Normalized output variance: tensor([[1.0000],[1.0000]], grad_fn=<VarBackward0>)
"""

"""
LayerNorm normalizes accross the features within each individual row(token) - one row at a time.
               feat 0   feat 1   feat 2   feat 3   feat 4
             +--------+--------+--------+--------+--------+
token 0 ("I")|  2.0   |  4.0   |  6.0   |  8.0   | 10.0   |  --> mean=6.0, var=8.0 -> normalized independently!
token 1 ("am"| -1.0   |  0.0   |  1.0   |  0.0   |  0.0   |  --> mean=0.0, var=0.4 -> normalized independently!
token 2 ("AI"|  ...   |  ...   |  ...   |  ...   |  ...   |  --> normalized independently!
token 3 ("." |  ...   |  ...   |  ...   |  ...   |  ...   |  --> normalized independently!
             +--------+--------+--------+--------+--------+

While BatchNorm normalizes across the batch dimension for each feature, LayerNorm normalizes across the feature dimension for each individual token. This makes LayerNorm particularly suitable for NLP tasks where the sequence length can vary and each token's features need to be normalized independently.
"""
