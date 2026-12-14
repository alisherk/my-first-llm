"""
Gradient clipping is a technique used during training of deep learning models to prevent the gradients from exploding.
When gradients become too large, they can cause the model parameters to update in an unstable manner, leading to poor convergence or NaN values.

By clipping the gradients, we ensure that their magnitude stays within a specified range, which helps stabilize training.

By setting a threshold, gradients exceeding this limit are scaled down to a maximum magnitude to ensure that the updates to the model's parameters during backpropagation remain within a manageable range

For instance, using the max_norm=1.0 setting in PyTorch's clip_grad_norm_ method means that the norm of the gradients is clipped such that their maximum norm does not exceed 1.0

the "norm" refers to a measure of the gradient vector's length (or magnitude) in the parameter space of the model
Specifically, it's the L2 norm, also known as the Euclidean norm

Now what is L2 norm?
The L2 norm (also called the Euclidean norm) is the straight-line length of a vector from the origin to the point represented by the vector in the parameter space.

Mathematically, for a vector v with components (v1, v2, ..., vn), the L2 norm is calculated as:

L2 = sqrt(v1^2 + v2^2 + ... + vn^2)

Suppose you have a vector of [3, 4]
The L2 norm of this vector would be calculated as: L2 = sqrt(3^2 + 4^2) = sqrt(9 + 16) = sqrt(25) = 5

Please review this image ![L2 norm](L2_norm.jpeg)

So in essence, the L2 norm gives us a measure of the overall magnitude of the gradient vector. By clipping the gradients based on their L2 norm, we can prevent any single gradient from becoming excessively large and destabilizing the training process.

Gradient Clipping by L2 Norm Example

Given:
- Gradient vector: g = [3.0, 4.0]
- max_norm = 1.0

1. Compute the L2 norm:
   L2 = sqrt(3.0^2 + 4.0^2) = sqrt(9 + 16) = sqrt(25) = 5.0

2. Compare with max_norm:
   5.0 > 1.0, so we clip the gradient.

3. Compute the scale factor:
   scale = max_norm / L2 = 1.0 / 5.0 = 0.2

4. Scale the gradient vector:
   g_clipped = 0.2 * [3.0, 4.0] = [0.6, 0.8]

"""

from pathlib import Path

import torch
from torch import nn

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.data_loader import create_dataloader_v1
from src.training.loss_utils import calculate_batch_cross_entropy_loss, predict

torch.manual_seed(123)
model = LLM(MODEL_CONFIG)
device = torch.device("mps")
model.to(device)

file_path = Path(__file__).with_name("the-verdict.txt")

with open(file_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

train_ratio = 0.90
split_idx = int(train_ratio * len(raw_text))
train_text = raw_text[:split_idx]
val_text = raw_text[split_idx:]

train_loader = create_dataloader_v1(
    raw_text[:split_idx],
    batch_size=2,
    max_length=MODEL_CONFIG["context_length"],
    stride=MODEL_CONFIG["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0,
)

val_loader = create_dataloader_v1(
    raw_text[split_idx:],
    batch_size=2,
    max_length=MODEL_CONFIG["context_length"],
    stride=MODEL_CONFIG["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0,
)
for input_batch, target_batch in train_loader:
    logits = predict(model, input_batch, device)
    loss = calculate_batch_cross_entropy_loss(logits, target_batch)
    loss.backward()


def find_highest_gradient(model: nn.Module):
    max_grad = None
    for param in model.parameters():
        if param.grad is not None:
            grad_values = param.grad.data.flatten()
            max_grad_param = grad_values.max()
            if max_grad is None or max_grad_param > max_grad:
                max_grad = max_grad_param
    return max_grad
# print("Highest gradient before clipping:", find_highest_gradient(model)) tensor(0.0900)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#print("Highest gradient after clipping:", find_highest_gradient(model)) tensor(0.0317, device='mps:0')
