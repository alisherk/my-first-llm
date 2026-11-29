"""

Residual connections (also called skip connections or shortcut connections) are simple "express highways" that add a layer's original input directly onto its output: output = x + layer(x).

Without x + layer(x), stacking 12, 48, or 100 layers causes two fatal problems:

• Solves Vanishing Gradients: During backpropagation, gradients have to travel backward from the final loss all the way to Layer
 Multiplying through 48 layers of weights shrinks gradients toward 0, freezing early layers so they never learn. Because the derivative of x + layer(x) with respect to x is 1 + d(layer)/dx, that + 1 acts as an unobstructed express highway—allowing gradients to flow directly from Layer 48 back to Layer 1 without shrinking.

• Prevents Information Loss (Memory Preservation): Remember earlier when Multi-Head Attention blended "step" with only 18% of its own Value vector and 82% from surrounding words? The residual connection (x + context_vec) adds "step"'s original, untouched identity right back on top—so every layer enriches the token's meaning instead of accidentally overwriting it.
  [ 0.50, -0.20 ]   <-- Original "step" vector (shortcut)
+ [ 0.32,  0.27 ]   <-- Context blended by Multi-Head Attention
-----------------
= [ 0.82,  0.07 ]   <-- Updated "step" vector (original identity + new context)

• Original identity stays intact: Even when attention pulls 82% of its blend from surrounding words ("Your", "journey", "with", "one"), adding shortcut right back on top ensures the model never forgets that the word sitting at position 5 is still "step".

• Each layer just adds a "sticky note": Instead of rewriting the whole vector from scratch at every layer, Layer 1 adds basic grammar context, Layer 2 adds phrase meaning, Layer 3 adds broader topic context—all stacked cleanly onto that original vector.

"""


import torch
from torch import nn


class GELU(torch.nn.Module):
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


class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU())
        ])

    def forward(self, x):
        for layer in self.layers:
            # Compute the output of the current layer
            layer_output = layer(x)
            # Check if shortcut can be applied
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x


def print_gradients(model, x):
    # Forward pass
    output = model(x)
    target = torch.tensor([[0.]])

    # Calculate loss based on how close the targetand output are
    loss = nn.MSELoss()
    loss = loss(output, target)
    
    # Backward pass to calculate the gradients
    loss.backward()

    for name, param in model.named_parameters():
        if 'weight' in name:
            # Print the mean absolute gradient of the weights
            print(f"{name} has gradient mean of {param.grad.abs().mean().item()}")

layer_sizes = [3, 3, 3, 3, 3, 1]  

sample_input = torch.tensor([[1., 0., -1.]])

torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=False
)
print_gradients(model_without_shortcut, sample_input)

"""
layers.0.0.weight has gradient mean of 0.00020173584925942123
layers.1.0.weight has gradient mean of 0.00012011159560643137
layers.2.0.weight has gradient mean of 0.0007152040489017963
layers.3.0.weight has gradient mean of 0.0013988736318424344
layers.4.0.weight has gradient mean of 0.005049645435065031
"""
# now lets use residual connections (shortcuts)
torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=True
)
print_gradients(model_with_shortcut, sample_input)

"""
layers.0.0.weight has gradient mean of 0.00020173584925942123
layers.1.0.weight has gradient mean of 0.00012011159560643137
layers.2.0.weight has gradient mean of 0.0007152040489017963
layers.3.0.weight has gradient mean of 0.0013988736318424344
layers.4.0.weight has gradient mean of 0.005049645435065031
layers.0.0.weight has gradient mean of 0.22169791162014008
layers.1.0.weight has gradient mean of 0.20694105327129364
layers.2.0.weight has gradient mean of 0.32896995544433594
layers.3.0.weight has gradient mean of 0.2665732204914093
layers.4.0.weight has gradient mean of 1.3258540630340576
"""

"""
As we can see based on the output above, shortcut connections prevent the gradients from vanishing in the early layers (towards layer.0) We will use this concept of a shortcut connection next when we implement a transformer block

Without shortcut connections (y = layer(x)): As the gradient travels backward through 12, 48, or 100 layers, it gets multiplied by each layer's weights and activation derivatives. Multiplying a bunch of small numbers together (0.2 × 0.2 × 0.2 ...) makes the gradient shrink exponentially toward 0.0000001—so the earliest layers receive virtually zero feedback and stop learning.

With shortcut connections (y = x + layer(x)): When you take the derivative of x + layer(x) with respect to x, the derivative of x is 1:
∂y/∂x = 1 + ∂layer(x)/∂x

That + 1 acts as an offset that prevents the gradient from vanishing, ensuring that even the earliest layers receive meaningful feedback during backpropagation.

"""