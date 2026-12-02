import torch

torch.manual_seed(42)  # Set seed for reproducibility
x = torch.randn(4, 4)  # Example tensor for demonstration
print(x)
"""
tensor([[ 1.9269,  1.4873,  0.9007, -2.1055],
        [ 0.6784, -1.2345, -0.0431, -1.6047],
        [-0.7521,  1.6487, -0.3925, -1.4036],
        [-0.7279, -0.5594, -0.7688,  0.7624]])
"""

x[-1, :]    # last row -> tensor([-0.7279, -0.5594, -0.7688,  0.7624])
x[:, -1] # -> tensor([-2.1055, -1.6047, -1.4036,  0.7624])
x[-2:, :]   # last two rows
x[:, -2:]   # last two columns
x[:-1, :]   # all rows except the last
x[:, :-1]   # all columns except the last
flipped = torch.flip(x, dims=[1])