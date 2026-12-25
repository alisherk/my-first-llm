import torch

A = torch.tensor([[2, 1], [1, 2]])

# 1. Actual eigenvector checks (stay on their lines)
v1 = torch.tensor([1, 1])
v2 = torch.tensor([1, -1])
print("Av1:", A @ v1)  # tensor([3, 3])   == 3 * v1
print("Av2:", A @ v2)  # tensor([1, -1])  == 1 * v2

# 2. Scaling the matrix itself by a scalar eigenvalue (elementwise)
print("3 * A:\n", 3 * A)
"""
 tensor([[6, 3],
        [3, 6]])
"""

