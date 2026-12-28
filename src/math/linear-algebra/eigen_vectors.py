import torch

A = torch.tensor([[2, 1], [1, 2]])

# 1. Actual eigenvector checks (stay on their lines)
v1 = torch.tensor([1, 1])
v2 = torch.tensor([1, -1])
# print("Av1:", A @ v1)  # tensor([3, 3])   == 3 * v1
# print("Av2:", A @ v2)  # tensor([1, -1])  == 1 * v2

"""
# 2. Scaling the matrix itself by a scalar eigenvalue (elementwise)
print("3 * A:\n", 3 * A)
 tensor([[6, 3],
        [3, 6]])
"""

def inspect_eigen(A: torch.Tensor, symmetric: bool = False, tol: float = 1e-6):
    assert A.ndim == 2 and A.shape[0] == A.shape[1], "Matrix must be square"
    n = A.shape[0]

    if symmetric:
        vals, vecs = torch.linalg.eigh(A)
        # Symmetric matrices always have n orthogonal eigenvectors (up to basis choice)
        return vals, vecs, n

    vals, vecs = torch.linalg.eig(A)

    # Estimate independent eigenvector count by checking rank of the returned basis
    # (For defective matrices, columns can be nearly collinear or singular values drop.)
    s = torch.linalg.svdvals(vecs)
    indep_count = int((s > tol * s.max()).sum().item()) if s.numel() > 0 and s.max() > 0 else 0
    return vals, vecs, indep_count

# Example 1: Symmetric matrix (full orthogonal eigenbasis)
A_sym = torch.tensor([
    [2.0, 1.0],
    [1.0, 2.0],
])
vals_sym, vecs_sym, indep_count_sym = inspect_eigen(A_sym, symmetric=True)

"""
Symmetric matrix eigenvalues: tensor([1., 3.])

Symmetric matrix eigenvectors:
 tensor([[-0.7071,  0.7071],
        [ 0.7071,  0.7071]])

Independent eigenvector count: 2
"""
