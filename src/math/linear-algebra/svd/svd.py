"""
Singular Value Decomposition (SVD) expresses any matrix A (m x n) as a product
of three matrices:

A = U Sigma V^T

U (m x m), Rotates/places that scaled result into the output coordinate frame so that next layer or operation receives it in the correct orientation.

Sigma (m x n) Applies the actual gains to each coordinate—like scaling a unit circle from radius $1$ to $r = 10$ or $r = 24$, except each axis can get a different radius so the circle turns into an ellipse.

V^T (n x n), Transforms your input into the orthonormal probe frame (orthogonal rotation)

Geometrically, it breaks any linear map into input probe directions (V^T), gain scaling (Sigma), and output rotation (U).

Use SVD when:

Auditing pretrained or fine-tuned weight matrices (e.g., checking effective rank or adapter drift across DPO/SFT checkpoints).

Initializing or compressing low-rank subspaces offline (e.g., SVD-based LoRA variants or merging).

Comparing subspace alignment across heads, layers, or runs before deciding which projections to inspect further.
"""


"""
One use case:
Suppose you have three rectangular projection matrices:

W_Q (4 x 6): query projection from a 6-dimensional input to a 4-dimensional
head space.
W_K (4 x 6): key projection from a 6-dimensional input to a 4-dimensional
head space.
MLP (8 x 4): expansion from a 4-dimensional space to an 8-dimensional space.

Since these matrices are not square, SVD decomposes each one into input
directions (V^T), gains (Sigma), and output directions (U).


What we will do: 

1) Compute SVD for each matrix
2) Verify the construction and orthogonality of the singular vectors
3) Compare using the singular values to understand importance of each mode
"""
import torch

torch.manual_seed(42)  # for reproducibility

W_KEY = torch.randn(4, 6)
W_Q = torch.randn(4, 6)
MLP = torch.randn(8, 4)


# it checks whether two subspaces (spans of $r$ directions) share similar directions, not whether individual columns line up one-to-one.
def subspace_overlap(V_a: torch.Tensor, V_b: torch.Tensor, r: int) -> torch.Tensor:
    # V_a, V_b: orthonormal column bases of shape (d, k)
    A = V_a[:, :r]
    B = V_b[:, :r]
    return torch.linalg.svdvals(A.T @ B)

def effective_rank(S: torch.Tensor) -> float:
    p = S.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    entropy = -(p * p.clamp_min(1e-12).log()).sum()
    return torch.exp(entropy).item()


"""
torch.stack([W_Q, W_KEY], dim=0) creates a single view/tensor QK of shape (2, 4, 6) where slice 0 is W_Q and slice 1 is W_KEY.

torch.linalg.svd(QK, full_matrices=False) runs thin SVD on each slice independently—there is no cross-matrix coupling, joint factorization, or shared singular basis between W_Q and W_KEY inside that call.
"""
QK = torch.stack([W_Q, W_KEY], dim=0) # shape (2, 4, 6)
U_QK, S_QK, VT_QK = torch.linalg.svd(QK, full_matrices=False)

"""
What we have here is
Left singular vectors (U):
  Rotate or place the scaled modes into the orthonormal output space.
  U_QK tensor([[[-0.4498, -0.5205, -0.4873,  0.5378],
               [-0.7423,  0.0236,  0.6696,  0.0088],
               [ 0.0871,  0.6459,  0.0638,  0.7558],
               [ 0.4890, -0.5580,  0.5569,  0.3735]],

               [[ 0.9138, -0.3042,  0.2613, -0.0649],
               [-0.0927,  0.4400,  0.6978, -0.5576],
               [-0.3872, -0.8408,  0.3283, -0.1882],
               [-0.0809,  0.0835,  0.5805,  0.8059]]])


Diagonal values (Sigma):
  Scale each probed mode by its singular value sigma_i.
  tensor([[3.7830, 2.4466, 1.0370, 0.1142],[3.6142, 2.5845, 1.3318, 0.8376]])


Transposed right singular vectors (V^T):
  VT_QK tensor([
        [
          [ 0.2147,  0.0784, -0.4017, -0.1156, -0.8408, -0.2572],
          [ 0.0577, -0.2102, -0.6946,  0.6389,  0.1901,  0.1601],
          [-0.5637, -0.1380,  0.3692,  0.5776, -0.3207, -0.3005],
          [ 0.3892,  0.2392,  0.3684,  0.3714, -0.3048,  0.6518]],
        [
          [ 0.5540,  0.3961,  0.4513, -0.4608,  0.2218, -0.2664],
          [ 0.1615, -0.5249,  0.7262,  0.2102, -0.0947,  0.3434],
          [ 0.2987, -0.5515, -0.3224, -0.5906, -0.3894, -0.0477],
          [ 0.6832,  0.2532, -0.2694,  0.4607, -0.3422,  0.2592]]
        ])


Applied to an input vector x, the transformation is:
  A x = U(Sigma(V^T x))

What You Can Do Right After the Batch Call
- Input-probe alignment (VT_QK[0] vs. VT_QK[1]): Principal angles (your cos_angles check) to see whether $W_Q$ and $W_K$ read from the same 6D input directions.
- Output-basis alignment (U_QK[0] vs. U_QK[1]): Principal angles on the output columns to see if they project into shared or distinct query/key subspaces.
- Spectrum & energy diffs (S_QK[0] vs. S_QK[1]): Compare condition numbers, effective ranks, and tail weights (like how much energy sits in mode 4 before truncating).
- Cross-matrix interaction (W_Q.T @ W_KEY or reconstructed QK_r): Inspect the actual bilinear pairing that feeds attention logits, which single-matrix SVDs don't capture on their own.
- Checkpoint / update comparisons: Run the same paired SVD on QK before and after a tuning stage (such as SFT vs. DPO) to see whether preference updates shift singular values, rotate subspaces, or both.

"""
V_Q = VT_QK[0].T   # (6, 4)
V_K = VT_QK[1].T   # (6, 4)

# do overlap analysis on output subspaces (U_Q and U_K) if needed
output_cos = subspace_overlap(U_QK[0], U_QK[1], r=2)
"""
Output subspace principal angle cosines: 0.9299, 0.0250

The columns of U_QK[0] and U_QK[1] are compared in their shared 4D output
space.

First principal angle:
  Cosine: 0.9299
  Angle: approximately 21.6 degrees
  Interpretation: Strong alignment. One direction in W_Q's 2D output plane
  is close to W_K's plane, sharing about 86.5 percent of its squared
  projection energy.

Second principal angle:
  Cosine: 0.0250
  Angle: approximately 88.6 degrees
  Interpretation: The directions are nearly orthogonal, with only about
  0.06 percent overlap in squared projection energy.

This kind of analysis is useful because it helps us understand if there is a corridor of shared directions between the output subspaces of W_Q and W_K, indicating potential alignment in how they project into the output space.
"""


# do overlap analysis on input subspaces (V_Q and V_K) if needed
input_cos = subspace_overlap(V_Q, V_K, r=2)

"""
VT_QK tensor([0.7246, 0.2732])
The two values are the cosines of the principal angles between the top two
input subspaces of W_Q and W_K in the 6D input space.

First principal angle:
  Cosine: 0.72
  Angle: approximately 60.7 degrees
  Interpretation: Moderate alignment. One direction in W_Q's 2D input plane
  leans toward W_K's plane, sharing about 35 percent of its squared projection
  energy.

Second principal angle:
  Cosine: 0.2732
  Angle: approximately 74.1 degrees
  Interpretation: Barely orthogonal. The second direction is almost entirely
  unshared, with about 1.3 percent overlap in squared projection energy.

  In plain terms, the top-2 input probes of $W_Q$ and $W_K$ are mostly distinct—they are reading largely different combinations of features from the 6D input space, with one partial overlap at the first principal direction and almost no overlap at the second.

"""

# here we can conduct the analysis of principal angles for both matrices W_Q and W_KEY
r=2
Vq_r = VT_QK[0, :r, :].T  # (6, r)
Vk_r = VT_QK[1, :r, :].T  # (6, r)
cos_angles = torch.linalg.svdvals(Vq_r.T @ Vk_r)
"""
Overlap singular values: 0.8070, 0.2990

First mode:
  Cosine of the angle: 0.8070
  Angle: approximately 36 degrees
  Interpretation: Q and K share a strong input direction. They both read from a major common axis.

Second mode:
  Cosine of the angle: 0.2990
  Angle: approximately 73 degrees
  Interpretation: Q and K are weakly aligned in this direction. Their second
  probes cover mostly distinct input features.
"""
