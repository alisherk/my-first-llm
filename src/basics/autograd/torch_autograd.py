# PyTorch has automatic differentiation capabilities through the autograd package 
# It allows you to compute gradients of tensors with respect to some scalar value
# In the context of deep learning, a computational graph has the sequence of operations need to compute
# the output a neural network. We need this to compute gradients for backpropagation.


# simple logistic linear regression forward pass
import torch
import torch.nn.functional as F

y = torch.tensor([1.0])
x1 = torch.tensor([1.1])
w1 = torch.tensor([2.2], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)
optimizer = torch.optim.SGD([w1, b], lr=0.1)

z = w1 * x1 + b
pred = torch.sigmoid(z)
loss = F.binary_cross_entropy(pred, y)

optimizer.zero_grad()
loss.backward()
print(f"Gradients: w1={w1.grad.item():.4f}, b={b.grad.item():.4f}")

optimizer.step()
print(f"Updated parameters: w1={w1.item():.4f}, b={b.item():.4f}")
