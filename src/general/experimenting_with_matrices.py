import torch

inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # Your     (x^1)
        [0.55, 0.87, 0.66],  # journey  (x^2)
        [0.57, 0.85, 0.64],  # starts   (x^3)
        [0.22, 0.58, 0.33],  # with     (x^4)
        [0.77, 0.25, 0.10],  # one      (x^5)
        [0.05, 0.80, 0.55],  # step     (x^6)
    ] 
)
attn_weights = torch.tensor(
    [
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        [0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
    ]
)

output1 = attn_weights @ inputs

output2 = (inputs.T @ attn_weights.T).T

queries = torch.tensor([
       [0.3830],
       [0.4763],
       [0.4537],
       [0.3028],
       [-0.0808],
       [0.5371]
   ])

keys = torch.tensor([
       [0.1413],
       [0.5704],
       [0.5724],
       [0.3304],
       [0.4462],
       [0.3310]
])

output3 = queries @ keys.T

#a = torch.tensor([[6, 1], [3, 1]])
# a shape torch.Size([2, 2])
#b = torch.tensor([[1, 2]])
# b shape torch.Size([1, 2])
# b shape Transpose torch.Size([2, 1]) => [[1],[2]]

# row 0: 6*1 + 1*2 = 8
# row 1: 3*1 + 1*2 = 5
#c = a @ b.T # [[8],[5]]

a = torch.tensor(
  [
      [
        [0.1, 0.2, 0.3], 
        [0.4, 0.5, 0.6], 
        [0.7, 0.8, 0.9], 
        [1.0, 1.1, 1.2], 
        [1.3, 1.4, 1.5], 
        [1.6, 1.7, 1.8]],
      [
        [0.9, 0.8, 0.7], 
        [0.6, 0.5, 0.4], 
        [0.3, 0.2, 0.1], 
        [1.8, 1.7, 1.6], 
        [1.5, 1.4, 1.3], 
        [1.2, 1.1, 1.0]]
  ]
)

b = torch.tensor(
  [
      [
        [0.1, 0.2, 0.3, 0.4, 0.5], 
        [0.7, 0.8, 0.9, 1.0, 1.1], 
        [1.3, 1.4, 1.5, 1.6, 1.7]
      ],
      [
        [0.9, 0.8, 0.7, 0.6, 0.5], 
        [0.3, 0.2, 0.1, 1.8, 1.7], 
        [1.5, 1.4, 1.3, 1.2, 1.1]
      ]
  ]
)
print("shape of a", a.shape)
print("shape of b", b.shape)

output = a @ b
print(output)
print("shape of output", output.shape)


