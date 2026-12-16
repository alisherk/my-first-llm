import torch

rotation_matrix = torch.tensor([
    [0, -1],
    [1, 0]
])

shear_matrix = torch.tensor([
    [1, 1],
    [0, 1]
])

x = torch.tensor([1, 2])

# composition of rotation and shear
combined_matrix = shear_matrix @ rotation_matrix
"""
 tensor([[ 1, -1],
        [ 1,  0]])
"""

# we can apply transormation individually 
transformed_x = shear_matrix @ (rotation_matrix @ x)
"""
tensor([-1,  1])
"""

# or we can apply the combined transformation
combined_transformed_x = combined_matrix @ x
"""
tensor([-1,  1])
"""

# as expected, applying the combined transformation gives the same result as applying the transformations individually