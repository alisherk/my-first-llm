import torch

"""
Calculating Total House Prices from Features and Weights

Scenario:
You have 3 houses with 4 features each (size, bedrooms, bathrooms, age).
You have a pricing model that assigns a WEIGHT (coefficient) to each feature.
You want to calculate the estimated price for each house.

Matrix A (Houses × Features):
    Size  Bedrooms  Bathrooms  Age
    [2000    3         2        10]  House 1
    [1500    2         1        20]  House 2
    [2500    4         3         5]  House 3

Matrix B (Features × 1 weight):
    [300]       ← Weight for each sqft of size
    [50000]     ← Weight for each bedroom
    [30000]     ← Weight for each bathroom
    [-500]      ← Weight for each year of age (negative = older = less valuable)

Result (Houses × 1 estimated price):
    [2000*300 + 3*50000 + 2*30000 + 10*(-500)]     = [600000 + 150000 + 60000 - 5000] = $805,000
    [1500*300 + 2*50000 + 1*30000 + 20*(-500)]     = [450000 + 100000 + 30000 - 10000] = $570,000
    [2500*300 + 4*50000 + 3*30000 + 5*(-500)]      = [750000 + 200000 + 90000 - 2500]  = $1,037,500

WHY WE NEED MATRIX MULTIPLICATION:
- It's an efficient, vectorized way to apply a linear model to multiple data points at once
- Used in machine learning: y = X * w (features × weights)
- Used in neural networks: layer calculations
"""

X = torch.tensor([
    [2000, 3, 2, 10],
    [1500, 2, 1, 20],
    [2500, 4, 3, 5]
])

W = torch.tensor([
    [300],
    [50000],
    [30000],
    [-500]
])

b = torch.tensor([
    [0]
])  

estimated_prices = X @ W + b

"""
tensor([[ 805000],
        [ 570000],
        [1037500]])
"""