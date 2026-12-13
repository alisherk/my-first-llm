# Data Representation in Machine Learning

## Data Structures Overview

| Structure | Dimension/Rank | Description | Example in Data Science |
|-----------|-----------------|-------------|-------------------------|
| **Scalar** | 0D | A single number. | A learning rate (0.01), a single pixel value in a grayscale image, the bias term \(b\). |
| **Vector** | 1D | An ordered list of numbers. | A single data point's features (e.g., house size, bedrooms, age), or the list of all salaries (\(y\)). |
| **Matrix** | 2D | A grid of numbers (rows & columns). | An entire dataset \(\mathbf{X}\) (rows are samples, columns are features), a grayscale image. |
| **Tensor** | 3D+ | A multi-dimensional array. | A color image (height × width × color channels), a video sequence (time × height × width × channels). |

---

# Vector
A vector is an ordered list of numbers that represent features of a data point. For example, a house can be represented as a vector of its features like size, number of bedrooms, etc.

| Feature | Description                  | Example value |
| ------- | ---------------------------- | ------------- |
| (x_1)   | Size (in square feet)        | 1800          |
| (x_2)   | Number of bedrooms           | 3             |
| (x_3)   | Number of bathrooms          | 2             |
| (x_4)   | Distance to city center (km) | 8.5           |
| (x_5)   | Age of house (years)         | 12            |

We can represent this house as a vector:
[x_1, x_2, x_3, x_4, x_5] = [1800, 3, 2, 8.5, 12]

This vector is one data point.
If we had 100 houses, we’d have 100 such vectors — forming a matrix where each row is one house.

# Matrix
A matrix is a two-dimensional array of numbers, organized in rows and columns. It can be used to represent multiple data points, where each row is a vector representing a single data point. For example, a dataset of houses can be represented as a matrix where each row corresponds to a different house and each column corresponds to a different feature.

| Sample  | Size (sqft) | Bedrooms | Bathrooms | Distance (km) | Age (yrs) |
| :------ | ----------: | -------: | --------: | ------------: | --------: |
| House 1 |        1800 |        3 |         2 |           8.5 |        12 |
| House 2 |        1500 |        2 |         1 |           5.2 |        30 |
| House 3 |        2400 |        4 |         3 |          12.0 |         5 |

This dataset can be represented as a matrix:
X =
[
 [1800, 3, 2, 8.5, 12],
 [1500, 2, 1, 5.2, 30],
 [2400, 4, 3, 12.0, 5]
]

## Linear Algebra View
When you move into mathematical modeling, especially in linear algebra, it’s often helpful to think in terms of column vectors.

Each feature column itself can be viewed as a vector:
- Size vector:
  ```
  [
    1800,
    1500,
    2400
   ]
  ```
- Bedrooms vector:
  ```
  [
    3,
    2,
    4
  ]

Why column vectors?
We now can look at them feature-wise instead of sample-wise. This is useful for operations like calculating means, variances, or applying transformations across all samples for a specific feature.

## Why both views matter
- Row vectors (data points) are intuitive for understanding individual samples.
- Column vectors (features) are powerful for mathematical operations and transformations in machine learning algorithms.
By switching between these views, you can better understand and manipulate your data for analysis and modeling.

When training models, we usually compute things like: yHat = Xw + b

Where:
- X is n_samples x n_features matrix (each row is a data point)
- w is n_features x 1 column vector (weights for each feature)
- b is a scalar (bias term)

Here,
w is a column vector that assigns a weight to each feature (column of X).

So rows = observations, columns = features is the data layout.
But vectors in the math sense (like w or each column of X) are column vectors.

| Perspective        | Rows                       | Columns                      | Used by                     |
| ------------------ | -------------------------- | ---------------------------- | --------------------------- |
| **Data table**     | Samples                    | Features                     | Pandas, CSVs, sklearn       |
| **Linear algebra** | Each row = one data vector | Each column = feature vector | Equations, theory, backprop |

the bias term '\(b\)' in the equation \(yHat=Xw+b\). In many practical applications, the bias is often integrated directly into the data matrix \(X\) and the weight vector \(w\) by adding an extra feature with a constant value of 1 for all samples. This allows us to treat the bias term as just another weight in the model.

So given this data

| Sample  | Size (sqft) | Bedrooms | Bathrooms | Distance (km) | Age (yrs) |
| :------ | ----------: | -------: | --------: | ------------: | --------: |
| House 1 |        1800 |        3 |         2 |           8.5 |        12 |
| House 2 |        1500 |        2 |         1 |           5.2 |        30 |
| House 3 |        2400 |        4 |         3 |          12.0 |         5 |

This dataset can be represented as a matrix:
X =
[
 [1800, 3, 2, 8.5, 12],
 [1500, 2, 1, 5.2, 30],
 [2400, 4, 3, 12.0, 5]
]

Our house price predictions would be computed as:
yHat = Xw + b

Xbias =
[
 [1, 1800, 3, 2, 8.5, 12],
 [1, 1500, 2, 1, 5.2, 30],
 [1, 2400, 4, 3, 12.0, 5]
]

Why: This allows the bias term to be included within the weight vector \(w\), simplifying the operation to a single matrix multiplication: \(\^{y}=X_{\text{bias}}\mathbf{w}\). The weight vector \(\mathbf{w}\) will now have \(n_{\text{features}}+1\) elements.

## Example 1:
Let's imagine we have a csv like this:
| Size (sqft) | Bedrooms | Bathrooms | Distance (km) | Age (yrs) | Price ($) |
| ----------- | -------- | --------- | ------------- | ----------- | --------- |
| 1800        | 3        | 2         | 8.5           | 12          | 350000    |
| 1500        | 2        | 1         | 5.2           | 30          | 250000    |
| 2400        | 4        | 3         | 12.0          | 5           | 450000    |

We can represent this as a matrix X (features) and a vector y (target):
X =
[
 [1800, 3, 2, 8.5, 12],
 [1500, 2, 1, 5.2, 30],
 [2400, 4, 3, 12.0, 5]
]

y =
[
 350000,
 250000,
 450000
]

Here, X is a matrix where each row is a house (data point) and each column is a feature. The vector y contains the prices corresponding to each house.

When we perform operations like predictions or training, we use these matrices and vectors in linear algebra equations, treating features as column vectors for calculations.
This dual perspective helps in both understanding the data intuitively and applying mathematical operations effectively.

## Example 2:
Imagine we have a csv like so:
Ad 1,Ad 2,Ad 3,Ad 4,Ad 5,Ad 6,Ad 7,Ad 8,Ad 9,Ad 10
1,0,0,0,1,0,0,0,1,0
0,0,0,0,0,0,0,0,1,0
0,0,0,0,0,0,0,0,0,0
0,1,0,0,0,0,0,1,0,0
0,0,0,0,0,0,0,0,0,0
1,1,0,0,0,0,0,0,0,0
0,0,0,1,0,0,0,0,0,0
1,1,0,0,1,0,0,0,0,0
0,0,0,0,0,0,0,0,0,0
0,0,1,0,0,0,0,0,0,0

Each row is a sample/observation, each column is an ad (feature).

## Interpretation:
Xij = 1 -> user i clicked on ad j
Xij = 0 -> user i did not click on ad j

## As a matrix: Each row vector
𝑥𝑖 ∈ 𝑅10 represents one observation.
X =
[
 [1,0,0,0,1,0,0,0,1,0],
 [0,0,0,0,0,0,0,0,1,0],
 [0,0,0,0,0,0,0,0,0,0],
 [0,1,0,0,0,0,0,1,0,0],
 [0,0,0,0,0,0,0,0,0,0],
 [1,1,0,0,0,0,0,0,0,0],
 [0,0,0,1,0,0,0,0,0,0],
 [1,1,0,0,1,0,0,0,0,0],
 [0,0,0,0,0,0,0,0,0,0],
 [0,0,1,0,0,0,0,0,0,0]
]

You can think of your dataset as a matrix
X ∈ Rn×d

where:
n = number of observations (users)
d = number of features (ads)

## Example 3:
YearsExperience,Salary
1.1,39343.00
1.3,46205.00
1.5,37731.00
2.0,43525.00
2.2,39891.00
2.9,56642.00
3.0,60150.00
3.2,54445.00
3.2,64445.00
3.7,57189.00
3.9,63218.00
4.0,55794.00

Employee | YearsExperience | EducationLevel | Age | Salary |
         | --------------- | -------------- | --- | ------ |
   1     | 1.1             | 3              | 22  | 39343  |
   2     | 1.3             | 2              | 25  | 46205  |
   3     | ...             | ...            | ... | ...    |

Then:
x = [YearsExperience, EducationLevel, Age] is a feature vector for one employee.
X =
[
 [1.1, 3, 22],
 [1.3, 2, 25],
 [1.5, 1, 28],
 [2.0, 3, 32],
 [2.2, 2, 35],
 [2.9, 4, 29],
 [3.0, 3, 30],
 [3.2, 2, 31],
 [3.2, 3, 33],
 [3.7, 4, 34],
 [3.9, 2, 36],
 [4.0, 3, 37]
]

y =
[
 39343,
 46205,
 37731,
 43525,
 39891,
 56642,
 60150,
 54445,
 64445,
 57189,
 63218,
 55794
]

Here, X is a matrix where each row is an employee (data point) and each column is a feature. The vector y contains the salaries corresponding to each employee.

Full table representation helps in both understanding the data intuitively and applying mathematical operations effectively in machine learning models.

## Tensor
A tensor is a multi-dimensional array that generalizes scalars (0D), vectors (1D), and matrices (2D) to higher dimensions. Tensors are used to represent complex data structures in machine learning, especially in deep learning.

### Why Tensors Matter in Machine Learning

**1. Image Data (3D Tensors)**
A color image of size 100×100 pixels with 3 color channels (Red, Green, Blue) is represented as a tensor with shape **(100, 100, 3)**:
- Dimension 1: Height (100 pixels)
- Dimension 2: Width (100 pixels)
- Dimension 3: Color channels (3 for RGB)

Example structure:
Image Tensor shape: (100, 100, 3)
image = [
     [[R, G, B], [R, G, B], [R, G, B], ...],   # Row 1
     [[R, G, B], [R, G, B], [R, G, B], ...],   # Row 2
     ...
   ]


**2. Batch of Images (4D Tensors)**
When processing multiple images together (a batch), you get a 4D tensor with shape **(batch_size, height, width, channels)**:
- Example: (32, 100, 100, 3) means 32 images, each 100×100 with 3 color channels.
- This is what you pass to neural networks for training.

**3. Video Data (4D/5D Tensors)**
A video is a sequence of frames, represented as a 4D tensor **(frames, height, width, channels)**:
- Example: (300, 1080, 1920, 3) means 300 frames of 1920×1080 video in RGB.

**4. Time Series Data (3D Tensors)**
Sequential data like stock prices or sensor readings: **(batch_size, time_steps, features)**:
- Example: (32, 100, 5) means 32 sequences, each with 100 time steps and 5 features.

### Common Tensor Operations in Machine Learning

| Operation | Purpose | Example |
|-----------|---------|---------|
| **Reshaping** | Change tensor dimensions without changing data | (100, 100, 3) → (10000, 3) to flatten an image |
| **Slicing** | Extract portions of a tensor | Get the red channel from an image: `image[:, :, 0]` |
| **Concatenation** | Combine multiple tensors | Stack images into a batch |
| **Element-wise operations** | Apply operations to all elements | Normalize pixel values (divide by 255) |
| **Matrix multiplication** | Multiply tensors for neural network computations | Dot product between layer input and weights |

### Key Points to Remember

1. **Tensors are just arrays** - Don't be intimidated! They're just generalized arrays you can index, reshape, and manipulate.

2. **Framework support** - Libraries like PyTorch and TensorFlow are optimized for tensor operations, especially on GPUs.

3. **Memory layout** - The order of dimensions matters:
   - Images: (batch, height, width, channels) in TensorFlow
   - Images: (batch, channels, height, width) in PyTorch
   - Always check your framework's convention!

4. **Why tensors matter** - They allow efficient batch processing (multiple data points at once), which speeds up training on GPUs.

### Summary
In machine learning, tensors are the standard way to represent:
- Individual samples (vectors/matrices for traditional ML)
- Batches of data (multiple samples processed together)
- Complex structures like images, videos, and time series
- Inputs and outputs of neural networks

Understanding tensor shapes and operations is crucial for working with modern deep learning frameworks!
