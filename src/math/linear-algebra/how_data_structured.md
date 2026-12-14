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

The same data can be represented by the matrix \(X \in \mathbb{R}^{3 \times 5}\), where 3 is the number of houses (samples) and 5 is the number of features:

$$
X =
\begin{bmatrix}
1800 & 3 & 2 & 8.5 & 12 \\
1500 & 2 & 1 & 5.2 & 30 \\
2400 & 4 & 3 & 12.0 & 5
\end{bmatrix}
$$

Here, each row is one house and each column is one feature:

$$
[
\underbrace{1800}_{\text{Size}},
\underbrace{3}_{\text{Bedrooms}},
\underbrace{2}_{\text{Bathrooms}},
\underbrace{8.5}_{\text{Distance}},
\underbrace{12}_{\text{Age}}
]
$$

## Linear Algebra View

In linear algebra, it is useful to view a dataset from two perspectives:

- **Each row is a sample.** It describes one house, person, or other observation.
- **Each column is a feature.** It contains the values of one variable across all samples.

For the house dataset, the feature columns can be written as column vectors:

$$
\text{Size} =
\begin{bmatrix}
1800 \\ 1500 \\ 2400
\end{bmatrix},
\qquad
\text{Bedrooms} =
\begin{bmatrix}
3 \\ 2 \\ 4
\end{bmatrix},
\qquad
\text{Age} =
\begin{bmatrix}
12 \\ 30 \\ 5
\end{bmatrix}
$$

This feature-wise view makes it easier to calculate statistics such as means and variances or to apply a transformation to every sample for a particular feature.

Each row can also be viewed as a vector. For example, the feature vector for House 1 is:

$$
x_1 =
\begin{bmatrix}
1800 & 3 & 2 & 8.5 & 12
\end{bmatrix}^{T}
\in \mathbb{R}^{5}
$$

The full dataset is therefore an \(n \times d\) matrix:

$$
X \in \mathbb{R}^{n \times d}
$$

where \(n\) is the number of samples and \(d\) is the number of features.

## Why both views matter

- **Row vectors** keep one sample together and make it easy to interpret individual observations.
- **Column vectors** represent all samples for a single feature and are useful for feature-wise calculations.
- The matrix representation allows us to process the entire dataset efficiently with linear algebra operations.

When training a model, we commonly write:

$$
\hat{y} = Xw + b
$$

where:

- \(X\) is an \(n \times d\) matrix, with one sample per row.
- \(w\) is a \(d \times 1\) column vector containing one weight per feature.
- \(b\) is the scalar bias term.
- \(\hat{y}\) is an \(n \times 1\) column vector containing the predicted values for all samples.

The bias and weights can also be combined by adding a column of ones to \(X\). Then the bias becomes an additional weight in \(w\).

| Perspective        | Rows                       | Columns                      | Used by                     |
| ------------------ | -------------------------- | ---------------------------- | --------------------------- |
| **Data table**     | Samples                    | Features                     | Pandas, CSVs, sklearn       |
| **Linear algebra** | Each row = one data vector | Each column = feature vector | Equations, theory, backprop |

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

### 1. A simple two-column dataset

| Years Experience | Salary |
| ----------------: | ------: |
|               1.1 | 39,343 |
|               1.3 | 46,205 |
|               1.5 | 37,731 |
|               2.0 | 43,525 |
|               2.2 | 39,891 |
|               2.9 | 56,642 |
|               3.0 | 60,150 |
|               3.2 | 54,445 |
|               3.2 | 64,445 |
|               3.7 | 57,189 |
|               3.9 | 63,218 |
|               4.0 | 55,794 |

### 2. A dataset with multiple features

| Employee | Years Experience | Education Level | Age | Salary |
| -------: | ---------------: | --------------: | --: | -----: |
|        1 |              1.1 |               3 |  22 | 39,343 |
|        2 |              1.3 |               2 |  25 | 46,205 |
|        3 |              1.5 |               1 |  28 | 37,731 |
|        4 |              2.0 |               3 |  32 | 43,525 |
|        5 |              2.2 |               2 |  35 | 39,891 |
|        6 |              2.9 |               4 |  29 | 56,642 |
|        7 |              3.0 |               3 |  30 | 60,150 |
|        8 |              3.2 |               2 |  31 | 54,445 |
|        9 |              3.2 |               3 |  33 | 64,445 |
|       10 |              3.7 |               4 |  34 | 57,189 |
|       11 |              3.9 |               2 |  36 | 63,218 |
|       12 |              4.0 |               3 |  37 | 55,794 |

For one employee, the feature vector is:

$$
x = [\text{Years Experience}, \text{Education Level}, \text{Age}]
$$

For example, employee 1 has:

$$
x_1 = [1.1,\ 3,\ 22]
$$

The feature matrix $X$ contains one employee per row:

$$
X =
\begin{bmatrix}
1.1 & 3 & 22 \\
1.3 & 2 & 25 \\
1.5 & 1 & 28 \\
2.0 & 3 & 32 \\
2.2 & 2 & 35 \\
2.9 & 4 & 29 \\
3.0 & 3 & 30 \\
3.2 & 2 & 31 \\
3.2 & 3 & 33 \\
3.7 & 4 & 34 \\
3.9 & 2 & 36 \\
4.0 & 3 & 37
\end{bmatrix}
$$

The target vector $y$ contains the corresponding salaries:

$$
y =
\begin{bmatrix}
39343 & 46205 & 37731 & 43525 & 39891 & 56642 &
60150 & 54445 & 64445 & 57189 & 63218 & 55794
\end{bmatrix}^{T}
$$

Here, $X$ is a matrix where each row represents one employee (a data point) and each column represents a feature. The vector $y$ contains the salary associated with each employee.
