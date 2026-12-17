# Linear transformations
A linear transformation is a function between two vector spaces that preserves the operations of vector addition and scalar multiplication.
When we transform one vector, we move all the vectors in the space in a consistent way that preserves the structure of the vector space. This means that the relative positions and directions of the vectors remain unchanged under the transformation.

This is illustrated in the following video: https://www.youtube.com/watch?v=kYB8IZa5AuE&list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab&index=3

Linear transformations have specific rules:

- all lines must remain lines without bending or curving.
- the origin must remain fixed no matter what (the zero vector maps to itself).
- parallel lines must remain parallel.
- grid lines must remain evenly spaced and parallel.

# How can we quickly explain a transformation?

Consider a vector:

$$
v =
\begin{bmatrix}
-1 \\ 2
\end{bmatrix}
$$

In the standard 2D coordinate system, the basis vectors are:

$$
i =
\begin{bmatrix}
1 \\ 0
\end{bmatrix},
\qquad
j =
\begin{bmatrix}
0 \\ 1
\end{bmatrix}
$$

Therefore, \(v\) can be written as a linear combination:

$$
v = -1i + 2j
$$

Now suppose a linear transformation sends the basis vectors to:

$$
i' =
\begin{bmatrix}
1 \\ -2
\end{bmatrix},
\qquad
j' =
\begin{bmatrix}
3 \\ 0
\end{bmatrix}
$$

Because linear transformations preserve linear combinations, \(v\) moves to the same linear combination of \(i'\) and \(j'\):

$$
v'
= -1i' + 2j'
= -1
\begin{bmatrix}
1 \\ -2
\end{bmatrix}
+ 2
\begin{bmatrix}
3 \\ 0
\end{bmatrix}
=
\begin{bmatrix}
5 \\ 2
\end{bmatrix}
$$

For any vector \(v = xi + yj\), the general formula is:

$$
T(v) = xi' + yj'
$$

It is enough to know where the basis vectors land to determine where every vector lands.

The transformed basis vectors can be packaged as the columns of a matrix:

$$
T =
\begin{bmatrix}
1 & 3 \\
-2 & 0
\end{bmatrix}
$$

The first column represents \(i'\), and the second column represents \(j'\).

![Linear transformation in 2D](./visuals/linear_transform.jpeg)

A matrix is a coordinate-based description of a linear transformation. Its columns tell us where the coordinate basis vectors go, and matrix multiplication uses the input coordinates to form the corresponding combination of those transformed basis vectors.

## Representing a transformation with a matrix

Suppose:

$$
i' =
\begin{bmatrix}
a \\ c
\end{bmatrix},
\qquad
j' =
\begin{bmatrix}
b \\ d
\end{bmatrix}
$$

Place these transformed basis vectors as columns in a matrix:

$$
A =
\begin{bmatrix}
a & b \\
c & d
\end{bmatrix}
$$

Multiplying the matrix by a vector gives:

$$
Av =
\begin{bmatrix}
a & b \\
c & d
\end{bmatrix}
\begin{bmatrix}
x \\ y
\end{bmatrix}
=
x
\begin{bmatrix}
a \\ c
\end{bmatrix}
+
y
\begin{bmatrix}
b \\ d
\end{bmatrix}
=
\begin{bmatrix}
ax + by \\ cx + dy
\end{bmatrix}
$$

Thus, each column of \(A\) is the destination of a basis vector.

For a 90-degree counterclockwise rotation:

$$
i' =
\begin{bmatrix}
0 \\ 1
\end{bmatrix},
\qquad
j' =
\begin{bmatrix}
-1 \\ 0
\end{bmatrix}
$$

so the transformation matrix is:

$$
R =
\begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
$$

# Composition of a rotation and shear

Composition means applying one linear transformation after another.
To find the combined result, we can follow the standard basis vectors through each transformation.

Start with:

$$
i =
\begin{bmatrix}
1 \\ 0
\end{bmatrix},
\qquad
j =
\begin{bmatrix}
0 \\ 1
\end{bmatrix}
$$

## 1. Rotate 90 degrees counterclockwise

The rotation matrix is:

$$
R =
\begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
$$

It sends the basis vectors to:

$$
i' = Ri =
\begin{bmatrix}
0 \\ 1
\end{bmatrix},
\qquad
j' = Rj =
\begin{bmatrix}
-1 \\ 0
\end{bmatrix}
$$

## 2. Apply an x-direction shear

An x-direction shear moves each point according to:

$$
T(x,y) = (x + ky,\ y)
$$

For \(k = 1\), the shear matrix is:

$$
S =
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
$$

Applying the shear to the rotated basis vectors gives:

$$
i'' = Si'
=
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
\begin{bmatrix}
0 \\ 1
\end{bmatrix}
=
\begin{bmatrix}
1 \\ 1
\end{bmatrix}
$$

$$
j'' = Sj'
=
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
\begin{bmatrix}
-1 \\ 0
\end{bmatrix}
=
\begin{bmatrix}
-1 \\ 0
\end{bmatrix}
$$

The final basis vectors become the columns of the combined transformation:

$$
T =
\begin{bmatrix}
i'' & j''
\end{bmatrix}
=
\begin{bmatrix}
1 & -1 \\
1 & 0
\end{bmatrix}
$$

We can obtain the same matrix by multiplying the transformations:

$$
T = SR =
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
\begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
=
\begin{bmatrix}
1 & -1 \\
1 & 0
\end{bmatrix}
$$

Matrix multiplication is read from right to left here: \(R\) is applied first, and then \(S\) is applied.
Yes. Multiplying matrices represents applying their transformations one after another.

If B is applied first and A second, the combined transformation is: A * B

For a vector v: A(Bv)

The matrix on the right acts first. So matrix multiplication is generally not commutative: AB usually differs from BA.

Now if we have some vector [x, y], we can apply transformations by first rotation matrix and shear matrix individually, or by using the combined transformation matrix T = SR. (Please checkout `rotation_shear.py` for an example)

So we can conclude that a matrix is a coordinate-based description of a linear transformation. Its columns tell us where the coordinate basis vectors go, and matrix multiplication uses the input coordinates to form the corresponding combination of those transformed basis vectors.

# Representing a 3D linear transformation with basis vectors

In 3D, the standard coordinate basis vectors are:

$$
i =
\begin{bmatrix}
1 \\ 0 \\ 0
\end{bmatrix},
\qquad
j =
\begin{bmatrix}
0 \\ 1 \\ 0
\end{bmatrix},
\qquad
k =
\begin{bmatrix}
0 \\ 0 \\ 1
\end{bmatrix}
$$

Every vector can be written as a linear combination of these basis vectors:

$$
v =
\begin{bmatrix}
x \\ y \\ z
\end{bmatrix}
= xi + yj + zk
$$

![3D coordinate system](./visuals/3d_coord_system.jpeg)

As in 2D, a linear transformation is completely determined once we know where
\(i\), \(j\), and \(k\) land.

## Example: a 90-degree rotation around the y-axis

Using the right-hand rule, the rotation matrix for an angle \(\theta\) around
the y-axis is:

$$
R_y(\theta) =
\begin{bmatrix}
\cos\theta & 0 & \sin\theta \\
0 & 1 & 0 \\
-\sin\theta & 0 & \cos\theta
\end{bmatrix}
$$

For a 90-degree clockwise rotation, viewed as a negative 90-degree clockwise rotation where i hat ends up on k hat and k-hat ends up on -i hat:

$$
R_y(-90^\circ) =
\begin{bmatrix}
0 & 0 & -1 \\
0 & 1 & 0 \\
1 & 0 & 0
\end{bmatrix}
$$

The basis vectors become:

$$
i' =
\begin{bmatrix}
0 \\ 0 \\ 1
\end{bmatrix},
\qquad
j' =
\begin{bmatrix}
0 \\ 1 \\ 0
\end{bmatrix},
\qquad
k' =
\begin{bmatrix}
-1 \\ 0 \\ 0
\end{bmatrix}
$$

Notice that the y-axis basis vector does not change, while the x and z basis
vectors exchange their directions.

![3D coordinate system](./visuals/90_degree_rotation.jpeg)

Place these transformed basis vectors as the columns of the transformation
matrix:

$$
A =
\begin{bmatrix}
i' & j' & k'
\end{bmatrix}
=
\begin{bmatrix}
0 & 0 & -1 \\
0 & 1 & 0 \\
1 & 0 & 0
\end{bmatrix}
$$

To transform a vector, combine the transformed basis vectors using its
original coordinates:

$$
A
\begin{bmatrix}
x \\ y \\ z
\end{bmatrix}
=
x
\begin{bmatrix}
0 \\ 0 \\ 1
\end{bmatrix}
+
y
\begin{bmatrix}
0 \\ 1 \\ 0
\end{bmatrix}
+
z
\begin{bmatrix}
-1 \\ 0 \\ 0
\end{bmatrix}
=
\begin{bmatrix}
-z \\ y \\ x
\end{bmatrix}
$$

For example, \([2,3,4]\) maps to:

$$
A
\begin{bmatrix}
2 \\ 3 \\ 4
\end{bmatrix}
=
\begin{bmatrix}
-4 \\ 3 \\ 2
\end{bmatrix}
$$

The key pattern in 3D is the same as in 2D:

- Each **column** of a matrix is the destination of one basis vector.
- Multiplying the matrix by a vector produces a linear combination of those
  columns.
- Matrix multiplication represents composition of transformations.

# What is the determinant of the linear transformation
What does determinant of a linear transformation represent?

The determinant of a linear transformation represent the area scaling factor (in 2D) or volume scaling factor (in 3D) of the transformation. It tells us how the transformation stretches or compresses space. A positive determinant indicates that the orientation is preserved, while a negative determinant indicates that the orientation is reversed.

Compute determinant by 2d matrix:

For a 2x2 matrix:
[
  a, b,
  c, d
]

# why determinant matters

The determinant tells us how the linear transformation affects areas (in 2D) or volumes (in 3D). For example:
- If det = 2 for a 2D transformation, any area will be scaled by a factor of 2.
- If det = -1 for a 2D transformation, any area will be preserved in size but the orientation will be reversed.

what is the formula for computing the determinant?

For a 2x2 matrix:
[
  a, b,
  c, d
]

The determinant is given by:
det = ad - bc

# Under the light of visual linear transformations, we will look at:
- inverse matrices
- column space
- rank
- null space

# What is a linear system of equations https://www.youtube.com/watch?v=uQhTuRlWMxw&list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab&index=7
### Geometric Intuition of a Non-Zero Determinant
Let’s assume a linear transformation has a **non-zero determinant** (det(A) != 0).

* **Space Preservation:** This means the transformation does not collapse space into a lower dimension (e.g., squishing a 2D plane into a 1D line, or a 3D volume into a 2D flat plane).
* **Area/Volume Scaling:** The value of the determinant tells us exactly how much area (in 2D) or volume (in 3D) is scaled by the transformation. Even if the space is stretched or compressed, a non-zero value guarantees that regions still maintain a non-zero area or volume.
* **Invertibility:** Because the space isn't collapsed, the transformation is **invertible**. There exists an inverse transformation that can perfectly undo or reverse its effect.

A linear system of equations is a collection of one or more linear equations involving the same set of variables.

6x - 3y + 2z = 7 =>  x, y, z are unknown variables

A special way to organize is to throw vars on the left and constants on the right:
2x + 5y + 3z = 7
4x - 0y + 8z = 7
1x + 3y + 0z = 2

We can also organize it like a matrix multiplication problem:

A           x          v
[
  2, 5, 3,
  4, 0, 8, [x, y, z] = [7, 7, 2]
  1, 3, 0
]

A * x' = v'

Inverse transformation refers to finding a matrix that reverses the effect of the original transformation. If A is the matrix representing the linear transformation, then the inverse transformation is represented by A^(-1).

so A-1 * A = [1, 0, 0,
              0, 1, 0,
              0, 0, 1]

transformation that does nothing, i.e., the identity transformation.


Lets start with a simple example of a 2x2 matrix to solve a system of linear equations:
2x + 2y = -4
1x + 3y = -1

A * x' = v'
[
  2, 2,
  1, 3
] * [x, y] = [-4, -1]

We want to find the starting vector x that becomes the target vector v after a transformation.

Think of it this way:
- Matrix A moves the starting vector x to the target vector v.
- The inverse of matrix A works backward, finding the starting vector x from the target vector v.

### Step 1: Evaluating the Matrix Determinant
Consider the 2 x 2 coefficient matrix A:

A =
[
  2  2
  1  3
]

For a 2 x 2 matrix
[
  a  b
  c  d
]

the determinant is calculated as ad - bc:
det(A) = (2 * 3) - (2 * 1) = 6 - 2 = 4

Since det(A) = 4 (which is non-zero), the transformation scales areas by a factor of 4, and an inverse matrix (A^-1) is guaranteed to exist.

### Step 2: Calculating the Inverse Matrix
inverse formula for a 2 x 2 matrix is: A^-1 = (1 / det(A)) * [d  -b
                                                             -c   a]

put numbers from our matrix A into the formula:
A^-1 = (1 / 4) * [3  -2
                  -1   2]


### Step 3: Multiplying by the Inverse to Find the Starting Vector

To find the starting vector x, we multiply the inverse matrix A^-1 by the target vector v:

x = A^-1 * v
  = (1 / 4) * [3  -2
                -1   2] * [-4, -1]

  = (1 / 4) * [(-12 + 2), (4 - 2)]
  = (1 / 4) * [-10, 2]
  = [-2.5, 0.5]

```python
  import numpy as np

  A = np.array([[2, 2], [1, 3]])
  v = np.array([-4, -1])
  x = np.linalg.solve(A, v)
  print(x)
```

Let's apply our knowledge why finding x is so important and what is this x really in ML. In machine learning, x often represents the input features, and v represents the output or target. Finding x from v using the inverse of the transformation matrix A helps us understand how the input features contribute to the output.

Matrix A is the machine (weights), x is what you feed into the machine, and v is what the machine spits out at the end.

When you solve the linear system Ax = v, you are looking at the baked cake v, you know exactly how the oven works (A), and you are trying to guess backward to find the exact recipe of raw ingredients x that was put inside in the first place.

Here is a simple view of how a language model can answer a question:

Step 1: Turn text into tokens
The computer doesn't read the letters. It breaks your sentence into tokens and converts them into a combined high-dimensional input vector x

Step 2: Passing Through the Frozen Matrix Machine (A)
The model applies a series of transformations using its learned weight matrix to process the input vector x and capture the context of the question.

Step 3: Arriving at the Destination Vector (v)
After bouncing through all the layers, the final linear transformation spits out the destination vector v.

### What is Rank? (The Simple Intuition)
Think of the **rank** of a matrix as the **dimension of the output space** after the transformation does its work. It tells you whether the matrix preserves your space or squishes it flat.
The word rank means the number of dimensions in the output space.

For a 2D transformation using a 2 by 2 matrix:
* **Rank 2:** Space is fully preserved. The plane stays two-dimensional, and you can move in any direction.
* **Rank 1:** The plane collapses to a single line. One dimension is lost, and you can only move along that line.
* **Rank 0:** Everything collapses to a single point, the origin (0, 0). This happens when every value in the matrix is zero.

#### Connecting Rank to the Determinant
* If the determinant is not zero, the matrix has full rank (rank 2 for a 2 by 2 matrix). Space did not collapse, and you can undo the transformation.
* If the determinant is zero, the matrix has lower rank (rank 1 or 0). Space collapsed, information was lost, and you cannot undo the transformation because no inverse matrix exists.


### What is Null Space? (The Simple Intuition)
The null space of a matrix is the set of all input vectors that become zero after the transformation.
It is the space of all vectors that become null (zero) after the transformation because they land on the zero vector.
Think of it as the part of the input space that gets collapsed to zero.

#### The Law of Conservation of Dimensions (Rank-Nullity Theorem)
There is a balance between rank, which counts the dimensions that remain, and null space dimension, which counts the dimensions that collapse to zero.

Rank + null space dimension = total starting dimensions

For a 2D space using a 2 by 2 matrix:
* **Rank 2:** The space is preserved. Only the zero vector maps to zero, so the null space has dimension 0.
* **Rank 1:** The space collapses to a line. The null space is a line and has dimension 1. Rank 1 plus null space dimension 1 equals 2.
* **Rank 0:** The entire plane collapses to the origin. The null space is the whole plane and has dimension 2.

#### Why does Null Space matter when solving A times x = v?
If the null space contains more than just the zero vector, information was lost. Different input vectors can map to the same output, so the transformation cannot be reversed uniquely. A matrix with a null space dimension of at least 1 does not have an inverse.


#### Dot product
The dot product is the ultimate mathematical tool for checking alignment and compatibility.
Geometrically, you can think of it using three simple steps:
- The Setup: You place two arrows so they start at the exact same point.
- The Shadow: You shine a light straight down from the tip of the first arrow onto the second arrow. This casts a shadow.
- The Score: You multiply the length of that shadow by the total length of the second arrow.

The resulting number is your final score, which tells you how well aligned they are:
- High Positive Score: The arrows are pointing in mostly the same direction. The shadow is long. In an LLM, this means two words share a very close contextual meaning (like "apple" and "pear").
- Zero Score: The arrows are perfectly perpendicular, standing at a 90-degree angle. The shadow completely disappears into a single dot at the origin. They share zero direction, meaning they lie in each other's null space. In an LLM, this means the words are completely irrelevant to each other (like "apple" and "quantum physics").
- Negative Score: The arrows are pointing in opposite directions. The shadow falls backward. They are working against each other.

#### Cross Product
The cross product is a way to find a vector that is perpendicular to two given vectors in 3D space.
v` * w` = area of the parallelogram formed by v and w

[THE PHILOSOPHY]
"Linear algebra is the art of manipulating objects in space so that
 we can assign the right object to the right space."

[THE BLUEPRINT]
1. THE SCRAMBLED PUZZLE (Raw Data):
   Chaotic, tangled, and coupled variables viewed from an unhelpful,
   arbitrary standard coordinate system.

2. THE CALCULATING BOX (Change of Basis - P⁻¹):
   Dropping the puzzle piece into a specialized slot that aligns
   perfectly with the internal geometry of the data, translating it
   into independent, decoupled scalar sliders (Diagonal Matrix - D).

3. THE LOUDEST DIRECTIONS (Eigenvectors & Eigenvalues):
   The box identifies the true, structural axes of the system.
   Large eigenvalues track the core signal; tiny eigenvalues track
   the useless, random noise.

4. THE SPATIAL SQUISH (Low-Rank Compression):
   Intentionally setting unwanted, noisy eigenvalues to 0 to collapse
   unnecessary coordinates—cancelling out the mess and leaving a clean,
   lightweight, hyper-efficient space.
