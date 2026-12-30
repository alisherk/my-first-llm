# Linear Algebra: A Visual Guide

These notes build an intuition for linear transformations and the linear-algebra
ideas used in machine learning.

## Contents

1. [Linear transformations](#linear-transformations)
2. [Basis vectors and matrices](#find-a-transformation-from-its-basis-vectors)
3. [Composition](#composition-of-a-rotation-and-shear)
4. [3D transformations](#representing-a-3d-linear-transformation-with-basis-vectors)
5. [The determinant](#determinant)
6. [Linear systems and inverses](#linear-systems-of-equations)
7. [Rank, column space, and null space](#rank-column-space-and-null-space)
8. [Dot and cross products](#dot-product)
9. [Gaussian elimination](#gaussian-elimination)
10. [Cramer's rule](#cramers-rule-as-a-system-of-linear-equations)
11. [Change of basis](#change-of-basis)
12. [Eigenvalues and eigenvectors](#eigenvalues-and-eigenvectors)
13. [PCA and low-rank compression](#connection-to-pca-and-low-rank-compression)

## Linear transformations

A **linear transformation** is a function between vector spaces that preserves
vector addition and scalar multiplication:

```math
T(u+v)=T(u)+T(v), \qquad T(cv)=cT(v)
```

In other words, the transformation acts consistently on every vector. It can
stretch, rotate, shear, reflect, or collapse the space, but it preserves
addition and scalar multiplication.

For a visual introduction, see
[3Blue1Brown's video on linear transformations](https://www.youtube.com/watch?v=kYB8IZa5AuE&list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab&index=3).

Linear transformations have these useful properties:

- The origin stays fixed: $T(\mathbf{0})=\mathbf{0}$.
- A line maps to a line, or in a degenerate case, to a point.
- Parallel lines remain parallel (or may collapse onto the same line).
- Straight, evenly spaced grid lines remain straight and evenly spaced, though
  their directions and spacing may change.

## Find a transformation from its basis vectors

Consider a vector:

```math
v =
\begin{bmatrix}
-1 \\ 2
\end{bmatrix}
```

In the standard 2D coordinate system, the basis vectors are:

```math
i =
\begin{bmatrix}
1 \\ 0
\end{bmatrix},
\qquad
j =
\begin{bmatrix}
0 \\ 1
\end{bmatrix}
```

Therefore, $v$ can be written as a linear combination:

```math
v = -1i + 2j
```

Now suppose a linear transformation sends the basis vectors to:

```math
i' =
\begin{bmatrix}
1 \\ -2
\end{bmatrix},
\qquad
j' =
\begin{bmatrix}
3 \\ 0
\end{bmatrix}
```

Because linear transformations preserve linear combinations, $v$ moves to the same linear combination of $i'$ and $j'$:

```math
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
```

For any vector $v = xi + yj$, the general formula is:

```math
T(v) = xi' + yj'
```

It is enough to know where the basis vectors land to determine where every vector lands.

The transformed basis vectors can be packaged as the columns of a matrix:

```math
T =
\begin{bmatrix}
1 & 3 \\
-2 & 0
\end{bmatrix}
```

The first column represents $i'$, and the second column represents $j'$.

![Linear transformation in 2D](./visuals/linear_transform.jpeg)

A matrix is a coordinate-based description of a linear transformation. Its columns tell us where the coordinate basis vectors go, and matrix multiplication uses the input coordinates to form the corresponding combination of those transformed basis vectors.

## Representing a transformation with a matrix

Suppose:

```math
i' =
\begin{bmatrix}
a \\ c
\end{bmatrix},
\qquad
j' =
\begin{bmatrix}
b \\ d
\end{bmatrix}
```

Place these transformed basis vectors as columns in a matrix:

```math
A =
\begin{bmatrix}
a & b \\
c & d
\end{bmatrix}
```

Multiplying the matrix by a vector gives:

```math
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
```

Thus, each column of $A$ is the destination of a basis vector.

For a 90-degree counterclockwise rotation:

```math
i' =
\begin{bmatrix}
0 \\ 1
\end{bmatrix},
\qquad
j' =
\begin{bmatrix}
-1 \\ 0
\end{bmatrix}
```

so the transformation matrix is:

```math
R =
\begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
```

## Composition of a rotation and shear

Composition means applying one linear transformation after another.
To find the combined result, we can follow the standard basis vectors through each transformation.

Start with:

```math
i =
\begin{bmatrix}
1 \\ 0
\end{bmatrix},
\qquad
j =
\begin{bmatrix}
0 \\ 1
\end{bmatrix}
```

### 1. Rotate 90 degrees counterclockwise

The rotation matrix is:

```math
R =
\begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
```

It sends the basis vectors to:

```math
i' = Ri =
\begin{bmatrix}
0 \\ 1
\end{bmatrix},
\qquad
j' = Rj =
\begin{bmatrix}
-1 \\ 0
\end{bmatrix}
```

### 2. Apply an x-direction shear

An x-direction shear moves each point according to:

```math
T(x,y) = (x + ky,\ y)
```

For $k = 1$, the shear matrix is:

```math
S =
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
```

Applying the shear to the rotated basis vectors gives:

```math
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
```

```math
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
```

The final basis vectors become the columns of the combined transformation:

```math
T =
\begin{bmatrix}
i'' & j''
\end{bmatrix}
=
\begin{bmatrix}
1 & -1 \\
1 & 0
\end{bmatrix}
```

We can obtain the same matrix by multiplying the transformations:

```math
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
```

The order matters: the rightmost matrix acts first. In general, $AB\neq BA$,
so changing the order of transformations usually changes the result. For a
vector $v$, $ABv$ means “apply $B$, then apply $A$.”

For an example using code, see [`rotation_shear.py`](./rotation_shear.py).

## Representing a 3D linear transformation with basis vectors

In 3D, the standard coordinate basis vectors are:

```math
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
```

Every vector can be written as a linear combination of these basis vectors:

```math
v =
\begin{bmatrix}
x \\ y \\ z
\end{bmatrix}
= xi + yj + zk
```

![3D coordinate system](./visuals/3d_coord_system.jpeg)

As in 2D, a linear transformation is completely determined once we know where
$i$, $j$, and $k$ land.

## Example: a 90-degree rotation around the y-axis

Using the right-hand rule, the rotation matrix for an angle $\theta$ around
the y-axis is:

```math
R_y(\theta) =
\begin{bmatrix}
\cos\theta & 0 & \sin\theta \\
0 & 1 & 0 \\
-\sin\theta & 0 & \cos\theta
\end{bmatrix}
```

For a rotation of $-90^\circ$ about the y-axis, $\hat{i}$ maps to
$\hat{k}$ and $\hat{k}$ maps to $-\hat{i}$. Using the right-hand rule,
the matrix is:

```math
R_y(-90^\circ) =
\begin{bmatrix}
0 & 0 & -1 \\
0 & 1 & 0 \\
1 & 0 & 0
\end{bmatrix}
```

The basis vectors become:

```math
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
```

Notice that the y-axis basis vector does not change, while the x and z basis
vectors exchange their directions.

![3D coordinate system](./visuals/90_degree_rotation.jpeg)

Place these transformed basis vectors as the columns of the transformation
matrix:

```math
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
```

To transform a vector, combine the transformed basis vectors using its
original coordinates:

```math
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
```

For example, $[2,3,4]$ maps to:

```math
A
\begin{bmatrix}
2 \\ 3 \\ 4
\end{bmatrix}
=
\begin{bmatrix}
-4 \\ 3 \\ 2
\end{bmatrix}
```

![Vector after 90-degree rotation](./visuals/vector_after_90_deg_rotation.jpeg)

The key pattern in 3D is the same as in 2D:

- Each **column** of a matrix is the destination of one basis vector.
- Multiplying the matrix by a vector produces a linear combination of those
  columns.
- Matrix multiplication represents composition of transformations.

## Determinant

The determinant describes how a square matrix $A$ changes area or volume
under the transformation $T(\mathbf{x})=A\mathbf{x}$:

- In 2D, the absolute value of the determinant is the area-scaling factor.
- In 3D, the absolute value of the determinant is the volume-scaling factor.
- A positive determinant preserves orientation.
- A negative determinant reverses orientation.
- A zero determinant means the transformation collapses at least one
  dimension and is not invertible.

The sign tells us about orientation; the absolute value tells us about scale.
For example, a determinant of 2 doubles every area, while a determinant of -1
preserves area but reverses orientation.

For a 2-by-2 matrix,

```math
A =
\begin{bmatrix}
a & b \\
c & d
\end{bmatrix},
\qquad
\det(A)=ad-bc
```

### Why a non-zero determinant matters

If the determinant is non-zero, the transformation does not collapse space
into a lower dimension. The matrix is invertible, so there is a unique input
for every output.

## Linear systems of equations

A **linear system** is a set of linear equations that share the same unknowns.
For a visual introduction, see
[3Blue1Brown's video on linear systems](https://www.youtube.com/watch?v=uQhTuRlWMxw&list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab&index=7).

For example:

```math
\begin{aligned}
2x + 5y + 3z &= 7 \\
4x + 8z &= 7 \\
x + 3y &= 2
\end{aligned}
```

In matrix form, the system is:

```math
\begin{bmatrix}
2 & 5 & 3 \\
4 & 0 & 8 \\
1 & 3 & 0
\end{bmatrix}
\begin{bmatrix}
x \\ y \\ z
\end{bmatrix}
=
\begin{bmatrix}
7 \\ 7 \\ 2
\end{bmatrix}
```

### Inverse matrices

When you apply a transformation matrix $A$ to a vector $\mathbf{x}$, you get the moved vector $\mathbf{y}$:

```math
\mathbf{y} = A\mathbf{x}
```

To recover the original vector $\mathbf{x}$ from the moved vector $\mathbf{y}$, you multiply $\mathbf{y}$ by $A^{-1}$ (assuming $\det(A) \neq 0$):

```math
\mathbf{x} = A^{-1}\mathbf{y}
```

So if a matrix $A$ rotates vectors by $90^\circ$ counterclockwise, its inverse $A^{-1}$ rotates them by $90^\circ$ clockwise (i.e., $-90^\circ$).

A $90^\circ$ counterclockwise rotation matrix is:

```math
A = \begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
```

Its inverse is a $90^\circ$ clockwise rotation matrix:

```math
A^{-1} = \begin{bmatrix}
0 & 1 \\
-1 & 0
\end{bmatrix}
```

Multiply them together and you get the identity matrix (no net movement):

```math
A A^{-1} = \begin{bmatrix}
0 & -1 \\
1 & 0
\end{bmatrix}
\begin{bmatrix}
0 & 1 \\
-1 & 0
\end{bmatrix}
=
\begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix}
```

So Identity matrix represents no net movement. It means that we are back to the original position after applying a transformation and its inverse.

Once we find the inverse matrix $A^{-1}$, we can use it to solve linear
systems of equations as long as $\det(A)\neq 0$:

```math
\mathbf{x} = A^{-1}\mathbf{y}
```

Starting from a linear system written as: $A\mathbf{x} = \mathbf{y}$

So you can solve this equation by multiplying both sides by $A^{-1}$:

```math
\begin{aligned}
A^{-1}(A\mathbf{x})
  &= A^{-1}\mathbf{y} \\
(A^{-1}A)\mathbf{x}
  &= A^{-1}\mathbf{y} \\
I\mathbf{x}
  &= A^{-1}\mathbf{y} \\
\mathbf{x}
  &= A^{-1}\mathbf{y}
\end{aligned}
```


### Example: solve a 2-by-2 system

Consider:

```math
\begin{aligned}
2x+2y&=-4 \\
x+3y&=-1
\end{aligned}
\qquad\Longleftrightarrow\qquad
\begin{bmatrix}
2 & 2 \\
1 & 3
\end{bmatrix}
\begin{bmatrix}
x \\ y
\end{bmatrix}
=
\begin{bmatrix}
-4 \\ -1
\end{bmatrix}
```

#### 1. Check that the matrix is invertible

For a 2-by-2 matrix, the determinant is $ad-bc$. In this example:

```math
\det(A)=(2)(3)-(2)(1)=4
```

Because the determinant is non-zero, A^{-1} exists.

#### 2. Find the inverse

For a 2-by-2 matrix:

```math
\begin{bmatrix}
a & b \\
c & d
\end{bmatrix}^{-1}
=
\frac{1}{ad-bc}
\begin{bmatrix}
d & -b \\
-c & a
\end{bmatrix}
```

Therefore:

```math
A^{-1}=\frac{1}{4}
\begin{bmatrix}
3 & -2 \\
-1 & 2
\end{bmatrix}
```

#### 3. Solve for the unknown vector

```math
\begin{aligned}
\mathbf{x}
&=A^{-1}\mathbf{y} \\
&=\frac{1}{4}
\begin{bmatrix}
3 & -2 \\
-1 & 2
\end{bmatrix}
\begin{bmatrix}
-4 \\ -1
\end{bmatrix} \\
&=\frac{1}{4}
\begin{bmatrix}
-10 \\ 2
\end{bmatrix}
=
\begin{bmatrix}
-2.5 \\ 0.5
\end{bmatrix}
\end{aligned}
```

You can verify the result with NumPy:

```python
import numpy as np

A = np.array([[2, 2], [1, 3]])
b = np.array([-4, -1])
x = np.linalg.solve(A, b)
print(x)  # [-2.5  0.5]
```

In machine learning, $A\mathbf{x} = \mathbf{y}$ can model a linear mapping
from inputs to outputs. However, model layers also use nonlinear operations,
and many practical systems are rectangular or singular. Such problems are
often handled with least squares or optimization rather than by explicitly
computing an inverse.

For a language model, text is first tokenized and represented numerically.
The model then applies many learned transformations and nonlinear operations
to build contextual representations and produce output scores. This is more
complex than a single matrix multiplication, but the linear-system example
helps explain what a matrix does to a vector.

## Rank, column space, and null space

The rank of a matrix is the dimension of its column space: the number of
linearly independent directions its columns span. For an $m \times n$ matrix
$A$:

- Entries per column: $m$ (ambient space $\mathbb{R}^m$).
- Number of column vectors: $n$.
- Rank: $\dim(\operatorname{Col}(A))$. For
  $A = \begin{pmatrix} 1 & 2 \\ 2 & 4 \\ 3 & 6 \end{pmatrix}$, there are two
  column vectors in $\mathbb{R}^3$. Because the second is $2$ times the first,
  they are linearly dependent and span a 1D line, so
  $\operatorname{rank}(A) = 1$.

Because every column points along the exact same line, so you never unlock a second direction no matter how you combine them.
For a matrix to have a higher rank, its columns must point in different directions, providing linearly independent vectors that span a larger subspace.

So span of the vector is the set of all scalar multiples of that vector, forming a line through the origin in the vector space.


### Column space

Rank is dictated by the column space, meaning the dimensions that can form linearly independent column vectors. The more linearly independent columns you have, the higher the rank of the matrix.

```math
\operatorname{rank}(A) = \dim(\operatorname{Col}(A))
```

### Null space

The **null space** contains all input vectors that $A$ maps to zero:

```math
\operatorname{Nul}(A)=\{\mathbf{x}\in\mathbb{R}^{n}:A\mathbf{x}=\mathbf{0}\}
```

These are the input directions that the transformation collapses.

### Rank-nullity theorem

The number of input dimensions is split between the dimensions that survive
(rank) and the dimensions that collapse to zero (nullity):

```math
\operatorname{rank}(A)+\operatorname{nullity}(A)=n
```

Here, $n$ is the number of columns of $A$, or the dimension of its input
space. For a 2-by-2 matrix, rank 1 means nullity 1; rank 0 means nullity 2.

A non-zero vector in the null space means different inputs can produce the
same output. In that case the transformation is not one-to-one and, for a
square matrix, has no inverse.

## Dot product

For vectors v and a, the dot product is defined as follows:

```math
\mathbf{v}\cdot\mathbf{w}
=\sum_i v_iw_i
=\|\mathbf{v}\|\,\|\mathbf{w}\|\cos\theta
```

The dot product measures alignment:

- **Positive:** the vectors point generally in the same direction.
- **Zero:** the vectors are perpendicular (orthogonal).
- **Negative:** the vectors point generally in opposite directions.

The dot product is used to compare embedding vectors. A zero dot product means
the vectors are orthogonal (perpendicular to each other)

### Shining the Light Analogy
Imagine shining a light straight down onto Vector A from an angle perpendicular to Vector A. The shadow that Vector B casts onto Vector A represents how much of Vector B is aligned with Vector A. This is exactly what the dot product measures.

The Shadow (Scalar Projection): If Vector A has a length of 1 (a unit vector), shining a light straight down at a 90° angle onto Vector A casts a shadow of Vector B. The length of that shadow is the exact value of the dot product:

`Shadow length = length of B * cos(angle)`

![shining the light analogy for dot product](./visuals/dot_product_shadow.jpeg)

## Cross product

For two vectors $\mathbf{v}$ and $\mathbf{w}$ in 3D, the cross product
$\mathbf{v}\times\mathbf{w}$ is perpendicular to both. Its magnitude is the
area of the parallelogram they span:

```python
import torch

v = torch.tensor([1.0, 2.0, 3.0])
w = torch.tensor([4.0, 5.0, 6.0])

cross_product = torch.cross(v, w)
print(cross_product)
```


```math
\|\mathbf{v}\times\mathbf{w}\|
=\|\mathbf{v}\|\,\|\mathbf{w}\|\sin\theta
```

Thus, $\|\mathbf{v}\times\mathbf{w}\|$ is the determinant (area) of the
parallelogram spanned by $\mathbf{v}$ and $\mathbf{w}$.

## Gaussian elimination

Gaussian elimination solves linear systems $A\mathbf{x} = \mathbf{b}$ using
row operations instead of determinants.

For example, consider the system:

```math
3x + 2y = -4
```
```math
-1x + 2y = -2
```

The augmented matrix is:

```math
\begin{bmatrix}
3 & 2 & -4 \\
-1 & 2 & -2
\end{bmatrix}
```

Step 1 — Swap row 1 and row 2 to get a clean pivot:

```math
\begin{bmatrix} -1 & 2 & -2 \\ 3 & 2 & -4 \end{bmatrix}
```

Step 2 — Eliminate below the pivot ($R_2 \leftarrow R_2 + 3R_1$):

```math
\begin{bmatrix} -1 & 2 & -2 \\ 0 & 8 & -10 \end{bmatrix}
```

### Detailed explanation: what happened in Step 2

#### Multiply Row 1 by 3

- 3 * (-1) = -3
- 3 * ( 2) =  6
- 3 * (-2) = -6

So 3 * Row 1 is [-3, 6, -6].

#### Add It to Row 2 (Entry by Entry)
- Column 1 (x term): 3 + (-3) = 0   ← this is the zero we wanted
- Column 2 (y term): 2 + 6 = 8
- Right-hand side: -4 + (-6) = -10

#### New matrix

- Row 1 stays the same: [-1,  2, -2]
- Row 2 becomes: [ 0,  8, -10]   (meaning 0x + 8y = -10, i.e., 8y = -10)

Step 3 — Back-substitute:
- **From row 2:** $8y = -10$, so $y = -5/4$.
- **From row 1:** $-x + 2(-5/4) = -2$, so $x = -1/2$.



## Cramer's rule as a system of linear equations

```math
3x + 2y = -4
```

```math
-1x + 2y = -2
```

Geometrically, the setup can be written as:

```math
\begin{bmatrix}
3 & 2 \\
-1 & 2
\end{bmatrix}
\begin{bmatrix}
x \\
y
\end{bmatrix}
=
\begin{bmatrix}
-4 \\
-2
\end{bmatrix}
```

The question is: which input vector $\mathbf{v}=[x,y]^T$ does the
transformation $A$ send to the output vector $\mathbf{b}=[-4,-2]^T$?

### The geometric idea

Let $\mathbf{i}$ and $\mathbf{j}$ be the standard basis vectors. The
signed area of the parallelogram spanned by $\mathbf{i}$ and $\mathbf{v}$
is $y$; the signed area spanned by $\mathbf{v}$ and $\mathbf{j}$ is
$x$. Applying $A$ multiplies each signed area by $\det(A)$.

Write $\mathbf{a}_1$ and $\mathbf{a}_2$ for the columns of $A$. Since
$A\mathbf{i}=\mathbf{a}_1$, $A\mathbf{j}=\mathbf{a}_2$, and
$A\mathbf{v}=\mathbf{b}$, the transformed parallelograms have signed areas

```math
\det(\mathbf{a}_1,\mathbf{b})=y\det(A),
\qquad
\det(\mathbf{b},\mathbf{a}_2)=x\det(A).
```

The order of the columns matters: determinants represent signed areas, so
their signs also account for orientation. If $\det(A)\ne 0$, dividing by
$\det(A)$ gives **Cramer's rule**:

```math
x=\frac{\det(\mathbf{b},\mathbf{a}_2)}{\det(A)},
\qquad
y=\frac{\det(\mathbf{a}_1,\mathbf{b})}{\det(A)}.
```

In other words, replace the column corresponding to the unknown with the
output vector, take the determinant, and divide by $\det(A)$.

### Solving the example

First calculate the determinant of the original matrix:

```math
\det(A)=
\begin{vmatrix}
3 & 2 \\
-1 & 2
\end{vmatrix}
=3(2)-2(-1)=8.
```

Replace the first column with the output vector to find $x$:

```math
x=\frac{
\begin{vmatrix}
-4 & 2 \\
-2 & 2
\end{vmatrix}}{8}
=\frac{(-4)(2)-2(-2)}{8}
=-\frac{1}{2}.
```

Replace the second column with the output vector to find $y$:

```math
y=\frac{
\begin{vmatrix}
3 & -4 \\
-1 & -2
\end{vmatrix}}{8}
=\frac{3(-2)-(-4)(-1)}{8}
=-\frac{5}{4}.
```

So the input vector is $\mathbf{v}=[-\frac12,-\frac54]^T$. Checking it:

```math
3\left(-\frac12\right)+2\left(-\frac54\right)=-4,
\qquad
-\left(-\frac12\right)+2\left(-\frac54\right)=-2.
```

If $\det(A)=0$, Cramer's rule cannot be used because division by zero is
undefined. The transformation collapses the plane to a line or a point, and
the system has either no solutions or infinitely many solutions.

![Cramer's rule ](./visuals/cramers.jpeg)

We are computing a new area for $x$ and $y$ based on the coordinates of the
matrix and taking the ratio against the original matrix determinant. Each
coordinate is the ratio of a "new, swapped" area divided by the original
matrix area $\det(A)$.

## Change of basis

A **change of basis** re-expresses the same vector using different coordinate
axes (or unit "rulers"). The vector itself stays put; only the numbers used to
describe it change.

Let $P$ have the new basis vectors as its columns. Then
$\mathbf{x}_{\text{std}} = P\mathbf{x}_{\text{new}}$ converts new coordinates
to standard coordinates, while
$\mathbf{x}_{\text{new}} = P^{-1}\mathbf{x}_{\text{std}}$ converts back. For
an orthonormal basis, $P^{-1}=P^\top$.

### Define the bases

The standard basis is

```math
\mathbf{i} = \begin{bmatrix} 1 \\ 0 \end{bmatrix},
\qquad
\mathbf{j} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}.
```

Choose a new orthonormal basis rotated $45^\circ$ counterclockwise:

```math
\mathbf{u} =
\begin{bmatrix}
\frac{1}{\sqrt{2}} \\
\frac{1}{\sqrt{2}}
\end{bmatrix},
\qquad
\mathbf{v} =
\begin{bmatrix}
-\frac{1}{\sqrt{2}} \\
\frac{1}{\sqrt{2}}
\end{bmatrix}.
```

Put the new basis vectors in the columns of $P$:

```math
P =
\begin{bmatrix}
\mathbf{u} & \mathbf{v}
\end{bmatrix}
=
\frac{1}{\sqrt{2}}
\begin{bmatrix}
1 & -1 \\
1 & 1
\end{bmatrix}.
```

### Write vectors in their respective bases

Vector $\mathbf{a}$ in standard coordinates:

```math
\mathbf{a}_{\text{std}} =
\begin{bmatrix}
3 \\
1
\end{bmatrix}
= 3\mathbf{i} + \mathbf{j}.
```

Vector $\mathbf{b}$ in the new $(\mathbf{u},\mathbf{v})$ coordinates:

```math
\mathbf{b}_{\text{new}} =
\begin{bmatrix}
2 \\
-1
\end{bmatrix}
= 2\mathbf{u} - \mathbf{v}.
```

### Convert both vectors to the Standard Basis

Multiply $\mathbf{b}_{\text{new}}$ by $P$ to convert it to standard
coordinates:

```math
\begin{aligned}
\mathbf{b}_{\text{std}}
&= P\mathbf{b}_{\text{new}} \\
&= \frac{1}{\sqrt{2}}
\begin{bmatrix}
1 & -1 \\
1 & 1
\end{bmatrix}
\begin{bmatrix}
2 \\
-1
\end{bmatrix} \\
&= \frac{1}{\sqrt{2}}
\begin{bmatrix}
3 \\
1
\end{bmatrix}
\approx
\begin{bmatrix}
2.12 \\
0.71
\end{bmatrix}.
\end{aligned}
```

Now both vectors are in standard coordinates and can be compared directly:

```math
\mathbf{a}_{\text{std}} = (3,1),
\qquad
\mathbf{b}_{\text{std}} \approx (2.12,0.71).
```

### Going the other way: standard to new basis

Because $P$ is orthogonal ($P^{-1}=P^\top$), you can read $\mathbf{a}$ in the
$(\mathbf{u},\mathbf{v})$ frame:

```math
\begin{aligned}
\mathbf{a}_{\text{new}}
&= P^\top\mathbf{a}_{\text{std}} \\
&= \frac{1}{\sqrt{2}}
\begin{bmatrix}
1 & 1 \\
-1 & 1
\end{bmatrix}
\begin{bmatrix}
3 \\ 1
\end{bmatrix} \\
&= \frac{1}{\sqrt{2}}
\begin{bmatrix}
4 \\ -2
\end{bmatrix}
\approx
\begin{bmatrix}
2.83 \\ -1.41
\end{bmatrix}.
\end{aligned}
```

When converting from standard coordinates to the new basis, use $P^\top$
instead of applying $P^{-1}$ explicitly. For an orthogonal basis,
$P^\top=P^{-1}$, so this transpose selects the inverse map.

![Change of Basis Illustration](./visuals/change_of_basis.jpeg)

```python
import math
import torch

s = 1.0 / math.sqrt(2.0)
P = torch.tensor([[s, -s], [s, s]])

a_std = torch.tensor([3.0, 1.0])
b_new = torch.tensor([2.0, -1.0])

b_std = P @ b_new     # tensor([2.1213, 0.7071])
a_new = P.T @ a_std    # tensor([2.8284, -1.4142])
```

#### Vocabulary

An orthonormal set of vectors is a basis whose vectors are both orthogonal
(perpendicular) and normal (unit length):

```math
\|\mathbf{u}\|=1.
```

## Eigenvalues and eigenvectors

An **eigenvector** $\mathbf{v}$ is a nonzero vector whose direction does not
change under a linear transformation $\mathbf{A}$. It may be stretched,
compressed, or flipped, but it stays on the same line:

```math
\mathbf{A}\mathbf{v}=\lambda\mathbf{v}.
```

```python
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
```

![Eigenvectors before and after a linear transformation](./visuals/eigen_vectors.jpeg)

- $\mathbf{v}$ is the eigenvector: a special direction.
- $\lambda$ is the eigenvalue: the factor that scales $\mathbf{v}$.
- The nonzero requirement prevents the equation from becoming true for every
  $\lambda$ at $\mathbf{v}=\mathbf{0}$.

An eigenvalue describes what happens to its eigenvector:

| Eigenvalue $\lambda$ | Effect on the eigenvector |
| ---: | --- |
| $\lambda>1$ | Stretched |
| $0<\lambda<1$ | Compressed |
| $\lambda=0$ | Collapsed onto the zero vector |
| $\lambda<0$ | Scaled and reversed |

Eigenvectors separate a transformation into independent directions, or
**modes**. Eigenvalues describe the strength of each mode. This decomposition
is useful when the transformation is best understood in terms of its
directions rather than in the original coordinate axes.

For a $2\times2$ matrix $\mathbf{A}$, the eigenvalues can be found from a
shorthand based on half the trace and the determinant:

```math
\lambda=m\pm\sqrt{m^2-p},
```

where $m=\frac{\operatorname{tr}(\mathbf{A})}{2}$ and
$p=\det(\mathbf{A})$.


$\operatorname{tr}(\mathbf{A})$ means the **trace** of $\mathbf{A}$: the sum of
its diagonal entries. The trace is defined only for square matrices.

For example:

```math
\mathbf{A}=
\begin{pmatrix}
a & b\\
c & d
\end{pmatrix}
\quad\Rightarrow\quad
\operatorname{tr}(\mathbf{A})=a+d.
```

For the matrix used in the eigenvalue example,

```math
\mathbf{M}=
\begin{pmatrix}
2 & 1\\
1 & 2
\end{pmatrix},
```

the diagonal entries are both $2$, so
$\operatorname{tr}(\mathbf{M})=2+2=4$. Thus, half the trace is
$m=\operatorname{tr}(\mathbf{M})/2=4/2=2$.

### Example

Let

```math
\mathbf{M}=
\begin{pmatrix}
2 & 1\\
1 & 2
\end{pmatrix}.
```

Calculate half the trace and the determinant:
```math
p=\det(\mathbf{M})=(2)(2)-(1)(1)=3.
```

Substitute these values into the quadratic formula:

```math
\lambda
=2\pm\sqrt{2^2-3}
=2\pm\sqrt{4-3}
=2\pm1.
```

Therefore, the two eigenvalues are $\lambda_1=3$ and $\lambda_2=1$.


### When to use eigenvalues and eigenvectors

- **Repeated transformations:** Powers such as $\mathbf{A}^k$ describe
  repeated maps. Eigenvalues help determine whether directions grow, decay,
  oscillate, or remain stable over time.
- **PCA and covariance analysis:** Eigenvectors identify principal directions
  of variance. Their eigenvalues measure how much variance occurs along each
  direction.
- **Hessian matrices in optimization:** Eigenvectors identify curvature
  directions. Eigenvalues indicate sharp curvature, flat directions, or
  negative curvature associated with minima, maxima, and saddle points.
- **Graph analysis:** Eigenvectors of graph matrices reveal spectral modes,
  such as community structure, bottlenecks, and other connectivity patterns.

## Connection to PCA and low-rank compression

Changing basis can reveal directions that are useful for understanding data.
In principal component analysis (PCA), the eigenvectors of a covariance matrix
give the principal directions, and their eigenvalues measure the variance
along those directions. A large eigenvalue means high variance; it does not
automatically mean “signal,” just as a small eigenvalue does not always mean
“noise.”

Keeping only selected principal directions gives a lower-dimensional
approximation of the data. More generally, low-rank methods approximate a
matrix using fewer independent directions. These techniques can reduce
storage or computation, but discarding dimensions also discards information.
