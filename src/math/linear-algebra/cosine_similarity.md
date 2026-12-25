# Cosine Similarity

Cosine similarity measures how closely two non-zero vectors point in the same
direction. It is the cosine of the angle between them, so it compares their
directions rather than their lengths.

## Formula

For vectors $\mathbf{A}$ and $\mathbf{B}$:

$$
\operatorname{cosine\_similarity}(\mathbf{A}, \mathbf{B})
= \frac{\mathbf{A} \cdot \mathbf{B}}
{\|\mathbf{A}\|\,\|\mathbf{B}\|}
= \cos(\theta),
$$

where:

- $\mathbf{A} \cdot \mathbf{B}$ is their dot product.
- $\|\mathbf{A}\|$ and $\|\mathbf{B}\|$ are their magnitudes (lengths).
- $\theta$ is the angle between the two vectors, measured from their shared
  origin.

The result ranges from $-1$ to $1$:

| Value | Angle | Meaning |
| --- | --- | --- |
| $1$ | $0^\circ$ | Same direction |
| $0$ | $90^\circ$ | Perpendicular directions |
| $-1$ | $180^\circ$ | Opposite directions |

Values between these extremes indicate partial alignment. Cosine similarity
is undefined if either vector is the zero vector, because its magnitude is
zero and the formula would divide by zero.

## Worked example

Let

$$
\mathbf{A} = [1,2,3],
\qquad
\mathbf{B} = [4,5,6].
$$

First compute the dot product and magnitudes:

$$
\begin{aligned}
\mathbf{A} \cdot \mathbf{B}
&= (1)(4) + (2)(5) + (3)(6) = 32, \\
\|\mathbf{A}\|
&= \sqrt{1^2 + 2^2 + 3^2} = \sqrt{14}, \\
\|\mathbf{B}\|
&= \sqrt{4^2 + 5^2 + 6^2} = \sqrt{77}.
\end{aligned}
$$

Substitute into the formula:

$$
\operatorname{cosine\_similarity}(\mathbf{A}, \mathbf{B})
= \frac{32}{\sqrt{14}\sqrt{77}}
= \frac{32}{\sqrt{1078}}
\approx 0.975.
$$

The positive value, close to $1$, means the vectors point in similar
directions.

## Geometric example

If the angle between two non-zero vectors is $30^\circ$, their cosine
similarity is

$$
\cos(30^\circ) \approx 0.866.
$$

Their lengths do not affect this result: the magnitudes in the numerator and
denominator cancel. The angle is measured between the two vectors—not between
a vector and the horizontal $x$-axis.
