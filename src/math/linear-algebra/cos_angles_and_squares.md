# Cosine Angles and the Pythagorean Theorem

In a right triangle, the **cosine** of an acute angle is the ratio of the
adjacent leg to the hypotenuse:

$$
\cos(\theta) =
\frac{\text{length of the adjacent leg}}{\text{length of the hypotenuse}}.
$$

The adjacent leg is the leg that forms $\theta$ together with the
hypotenuse. The opposite leg is the leg across from $\theta$. The
hypotenuse is always the longest side and is opposite the right angle.

## Common angles

| Angle $\theta$ | $\cos(\theta)$ | Decimal |
| ---: | ---: | ---: |
| $0^\circ$ | $1$ | $1.000$ |
| $30^\circ$ | $\frac{\sqrt{3}}{2}$ | $0.866$ |
| $45^\circ$ | $\frac{\sqrt{2}}{2}$ | $0.707$ |
| $60^\circ$ | $\frac{1}{2}$ | $0.500$ |
| $90^\circ$ | $0$ | $0.000$ |

The square roots come from the Pythagorean theorem:

$$
a^2+b^2=c^2,
$$

where $c$ is the hypotenuse and $a$ and $b$ are the legs.

## Why $\cos(45^\circ)=\frac{\sqrt{2}}{2}$

Consider an isosceles right triangle whose legs both have length $1$.
To find the hypotenuse $c$, start with the Pythagorean theorem:

$$
a^2+b^2=c^2.
$$

Substitute $a=1$ and $b=1$:

$$
\begin{aligned}
1^2+1^2 &= c^2,\\
1+1 &= c^2,\\
2 &= c^2.
\end{aligned}
$$

Take the positive square root of both sides to find the length $c$:

$$
\begin{aligned}
\sqrt{2} &= \sqrt{c^2},\\
\sqrt{2} &= c.
\end{aligned}
$$

For either $45^\circ$ angle, one leg is adjacent and the other leg is
opposite. Therefore:

$$
\cos(45^\circ)
=\frac{\text{adjacent}}{\text{hypotenuse}}
=\frac{1}{\sqrt{2}}
=\frac{\sqrt{2}}{2}
\approx 0.707.
$$

Why that turns into $\frac{\sqrt{2}}{2}$ for $\cos(45^\circ)$:

Mathematicians just dislike leaving a square root in the denominator, so they multiply the top and bottom by $\sqrt{2}$ to "rationalize" it:$$\frac{1}{\sqrt{2}} \times \frac{\sqrt{2}}{\sqrt{2}} = \frac{\sqrt{2}}{2}$$

## Why $\cos(60^\circ)=\frac{1}{2}$

In a $30^\circ$-$60^\circ$-$90^\circ$ triangle, the shortest leg is half the
hypotenuse.

Let the leg opposite $30^\circ$ have length $1$. Then:

- the hypotenuse has length $2$, and
- the leg opposite $30^\circ$ is also the leg adjacent to $60^\circ$, so it
  has length $1$.

Thus:

$$
\cos(60^\circ)
=\frac{\text{adjacent}}{\text{hypotenuse}}
=\frac{1}{2}
=0.5.
$$

## Why $\cos(30^\circ)=\frac{\sqrt{3}}{2}$

Use the same $30^\circ$-$60^\circ$-$90^\circ$ triangle. The leg adjacent to
$30^\circ$ is opposite $60^\circ$, so first find its length with the
Pythagorean theorem:

$$
\text{adjacent}
=\sqrt{2^2-1^2}
=\sqrt{3}.
$$

Therefore:

$$
\cos(30^\circ)
=\frac{\sqrt{3}}{2}
\approx 0.866.
$$

This is also the same $30^\circ$ triangle-side relationship used to find
$\sin(60^\circ)=\frac{\sqrt{3}}{2}$.

## What happens at $90^\circ$

A $90^\circ$ angle is not the acute angle of a right triangle. In the
coordinate-plane definition, the angle is measured between two rays. At
$90^\circ$, the rays are perpendicular, so there is no adjacent leg pointing
in the horizontal direction: the projection onto the other ray is zero.

$$
\cos(90^\circ)=0.
$$

![Four right-triangle and angle panels showing common cosine values](./visuals/cos_angles.jpeg)
