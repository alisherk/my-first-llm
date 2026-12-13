# How to Understand Limits

A limit describes the value a function approaches as the input gets closer to some value.

We use limits because ordinary algebra cannot always describe an exact moment of change or evaluate a fraction when both parts become zero.

## Everyday example: speed

Average speed is easy to calculate:

$$
\text{average speed}=\frac{\text{distance}}{\text{time}}
$$

For example, travelling 100 km in 2 hours gives an average speed of 50 km/h.

An exact speed at one instant is more difficult. At a single instant, no time passes and no distance is travelled, so directly using the formula gives:

$$
\frac{0}{0}
$$

Instead, measure the distance travelled over shorter and shorter intervals around that instant. As the interval becomes very small, the average speed approaches the exact speed shown by the speedometer.

## Why limits matter

Limits connect ordinary algebra with calculus:

- **Slopes:** Algebra finds the slope between two points. Limits slide the points closer together until the slope describes a curve at one point.
- **Instantaneous change:** Derivatives use limits to measure how quickly a quantity changes at a specific instant.
- **Long-term behaviour:** Limits can describe what happens as a quantity grows very large or approaches a boundary.
- **Small changes:** Integrals use limits to add infinitely many small areas or quantities together.

## Function values and limits

The limit and the function value are separate ideas.

For example, consider:

$$
f(x)=\frac{x^2-1}{x-1}
$$

The function value at $x=1$ is undefined because it would require division by zero:

$$
f(1)=\frac{1-1}{1-1}=\frac{0}{0}
$$

However, the expression approaches 2 when $x$ approaches 1. We write:

$$
\lim_{x\to1}\frac{x^2-1}{x-1}=2
$$

This means $f(x)$ gets arbitrarily close to 2 as $x$ gets arbitrarily close to 1, without requiring $x$ to equal 1.

There are two important cases:

- **No hole:** If $f(c)$ is defined, the limit and function value are usually the same.
- **Hole:** If $f(c)$ is undefined, the limit can still describe the height that is missing from the graph.

Think of a bridge with one missing plank. The missing plank is like $f(c)$: it does not exist at that point. The limit is the expected height of that missing plank.

## Computing limits

### Factoring

In the example above, factor and simplify:

$$
\frac{x^2-1}{x-1}
=\frac{(x-1)(x+1)}{x-1}
=x+1
$$

The original expression is undefined at $x=1$, but it behaves like $x+1$ everywhere else. Therefore:

$$
\lim_{x\to1}(x+1)=2
$$

### L'Hopital's Rule

L'Hopital's Rule can be used when direct substitution produces an indeterminate form such as $\frac{0}{0}$ or $\frac{\infty}{\infty}$.

For:

$$
\lim_{x\to1}\frac{x^2-1}{x-1}
$$

both the numerator and denominator become zero at $x=1$. Differentiate them separately:

$$
\lim_{x\to1}\frac{2x}{1}=2
$$

The numerator is differentiated as $2x$, and the denominator is differentiated as $1$. The limit is therefore 2.