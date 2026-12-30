# The Big Ideas of Calculus

Calculus studies two related kinds of quantities:

- **Derivatives** measure how quickly a quantity changes.
- **Integrals** measure accumulation, such as area under a curve or total change.

These operations are closely connected: differentiation reverses integration, and integration reverses differentiation, under appropriate conditions. This relationship is described by the **Fundamental Theorem of Calculus**.

![Derivative versus integral](./visuals/derivative-vs-integral.png)

## Derivatives

A derivative is the limit of an average rate of change as the change in the input approaches zero:

$$
\frac{df}{dx}
=
\lim_{\Delta x \to 0}\frac{\Delta f}{\Delta x}
=
\lim_{\Delta x \to 0}
\frac{f(x+\Delta x)-f(x)}{\Delta x}.
$$

Geometrically, $\frac{df}{dx}$ is the slope of the tangent line to $f(x)$ at $x$. The derivative can represent velocity from position, acceleration from velocity, or the change in one quantity with respect to another.

### Differential notation

For a small change $\Delta x$, we write:

$$
\Delta f \approx \frac{df}{dx}\Delta x.
$$

In differential notation, this is commonly shortened to:

$$
df=f'(x)\,dx.
$$

Here, $dx$ represents a small change in $x$, and $df$ represents the corresponding approximate change in $f$.

## Integrals

An integral accumulates many small quantities. A definite integral

$$
\int_a^b f(x)\,dx
$$

can represent the signed area under $f(x)$ from $x=a$ to $x=b$. The $dx$ indicates that $x$ is the variable being summed, while $f(x)\,dx$ represents the area of a thin rectangular strip.

If $A(x)$ is the accumulated area from a fixed starting point $a$ to $x$, then:

$$
A(x)=\int_a^x f(t)\,dt.
$$

Here we use $t$ inside the integral so that the variable of accumulation is not confused with the upper endpoint $x$.

## Derivatives and integrals are related

Suppose $f(x)=x^2$. Define an area function:

$$
A(x)=\int_a^x t^2\,dt.
$$

If $x$ increases by a small amount $\Delta x$, the new strip has area approximately:

$$
\Delta A \approx x^2\Delta x.
$$

Dividing by $\Delta x$ gives:

$$
\frac{\Delta A}{\Delta x}\approx x^2.
$$

Taking the limit as $\Delta x$ approaches zero gives:

$$
\frac{dA}{dx}=x^2.
$$

Thus, differentiation undoes the area accumulation: the derivative of the area function is the original function being integrated.

### Example

At $x=3$, let $x$ increase by $\Delta x=0.1$. A small change in accumulated area is approximately:

$$
\Delta A\approx x^2\Delta x=3^2(0.1)=0.9.
$$

Therefore:

$$
\frac{\Delta A}{\Delta x}\approx\frac{0.9}{0.1}=9,
$$

which is consistent with $A'(3)=3^2=9$. Because $\Delta x$ is not zero, $0.9$ is an approximation rather than the exact area of the added strip.

## Derivatives with respect to other variables

The derivative operator tells us which variable is changing:

$$
\frac{d}{dx}
$$

means "differentiate with respect to $x$."

Likewise,

$$
\frac{d}{d\theta}
$$

means "differentiate with respect to the angle $\theta$." It measures how a function changes as $\theta$ changes.

For example:

$$
\frac{d}{d\theta}\sin(\theta)=\cos(\theta).
$$

The notation $\frac{dy}{dx}$ is a derivative of the variable $y$ with respect to $x$, whereas $\frac{d}{dx}$ is an operator that can be applied to an expression.
