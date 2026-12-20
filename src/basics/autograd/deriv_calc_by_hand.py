
"""
Notation: dL/dx represents the derivative of L with respect to x.
This leibniz notation for a derivative — read as "how much does L change when x changes by a tiny amount?"

Numerator (L) — the thing being affected (the loss)
Denominator (w) — the thing being nudged (a weight)
d — "a tiny change in..."

So dL/dx = 6.0

6.0 means: if you increase x by 1, the loss increases by 6.
"""


def visualize(v, dot):
    print(f'  {dot} [label="{v.label}|data {v.data:.4f}|grad {v.grad:.4f}"];')

    for child in v._prev:
        print(f"  {child.label} -> {dot};")

    for child in v._prev:
        visualize(child, child.label)


class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        return Value(self.data * other.data, (self, other), "*")


a = Value(data=2.0, label="a")

# dL/da: e = a * b  →  de/da = b = -3.0  (the other factor in the product)
#  chain:  dL/da = dL/de * de/da = -2.0 * -3.0 = 6.0
# Intuition: The chain rule is just: if a moves e, and e moves L, then a moves L by the product of both effects.
a.grad = 6.0

b = Value(data=-3.0, label="b")
# dL/db: e = a * b  →  de/db = a = 2.0   (the other factor in the product)
# chain:  dL/db = dL/de * de/db = -2.0 * 2.0 = -4.0]
# Intuition: if b moves e, and e moves L, then b moves L by the product of both effects. So in a product e = a * b, each factor contributes to the gradient of the other. so here we simply take a's value of 2.0 and multiply by gradient of e (dL/de = -2.0) to get dL/db = -4.0.

b.grad = -4.0

c = Value(data=10.0, label="c")
# dL/dc: d = e + c  →  dd/dc = 1.0  (addition: passes gradient through unchanged)
#         chain:  dL/dc = dL/dd * dd/dc = -2.0 * 1.0 = -2.0
c.grad = -2.0

e = a * b
e.label = "e"
# dL/de: d = e + c  →  dd/de = 1.0  (addition passes gradient through unchanged)
#         chain:  dL/de = dL/dd * dd/de = -2.0 * 1.0 = -2.0
e.grad = -2.0

d = e + c
d.label = "d"
# dL/dd: L = d * f  →  dL/dd = f = -2.0  (multiplication: each input gets the other input's value as its local gradient)
d.grad = -2.0


f = Value(data=-2.0, label="f")
f.grad = 4.0 # dL/df: L = d * f  →  dL/df = d = 4.0  (multiplication: each input gets the other input's value as its local gradient)

L = d * f
L.label = "L"
L.grad = 1.0 # dL/dL = 1.0 always — a variable's sensitivity to itself is 1 (the starting point of backprop)


"""
FORWARD PASS ──────────────────────────────────────────────────────────────────▶

  ┌─────────────────┐
  │ a  data= 2.0    ├── de/da = b = -3.0 ──┐
  │    grad= 6.0    │                       │
  └─────────────────┘                      [×]──▶  ┌─────────────────┐
                                            │      │ e  data= -6.0   │
  ┌─────────────────┐                       │      │    grad= -2.0   │
  │ b  data= -3.0   ├── de/db = a =  2.0 ──┘       └────────┬────────┘
  │    grad= -4.0   │                                       │ dd/de = 1.0
  └─────────────────┘                                       │
                                                           [+]──▶  ┌─────────────────┐
  ┌─────────────────┐                                       │      │ d  data=  4.0   │
  │ c  data= 10.0   ├── dd/dc = 1.0 ───────────────────────-┘      │    grad= -2.0   │
  │    grad= -2.0   │                                              └────────┬────────┘
  └─────────────────┘                                                       │ dL/dd = f = -2.0
                                                                            │
  ┌─────────────────┐                                                      [x]──▶  ┌─────────────────┐
  │ f  data= -2.0   ├── dL/df = d =  4.0 ────────────────────────────────── ┘      │ L  data= -8.0   │
  │    grad=  4.0   │                                                              │    grad=  1.0   │
  └─────────────────┘                                                              └─────────────────┘

BACKWARD PASS ◀────────────────────────────────────────────────────────────────

  L.grad = 1.0 ← seed (dL/dL = 1 always)
  f.grad = dL/df = d          =  4.0
  d.grad = dL/dd = f          = -2.0
  e.grad = d.grad × dd/de     = -2.0 × 1.0  = -2.0
  c.grad = d.grad × dd/dc     = -2.0 × 1.0  = -2.0
  a.grad = e.grad × de/da     = -2.0 × -3.0 =  6.0  ✓
  b.grad = e.grad × de/db     = -2.0 ×  2.0 = -4.0  ✓

"""