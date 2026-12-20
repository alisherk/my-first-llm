a = 2.0
b = -3.0
e = a * b = -6.0

- Local derivative of a: ∂e/∂a = b = -3.0  (holding b fixed)
- Local derivative of b: ∂e/∂b = a =  2.0  (holding a fixed)

Upstream/downstream gradient: dL/de = -2.0

Chain rule:
- dL/da = (dL/de) * (∂e/∂a) = (-2.0) * (-3.0) =  6.0
- dL/db = (dL/de) * (∂e/∂b) = (-2.0) * ( 2.0) = -4.0

## Conclusion (at this operating point, holding other inputs fixed):
- L changes at a rate of +6.0 units of L per unit of a
- L changes at a rate of -4.0 units of L per unit of b

![How a affects L](how_a_affects_L.jpeg)


