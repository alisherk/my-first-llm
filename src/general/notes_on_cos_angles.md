# Cosine of an angle using Pythagoras' theorem
In a right triangle, the cosine of an angle is the ratio of the length of the adjacent side to the length of the hypotenuse.

cos(theta) = adjacent / hypotenuse

# Quick hand trick for commong Angles 

| Angle | cos(theta) | result |
|-------|------------|--------|
| 0°    | 1          | 1      |
| 30°   | √3 / 2     | 0.866  |
| 45°   | √2 / 2     | 0.707  |
| 60°   | 1 / 2      | 0.5    |
| 90°   | 0          | 0      |


The square root shows in the result because of the Pythagorean a^2 + b^2 = c^2 when finding the exact side lengths of right triangles. 

Why cos(45) = √2 / 2

Consider a right triangle with both legs equal (an isosceles right triangle). Let each leg have length 1. The hypotenuse is:

`hypotenuse = √(1^2 + 1^2) = √2`

The cosine of the 45° angle is:

`cos(45°) = adjacent / hypotenuse = 1 / √2 = √2 / 2` or 0.707

Why cos(60) = 1 / 2

Consider a right triangle with one angle of 60° and the other of 30° (a 30-60-90 triangle). Let the side opposite the 30° angle have length 1. The hypotenuse is:

`hypotenuse = 2 * 1 = 2`

The side adjacent to the 60° angle is the side opposite the 30° angle, which has length 1. The cosine of the 60° angle is:

`cos(60°) = adjacent / hypotenuse = 1 / 2` or 0.5
Why the opposite at 60° is square root of 3 over 2

Consider the same 30-60-90 triangle as above. The side opposite the 60° angle is the side adjacent to the 30° angle. Using the Pythagorean theorem:

`opposite = √(hypotenuse^2 - adjacent^2) = √(2^2 - 1^2) = √3`

The length of the hypotenuse is 2, so the sine of the 60° angle is:

`sin(60°) = opposite / hypotenuse = √3 / 2` or 0.866

For a visual check, see cos_angles.png
