What is Cosine Similarity?

Cosine similarity is a measure of similarity between two non-zero vectors in an inner product space. It is defined as the cosine of the angle between the vectors, which gives a value between -1 and 1.

Mathematically, for two vectors A and B, cosine similarity is given by:

`cosine_similarity(A, B) = (A · B) / (||A|| * ||B||)`

Where:
- `A · B` is the dot product of vectors A and B.
- `||A||` and `||B||` are the magnitudes (lengths) of vectors A and B, respectively.

Example:
vector A = [1, 2, 3]
vector B = [4, 5, 6]

`cosine_similarity(A, B) = (A · B) / (||A|| * ||B||)`

`A · B = (1*4) + (2*5) + (3*6) = 32`
`||A|| = √(1^2 + 2^2 + 3^2) = √14`
`||B|| = √(4^2 + 5^2 + 6^2) = √77`

`cosine_similarity(A, B) = 32 / (√14 * √77) ≈ 0.974`

Or using geometric interpretation:
Using our earlier example where |A| = 2, |B| = 5, and cos(30°) = 0.866 

`cosine_similarity(A, B) = ||A|| * ||B|| * cos(30°) / (||A|| * ||B||) = 0.866`

Conclusion: it is fair to conclude that cosine similarity is cos(theta) itself. It measures an angle against a flat left-to-right x-axis