1. Normalize (self.norm1(x)): Centers each token's embedding vector to mean 0 and variance 1 so the inputs entering attention are stable.

2. Multi-Head Attention (self.att(x)): Lets each token gather context from earlier words while masking out subsequent (future) tokens (small wording fix: preceding tokens are the past words you can see; subsequent tokens are the future words you mask out!).

3. Dropout (self.drop_shortcut(x)): Randomly zeros out a percentage of outputs during training so the network doesn't rely too heavily on any single path.

4. First Residual Connection (x = x + shortcut): Adds the original untouched token vector right back onto the attention output so the token keeps its core identity and gradients have a clear highway.

5. Normalize Again (self.norm2(x)): Stabilizes the combined vector before sending it into the next sub-layer.

6. Feed-Forward Network (self.ff(x)): Expands each token 4× wider, applies GELU to activate non-linear hinges, and sums those curves back down into emb_dim.

7. Dropout & Second Residual Connection (x = x + shortcut): Applies dropout and adds the pre-FFN vector straight back in, producing the finished block output (shape: [batch_size, num_tokens, emb_dim]).
