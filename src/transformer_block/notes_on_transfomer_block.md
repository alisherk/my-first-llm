    def forward(self, x: torch.Tensor):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x


1. Normalize (self.norm1(x)): Centers each token's embedding vector to mean 0 and variance 1 so the inputs entering attention are stable.

2. Multi-Head Attention (self.att(x)): Lets each token gather context from earlier words while masking out subsequent (future) tokens.
`Key: Every single matrix multiplication, causal mask, and attention head exists for one ultimate purpose: turning static, isolated word embeddings into rich, context-aware representations so that by the time a token reaches the top of the model, it carries everything it needs to accurately predict the next token.`

3. Dropout (self.drop_shortcut(x)): Randomly zeros out a percentage of outputs during training so the network doesn't rely too heavily on any single path.

4. First Residual Connection (x = x + shortcut): Adds the original untouched token vector right back onto the attention output so the token keeps its core identity and gradients have a clear highway.

5. Normalize Again (self.norm2(x)): Stabilizes the combined vector before sending it into the next sub-layer.

6. Feed-Forward Network (self.ff(x)): Expands each token 4× wider, applies GELU to activate non-linear hinges, and sums those curves back down into emb_dim.
`Key: It is where the majority of factual knowledge is stored (about two-thirds of a Transformer block's parameters), though every layer with weights learns together.

Creating "Working Space": After Attention blends context from earlier words into a token's 768-dimensional vector, everything is packed tightly together. Expanding it 4× wider (768 → 3,072 dimensions) gives the model breathing room to untangle and separate complex combinations of features.

Non-Linear Feature Detection (GELU): In that wider 3,072-dimensional space, each neuron acts like a specialized pattern detector (for example, detecting "this token is a city name in a historical context")`

7. Dropout & Second Residual Connection (x = x + shortcut): Applies dropout and adds the pre-FFN vector straight back in, producing the finished block output (shape: [batch_size, num_tokens, emb_dim]).
