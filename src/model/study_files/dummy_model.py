import tiktoken
import torch
from torch import nn

"""
Overall intution: 

The prompt is converted into points in a learned multidimensional space. Attention allows those points to exchange information. A sequence of learned transformations changes their positions into context-aware representations. The final representation is used to produce a probability distribution over possible next tokens.

During inference, the matrices are fixed learned parameters. The vectors representing the current prompt are temporary activations moving through those transformations.

Each token begins as a point in a high-dimensional space. It has many overlapping connections to patterns, positions, meanings, and other tokens. As the model processes the prompt, those connections change, and the point moves to a new location that represents the token in context.

"""


class DummyTransformerBlock(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class DummyLayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: int | tuple[int, ...] | list[int],
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class DummyGPTModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        # One learned embedding per token ID; GPT-2's vocabulary has 50,257 tokens.
        self.tok_emb: nn.Embedding = nn.Embedding(config["vocab_size"], config["emb_dim"])

        # One learned embedding per position, from 0 to context_length - 1.
        # Position count is independent of vocabulary size.
        self.pos_emb: nn.Embedding = nn.Embedding(config["context_length"], config["emb_dim"])
        self.drop_emb: nn.Dropout = nn.Dropout(config["drop_rate"])
        
        # Use a placeholder for TransformerBlock
        self.trf_blocks: nn.Sequential = nn.Sequential(
            *[DummyTransformerBlock(config) for _ in range(config["n_layers"])])
        
        # Use a placeholder for LayerNorm
        self.final_norm: DummyLayerNorm = DummyLayerNorm(config["emb_dim"])

        # PyTorch stores the weights as [vocab_size, emb_dim] and computes
        # x @ weight.T. This head has no bias.
        self.out_head: nn.Linear = nn.Linear(
            config["emb_dim"], config["vocab_size"], bias=False
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Map token IDs of shape [batch_size, seq_len] to vocabulary logits."""
        _, seq_len = input.shape
        tok_embeds = self.tok_emb(input)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=input.device))
        # For a batch of one four-token sequence with emb_dim=768:
        # tok_embeds is [1, 4, 768] and pos_embeds is [4, 768].
        # Position embeddings broadcast across the batch.
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)

        # Theoretical example: one real GPT-style block with 12 attention heads.
        # GPT-2 tokenizes "your journey starts with one step" into six tokens:
        # ["your", " journey", " starts", " with"].

        # To illustrate x with shape [1, 4, 768], use its first four tokens:
        # ["your", " journey", " starts", " with"].
        
        # 1. Learned projections produce queries (Q), keys (K), and values (V)
        #    from the input. Each is split into 12 heads of 64 dimensions:
        #    Q, K, V: [1, 4, 768] -> [1, 12, 4, 64].

        # 2. Each head compares each position's query with all keys:
        #    Q @ K.transpose(-2, -1) / sqrt(64) -> [1, 12, 4, 4].
        #    A causal mask prevents a position from attending to future tokens.
        #    For example, " starts" can attend to "your", " journey", and
        #    itself, but not " with". Softmax turns the unmasked scores into
        #    attention weights across the allowed positions.

        # 3. Each head uses those weights to combine the value vectors:
        #    [1, 12, 4, 4] @ [1, 12, 4, 64] -> [1, 12, 4, 64].
        #    The 12 outputs are concatenated back to [1, 4, 768], then passed
        #    through a learned output projection.

        # 4. In a GPT-style block, residual connections, layer normalization,
        #    and a position-wise feed-forward network further process the
        #    result. The block still outputs [1, 4, 768], but each position
        #    can now contain information from its own and earlier tokens.
        #    At the last position, the output head can score the next token.
        #    Heads and layers are different: this example describes 12 heads
        #    inside one block; multiple blocks repeat this process.
        x = self.trf_blocks(x)

        # after real transformer blocks, x would contain
        # context-aware representations with shape [1, 4, 768]. A final layer
        # normalization prepares these representations for the output head.
        
        # For each token position independently, LayerNorm:
        # 1. Computes the mean and variance across its 768 features.
        # 2. Normalizes each feature: (feature - mean) / sqrt(variance + eps).
        #    The small eps prevents division by zero.
        # 3. Applies a learned scale and shift to each feature.
        #
        # This keeps the input to the output head on a more consistent scale,
        # helping stabilize training. The learned scale and shift let the
        # model adjust the normalized features; the final values need not
        # have exactly zero mean or unit variance. Normalization preserves the
        # [1, 4, 768] shape and does not mix information between positions.
        # Architectures differ, so a separate final norm is not universal.
        x = self.final_norm(x)
        
        # For each position, the head takes a dot product with each vocabulary
        # token's weight vector, producing [batch_size, seq_len, vocab_size]
        # logits. For emb_dim=768 and vocab_size=50257, this is
        # [1, 4, 768] @ [768, 50257] -> [1, 4, 50257].

        # Softmax over the last dimension would turn the scores at each
        # position into a next-token probability distribution. A higher logit
        # gives a higher probability relative to the other logits; 
        logits = self.out_head(x)
    
        return logits

# Follow one example through tokenization, batching, and the dummy model.
tokenizer = tiktoken.get_encoding("gpt2")
batch = []
text1 = "Every journey starts with one step"

batch.append(torch.tensor(tokenizer.encode(text1)))
batch = torch.stack(batch)
# GPT-2 tokenizes the text into six token IDs:
#   [6109, 7002, 4940, 351, 530, 2239]
# corresponding to:
#   ["Every", " journey", " starts", " with"]
# torch.stack adds a batch dimension, producing a tensor of shape [1, 4].

# Initialize the dummy model with GPT-2-small dimensions and feed it the batch.
# Its placeholder blocks have no parameters, so it is not the 124M-parameter GPT-2.
torch.manual_seed(42)
config = {
    "vocab_size": 50257,
    "emb_dim": 768,
    "context_length": 1024,
    "drop_rate": 0.1,
    "n_layers": 12
}
model = DummyGPTModel(config)
logits = model(batch)
# The resulting logits have shape [1, 4, 50257]:
#   1     = one input sequence
#   4     = one set of scores for each input token position
#   50257 = one score for each token in the GPT-2 vocabulary
#
# For example, logits[0, 1] scores possible tokens after "Every journey",
# while logits[0, -1] scores possible tokens after the complete input. In a
# real causal GPT, each position's scores can depend on that token and its
# preceding context. Here the placeholder blocks do not mix information
# between positions, so the scores are not context-aware.
#
# These 50,257 scores are logits, not embeddings or probabilities. The
# output head projects each 768-dimensional representation to vocabulary
# size. Applying softmax over the last dimension would produce a next-token
# probability distribution for each position, but this model returns logits.
