import tiktoken
import torch
from torch import nn


class DummyTransformerBlock(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        # A simple placeholder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # This block does nothing and just returns its input.
        return x


class DummyLayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: int | tuple[int, ...] | list[int],
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        # The parameters here are just to mimic the LayerNorm interface.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # This layer does nothing and just returns its input.
        return x


class DummyGPTModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        # we set it to vocab size 50257 to match all tokens available in the GPT-2 tokenizer
        self.tok_emb: nn.Embedding = nn.Embedding(config["vocab_size"], config["emb_dim"])

        # we set to to 1024 becuse these representation positions of tokens from 0, 1, .. it does not need to be set to vocab size of the model
        self.pos_emb: nn.Embedding = nn.Embedding(config["context_length"], config["emb_dim"])
        self.drop_emb: nn.Dropout = nn.Dropout(config["drop_rate"])
        
        # Use a placeholder for TransformerBlock
        self.trf_blocks: nn.Sequential = nn.Sequential(
            *[DummyTransformerBlock(config) for _ in range(config["n_layers"])])
        
        # Use a placeholder for LayerNorm
        self.final_norm: DummyLayerNorm = DummyLayerNorm(config["emb_dim"])

        # But PyTorch stores nn.Linear’s weight matrix as [out_features, in_features], so self.out_head.weight is actually [50257, 768]. The layer transposes it for the multiplication: x @ self.out_head.weight.T
        self.out_head: nn.Linear = nn.Linear(
            config["emb_dim"], config["vocab_size"], bias=False
        )

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        """
        tok_embeds shape: torch.Size([1, 4, 768])
        pos_embeds shape: torch.Size([4, 768])
        """
        x = tok_embeds + pos_embeds
        """x shape after adding embeddings: torch.Size([1, 4, 768])"""
        x = self.drop_emb(x)

        """
        x shape after transformer blocks: torch.Size([1, 4, 768])
        After passing through the transformer blocks (with the causal mask applied), the rows represent:

            Row 0: The embedding for "Your", which has remained unchanged because it had no context to attend to.

            Row 1: A new, context-aware embedding for "journey". This vector is a combination of the original embedding for "journey" AND information pulled from "Your".

            Row 2: A new, context-aware embedding for "moves". This vector combines the original embedding for "moves" AND information pulled from "Your" and "journey".

            Row 3: A new, context-aware embedding for "you". This vector combines the original embedding for "you" AND information pulled from "Your", "journey", and "moves".
        """
        x = self.trf_blocks(x)

        """
            This is a specific component that turns normalised context-aware-vector from attention blocks into logits for the vocabulary.
            The input `x` has shape [batch_size, seq_len, emb_dim], and the output `logits` has shape [batch_size, seq_len, vocab_size].

            Example:
            When you call out_head(x), PyTorch executes x @ out_head.weight.T (transposing the weight matrix so rows and columns swap):
                • x shape: (1, 1, 768)
                • out_head.weight.T shape: (768, 50257)
                • Matrix multiplication: (1, 1, 768) @ (768, 50257) → inner dimensions (768 and 768) match!
                • Resulting output shape: (1, 1, 50257)
                
            so our row on the left with 768 numbers is multiplied by 50257 columns containing 768 numbers each, producing a single logit resulting in a column of 50257 logits for that token.

            Each of the 50,257 columns in this layer acts like a template vector for a specific word in the vocabulary. Taking the dot product compares your sentence's current context vector against every single word in the dictionary—the closer the match, the higher the raw score (logit).

            Positive values obtained via dot-product operation indicate a strong match between the context vector and the corresponding vocabulary word, while negative values indicate a weaker match.

            Later we we apply softmax to these logits to convert them into probabilities for each word in the vocabulary.

            If Row 0 represents the state at token "a", softmax(..., dim=-1) takes all 50,257 raw scores in Row 0, converts each one into a number between 0 and 1, and guarantees that all 50,257 probabilities in Row 0 add up to 1.0.
            """
        x = self.final_norm(x)
        
        logits = self.out_head(x)  #logits shape: torch.Size([2, 4, 50257])
    
        return logits

# Lets consider high level overview of how data flows in and out of a model like GPT 
tokenizer = tiktoken.get_encoding("gpt2")
batch = []
text1 = "Every effort moves you"
text2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(text1)))
batch.append(torch.tensor(tokenizer.encode(text2)))
batch = torch.stack(batch)
"""
output: 
tensor([[6109, 3626, 6100,  345],
        [6109, 1110, 6622,  257]])
"""

# Now initialize a new 124-millioan parameter DummyGPTModel instance and feed the batch through it.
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
"""
logits shape torch.Size([2, 4, 50257])
tensor([[[ 0.1597,  0.1958, -0.1044,  ...,  0.0555,  0.4726, -0.5874],
         [-0.7750,  0.5466, -1.2552,  ..., -0.2906,  0.1688,  0.4970],
         [-0.9552, -1.1343,  0.4898,  ..., -0.0489, -0.2273,  0.1706],
         [ 1.3697, -0.8169, -0.2184,  ...,  0.9854,  0.4593,  0.6592]],

        [[ 0.8104, -0.2729, -0.0559,  ...,  0.3231,  0.6338, -1.0197],
         [-0.5044,  0.9103, -1.0994,  ..., -0.4777,  0.5505, -0.5228],
         [-0.5149,  0.4777,  1.1838,  ..., -1.0277, -0.6529, -0.0847],
         [ 0.9222,  0.3893, -0.4700,  ...,  0.3818,  0.5648,  1.9670]]],
       grad_fn=<UnsafeViewBackward0>)

the output indicates has 2 rows corresponding to the 2 text samples. Each
text sample consists of 4 tokens, and each token is represented by a vector of size 50257 corresponding to the vocabulary size.

The embedding has 50257 dimensions because each of these dimensions refers to a unique token in the vocabulary.

Why every token gets 50257 dimensions?
The final linear layer (nn.Linear(768, 50257, bias=False)) projects each token's meaning against all 50,257 possible words in GPT-2's vocabulary.
Each row of 50,257 numbers is a scoreboard of raw unnormalized scores (logits) for what word comes next.

Logits are raw, unnormalized dot-product scores that indicate how well each token in the vocabulary matches the current context. These are inputs to the softmax function to convert them into probabilities over the vocabulary.
"""