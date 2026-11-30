import torch
from torch import nn

from src.transformer_block.layer_normalization.main import LayerNorm
from src.transformer_block.main import TransformerBlock


class GPTModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(config["vocab_size"], config["emb_dim"])
        self.position_embedding = nn.Embedding(config["context_length"], config["emb_dim"])
        self.dropout = nn.Dropout(config["drop_rate"])

        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config["n_layers"])]
        )
        self.final_norm = LayerNorm(config["emb_dim"])
        self.out_head = nn.Linear(config["emb_dim"], config["vocab_size"], bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, number_of_tokens = x.shape
        token_embeddings = self.token_embedding(x)

        position_embeddings = self.position_embedding(torch.arange(number_of_tokens, device=x.device))

        x = token_embeddings + position_embeddings
        x = self.dropout(x)
        x = self.transformer_blocks(x)
        x = self.final_norm(x)

        return self.out_head(x)
  