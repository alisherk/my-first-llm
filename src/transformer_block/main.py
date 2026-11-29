import torch
from torch import nn

from src.attention.main import MultiHeadAttention
from src.transformer_block.feed_forward_network.main import FeedForwardNetwork
from src.transformer_block.layer_normalization.main import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self,config: dict):
        super().__init__()

        self.att = MultiHeadAttention(
            d_in=config["emb_dim"],
            d_out=config["emb_dim"],
            context_length=config["context_length"],
            num_heads=config["n_heads"], 
            dropout=config["drop_rate"],
            qkv_bias=config["qkv_bias"])
        
        self.ff = FeedForwardNetwork(config)
        self.norm1 = LayerNorm(config["emb_dim"])
        self.norm2 = LayerNorm(config["emb_dim"])
        self.drop_shortcut = nn.Dropout(config["drop_rate"])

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
