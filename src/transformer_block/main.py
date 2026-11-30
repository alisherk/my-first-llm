import torch
from torch import nn

from src.attention.main import MultiHeadAttention
from src.transformer_block.feed_forward_network.main import FeedForwardNetwork
from src.transformer_block.layer_normalization.main import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self,config: dict):
        super().__init__()

        self.attention = MultiHeadAttention(
            d_in=config["emb_dim"],
            d_out=config["emb_dim"],
            context_length=config["context_length"],
            num_heads=config["n_heads"], 
            dropout=config["drop_rate"],
            qkv_bias=config["qkv_bias"])
        
        self.feed_forward_network = FeedForwardNetwork(config)
        self.norm1 = LayerNorm(config["emb_dim"])
        self.norm2 = LayerNorm(config["emb_dim"])
        self.dropout = nn.Dropout(config["drop_rate"])

    def forward(self, x: torch.Tensor):
        residual_connection = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.dropout(x)
        x = x + residual_connection

        residual_connection = x
        x = self.norm2(x)
        x = self.feed_forward_network(x)
        x = self.dropout(x)
        x = x + residual_connection

        return x
