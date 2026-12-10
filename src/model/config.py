MODEL_CONFIG = {
    "vocab_size": 50257,    # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768,         # Embedding dimension
    "n_heads": 12,          # Number of attention heads
    "n_layers": 12,         # Number of layers,
    "drop_rate": 0.1,       # Dropout rate
    "qkv_bias": True       # Query-Key-Value bias
}


class ModelConfig:
    def __init__(self, emb_dim, n_layers, n_heads):
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.n_heads = n_heads


# Predefined model configurations for different sizes
class ModelConfigs:
    small = ModelConfig(768, 12, 12)
    medium = ModelConfig(1024, 24, 16)
    large = ModelConfig(1280, 36, 20)
    xl = ModelConfig(1600, 48, 25)


model_configs = ModelConfigs()
