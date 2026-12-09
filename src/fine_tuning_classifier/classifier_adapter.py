from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM

file_name = "gpt2-small-124M.pth"

weights_path = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "llm_weights"
    / file_name
)

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.small),
    "qkv_bias": True,
}

model = LLM(model_config)
checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
key_names = {
    "tok_emb": "token_embedding",
    "pos_emb": "position_embedding",
    "trf_blocks": "transformer_blocks",
    "att": "attention",
    "ff": "feed_forward_network",
}

state_dict = {}
for key, value in checkpoint.items():
    mapped_key = ".".join(key_names.get(part, part) for part in key.split("."))
    if mapped_key in state_dict:
        raise ValueError(f"Duplicate checkpoint key after conversion: {mapped_key}")
    state_dict[mapped_key] = value

model.load_state_dict(state_dict)
model.eval()

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)

tokenizer = tiktoken.get_encoding("gpt2")


class SpamClassifier(torch.nn.Module):
    def __init__(self, backbone: LLM, num_classes: int, pad_token_id: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.pad_token_id = pad_token_id

        self.out_head = torch.nn.Linear(
            backbone.token_embedding.embedding_dim, num_classes
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.backbone(input_ids)
        sequence_lengths = input_ids.ne(self.pad_token_id).sum(
            dim=1
        )  # Sequence lengths: tensor([4], device='mps:0')

        if torch.any(sequence_lengths == 0):
            raise ValueError(
                "Classification inputs must contain at least one non-padding token"
            )

        last_token_indices = sequence_lengths - 1

        batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)
        pooled = hidden_states[batch_indices, last_token_indices]
        return self.out_head(pooled)


for param in model.parameters():
    param.requires_grad = False

num_classes = 2
pad_token_id = tokenizer.eot_token
model.out_head = torch.nn.Identity()
classifier = SpamClassifier(model, num_classes, pad_token_id)
classifier = classifier.to(device)

for param in classifier.backbone.transformer_blocks[-1].parameters():
    param.requires_grad = True
for param in classifier.backbone.final_norm.parameters():
    param.requires_grad = True
