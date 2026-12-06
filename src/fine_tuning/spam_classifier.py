"""
In the following code, we demonstrate how to fine-tune a pre-trained GPT model using the classification fine tuning.
It entails 3 stages:
Stage 1:
Download the dataset
Preprosess the dataset
Create the data loader for training and evaluation

Stage 2:
Initialize the pre-trained GPT model with weights
Modify the model for fine-tuning
Implement evaluation metrics

Stage 3:
Fine-tune the model on the dataset
Evaluate the model's performance
Use the model on new data-set
"""

import torch

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.small),
    "qkv_bias": True,
}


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
        sequence_lengths = input_ids.ne(self.pad_token_id).sum(dim=1)

        if torch.any(sequence_lengths == 0):
            raise ValueError(
                "Classification inputs must contain at least one non-padding token"
            )

        last_token_indices = sequence_lengths - 1
        batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)
        pooled = hidden_states[batch_indices, last_token_indices]
        return self.out_head(pooled)
