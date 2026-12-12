import torch
from torch import nn


class LoRaAdapter(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,  # we can drop the rank of the adapter to 4 dimensions
        alpha: float,  # alpha is a fixed hyperparameter controlling that sets how strongly the low-rank update is scaled
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad = False

        self.lora_A = nn.Linear(
            base_layer.in_features, rank, bias=False
        )  # Compress inputs to rank dimensions.

        self.lora_B = nn.Linear(
            rank, base_layer.out_features, bias=False
        )  # Expand the update back to output dimensions.

        self.lora_A.to(
            device=base_layer.weight.device, dtype=base_layer.weight.dtype
        )  # Match the base layer's device and dtype.

        self.lora_B.to(
            device=base_layer.weight.device, dtype=base_layer.weight.dtype
        )  # Match the base layer's device and dtype.

        nn.init.zeros_(self.lora_B.weight)

        self.dropout = nn.Dropout(dropout)
        self.scaling = alpha / rank

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(inputs)
        adapter_output = self.lora_B(self.lora_A(self.dropout(inputs)))
        # base_out are original outputs from the frozen base layer + the low-rank update from LoRA
        return base_output + self.scaling * adapter_output
