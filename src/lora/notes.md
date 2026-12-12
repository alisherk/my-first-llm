# LoRA fine-tuning

This directory is a hands-on path for learning Low-Rank Adaptation (LoRA) and
then applying it to this project's GPT-2-style model. The first lesson is a
small, standalone LoRA-wrapped linear layer; it does not change the existing
fine-tuning examples.

## Learning path

1. **The idea:** understand why a low-rank weight update can use far fewer
   trainable parameters than updating a whole pretrained model.
2. **The layer:** read `lora.py` and wrap a regular `torch.nn.Linear`.
3. **The model:** adapt selected projections in
   `src/attention/main.py` (`W_query`, `W_key`, `W_value`, and `out_proj`).
4. **The experiment:** train only the adapters on a task, compare against
   full fine-tuning, and evaluate both models.
5. **The trade-offs:** explore rank, alpha, dropout, adapter saving/merging,
   and quantized fine-tuning (QLoRA).

## Lesson 1: a small trainable update

Suppose a pretrained linear layer has weight matrix `W`. Full fine-tuning
updates all of `W`. LoRA freezes `W` and learns an update:

```text
W' = W + (alpha / rank) * B @ A
```

For an input width `in_features` and output width `out_features`, `A` has
shape `(rank, in_features)` and `B` has shape `(out_features, rank)`. The
update is still a full-sized matrix when applied, but it is represented by
only `rank * (in_features + out_features)` trainable values instead of
`in_features * out_features`.

The implementation initializes `A` normally and `B` to zero. Therefore the
wrapped layer initially produces exactly the same output as the pretrained
layer. The base layer is frozen; only `A` and `B` learn. A dropout layer can
regularize the adapter input during training.

Try the layer from the project root:

```python
import torch
from torch import nn

from src.lora_fine_tuning.lora import LoRALinear

base = nn.Linear(8, 4)
layer = LoRALinear(base, rank=2, alpha=4)
x = torch.randn(3, 8)
y = layer(x)

print(y.shape)  # torch.Size([3, 4])
print([name for name, p in layer.named_parameters() if p.requires_grad])
# ['lora_A.weight', 'lora_B.weight']
```

Run the focused checks with:

```sh
uv run python -m unittest discover -s src/lora_fine_tuning -p 'test_*.py'
```

Next, trace how the attention projections in this repository are created and
decide which of them to adapt. LoRA is a parameter-efficient fine-tuning
method, not a way to make every training setup automatically faster or better:
the choice of target layers, rank, data, and evaluation still matters.
