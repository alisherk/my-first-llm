"""
Another popular technique for training complex deep neural networks is cosine decay, which also adjusts the learning rate across training epochs
In cosine decay, the learning rate follows a cosine curve, decreasing from its initial value to near zero following a half-cosine cycle

This gradual reduction is designed to slow the pace of learning as the model begins to improve its weights; it reduces the risk of overshooting minima as the training progresses, which is crucial for stabilizing the training process.

Cosine decay formula:
lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + cos(pi * progress))

1. Why (Pi)? In math.cos(...), Python expects the angle in radians, not degrees or percentages. A full circle is 2pi radians (360 degrees). A half-circle (from peak to trough) is pi radians (180 degrees).

pi / 6  # 30 degrees in radians
pi / 4  # 45 degrees in radians
pi / 3  # 60 degrees in radians
pi / 2  # 90 degrees in radians
pi      # 180 degrees in radians
2 * pi  # 360 degrees in radians

As progress goes from 0 to 1, cos(theta) smoothly moves from its maximum value (cos(0) = 1) to its minimum value (cos(pi) = -1), creating the characteristic half-cosine decay curve for the learning rate.

progress = 0 cos(0) = +1(top of the wave)
progress = 0.25 cos(pi/4) ≈ +0.707
progress = 0.5 cos(pi/2) = 0 (zero crossing / inflection point)
progress = 0.75 cos(3*pi/4) ≈ -0.707
progress = 1 cos(pi) = -1 (bottom of the wave)

Notice that cos(pi * progress) goes from +1 to -1, which is a span of 2 units (1 - (-1) = 2).
Because cosine wave is smooth everywhere, multiplying it by cos(pi * progress) gives you a curve with no sharp corners or sudden jumps — its slope changes continuously from start to finish.

![Cosine decay](cosine_decay.jpeg)

"""

import math
from pathlib import Path

import torch

from src.model.main import LLM
from src.training.data_loader import create_dataloader_v1

GPT_CONFIG_124M = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 256,  # Shortened context length (orig: 1024)
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": False,  # Query-key-value bias
}

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


torch.manual_seed(123)
model = LLM(GPT_CONFIG_124M)
model.to(device)
model.eval()

file_path = Path(__file__).with_name("the-verdict.txt")

with open(file_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

train_ratio = 0.90
split_idx = int(train_ratio * len(raw_text))
train_text = raw_text[:split_idx]
val_text = raw_text[split_idx:]

train_loader = create_dataloader_v1(
    raw_text[:split_idx],
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0,
)

val_loader = create_dataloader_v1(
    raw_text[split_idx:],
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0,
)


initial_lr = 0.001
peak_lr = 0.01
warmup_steps = 1000
total_training_steps = 10000

min_lr = 0.1 * initial_lr
track_lrs = []

lr_increment = (peak_lr - initial_lr) / warmup_steps
global_step = -1
optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)

n_epochs = total_training_steps // len(train_loader)
for epoch in range(n_epochs):
    for input_batch, target_batch in train_loader:
        optimizer.zero_grad()
        global_step += 1

        # Adjust the learning rate based on the current phase (warmup or cosine annealing)
        if global_step < warmup_steps:
            # Linear warmup
            lr = initial_lr + global_step * lr_increment
        else:
            # Cosine annealing after warmup
            progress = (global_step - warmup_steps) / (
                total_training_steps - warmup_steps
            )
            lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

        # Apply the calculated learning rate to the optimizer
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        track_lrs.append(optimizer.param_groups[0]["lr"])
