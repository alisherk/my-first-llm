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

train_loader = create_dataloader_v1(
    raw_text[:split_idx],
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader_v1(
    raw_text[split_idx:],
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

"""
Implementing a learning rate warmup can stabilize the training for complex models such as LLM. 
In learning rate warmup, we gradually increase the learning rate from a very low value (initial_lr) to a user-specified maximum (peak_lr)

Learning rate warmup stabilizes early training by starting with small weight updates while the model's weights and optimizer statistics are still randomly initialized, then ramping up to a higher learning rate once gradients become more reliable.

The key here at global_step = 0, model's weights are random and AdamW has no history of past gradients yet. Taking large steps right away can cause big, noisy updates that push weights into bad regions early on.


"""

n_epochs = 15
initial_lr = 0.0001
peak_lr = 0.01 # for best learning rate, it is best to start with 0.0003

total_steps = len(train_loader) * n_epochs # 135
warmup_steps = int(0.2 * total_steps) # 20% warmup = 27

# divides the gap between 0.0001 and 0.01 over the warmup steps.
"""
peak_lr - initial_lr = 0.01 - 0.0001 = 0.0099
lr_increment = 0.0099 / 27 = 0.0003667
global_step = 0: 0.0001 + 0 * 0.0003667 = 0.0001 (starts at initial_lr)

global_step = 1: 0.0001 + 1 * 0.0003667 = 0.0004667

global_step = 2: 0.0001 + 2 * 0.0003667 = 0.0008333

...

global_step = 26: 0.0001 + 26 * 0.0003667 = 0.0096333 (just under 0.01)

Dividing by warmup_steps makes the ramp linear (equal jumps every step)
"""
lr_increment = (peak_lr - initial_lr) / warmup_steps

global_step = -1
track_lrs = []

optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)

for epoch in range(n_epochs):
    for input_batch, target_batch in train_loader:
        optimizer.zero_grad()
        global_step += 1

        """
        Gentle start (global_step < warmup_steps): For the first 27 steps (20% of 135 total steps), lr steps up evenly from 0.0001 by lr_increment each step. Small updates let the model settle smoothly without blowing up early gradients.
        """
        if global_step < warmup_steps:
            lr = initial_lr + global_step * lr_increment
        else:
            # once we are past the warmup steps, we keep the learning rate at the peak value.
            lr = peak_lr
        
        """
        Updates the optimizer every batch: Each step increments global_step, computes lr, and writes param_group["lr"] = lr before running your forward/backward pass and optimizer.step().
        """
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        track_lrs.append(optimizer.param_groups[0]["lr"])

