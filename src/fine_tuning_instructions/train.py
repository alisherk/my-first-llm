import time
from functools import partial
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader

from src.fine_tuning_instructions.prep_data import train_data, val_data
from src.fine_tuning_instructions.prep_data2 import (
    InstructionDataset,
    collate,
    format_as_alpaca,
)
from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM
from src.training.train_utils import train_model

tokenizer = tiktoken.get_encoding("gpt2")

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.medium),
    "qkv_bias": True,
}


weights_path = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "llm_weights"
    / "gpt2-medium-355M.pth"
)

model = LLM(model_config)
checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
key_names = {
    "tok_emb": "token_embedding",
    "pos_emb": "position_embedding",
    "trf_blocks": "transformer_blocks",
    "att": "attention",
    "ff": "feed_forward_network",
}
state_dict = {
    ".".join(key_names.get(part, part) for part in key.split(".")): value
    for key, value in checkpoint.items()
}
model.load_state_dict(state_dict, strict=True)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)

collate_batch = partial(collate, device=device, allow_max_length=model_config["context_length"])
train_loader = DataLoader(
    InstructionDataset(train_data, tokenizer),
    batch_size=8,
    collate_fn=collate_batch,
    shuffle=True,
    drop_last=True,
    num_workers=0,
)
val_loader = DataLoader(
    InstructionDataset(val_data, tokenizer),
    batch_size=8,
    collate_fn=collate_batch,
    shuffle=False,
    drop_last=False,
    num_workers=0,
)

start_time = time.time()
torch.manual_seed(123)

learning_rate = 0.00005
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)

num_epochs = 2

instruction, _ = format_as_alpaca(val_data[0])

train_losses, val_losses, tokens_seen = train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs=num_epochs,
    eval_freq=5,
    eval_iter=5,
    start_context=instruction,
    tokenizer=tokenizer,
    initial_lr=learning_rate,
    peak_lr=learning_rate,
    warmup_steps=0,
)

output_path = Path(__file__).resolve().parent / "instruction_model_weights.pth"
torch.save(model.state_dict(), output_path)

end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print(f"Training completed in {execution_time_minutes:.2f} minutes.")
print(f"Saved fine-tuned model to {output_path}")
