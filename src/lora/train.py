from functools import partial
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader

from src.fine_tuning_instructions.data_utils import (
    InstructionDataset,
    collate,
    format_as_alpaca,
    train_data,
    val_data,
)
from src.lora.lora import LoRaAdapter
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
batch_size = 4

for param in model.parameters():
    param.requires_grad = False


rank = 16
alpha = 32

for block in model.transformer_blocks:
    attention = block.attention
    """
    For each transformer block, the original attention weights stay frozen.
    The adapters learn rank-8 updates for the query, key, value, and output projections.
    """
    attention.W_query = LoRaAdapter(attention.W_query, rank=rank, alpha=alpha)
    attention.W_key = LoRaAdapter(attention.W_key, rank=rank, alpha=alpha)
    attention.W_value = LoRaAdapter(attention.W_value, rank=rank, alpha=alpha)
    attention.out_proj = LoRaAdapter(attention.out_proj, rank=rank, alpha=alpha)

collate_batch = partial(
    collate,
    device="cpu",
    allow_max_length=model_config["context_length"],
    mask_instructions=True,
)

train_loader = DataLoader(
    InstructionDataset(train_data, tokenizer),
    batch_size=batch_size,
    collate_fn=collate_batch,
    shuffle=True,
    drop_last=True,
    num_workers=0,
)

val_loader = DataLoader(
    InstructionDataset(val_data, tokenizer),
    batch_size=batch_size,
    collate_fn=collate_batch,
    shuffle=False,
    drop_last=False,
    num_workers=0,
)

learning_rate = 0.00005
optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad),
    lr=learning_rate,
)

num_epochs = 8

instruction, _ = format_as_alpaca(val_data[0])
instruction += "\n\n### Output:\n"

train_losses, val_losses, tokens_seen = train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs=num_epochs,
    eval_freq=10,
    eval_iter=5,
    start_context=instruction,
    tokenizer=tokenizer,
    initial_lr=learning_rate,
    peak_lr=learning_rate,
    warmup_steps=0,
    sample_eos_id=tokenizer.eot_token,
)

output_path = Path(__file__).resolve().parent / "lora_all_attention_instruction_model_weights.pth"
torch.save(model.state_dict(), output_path)
