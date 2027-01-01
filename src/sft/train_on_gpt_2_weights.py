import json
from functools import partial
from pathlib import Path

import tiktoken
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM
from src.pretraining.training_code.utils import save_weights
from src.sft.sft_train import (
    TRAIN_DATA,
    VALIDATION_DATA,
    ConversationTurnDataset,
    collate_conversations,
    validation_metrics,
)
from src.training.train_utils import train_model

SFT_DIR = Path(__file__).resolve().parent
SOURCE_WEIGHTS = SFT_DIR.parent / "model" / "llm_weights" / "gpt2-medium-355M.pth"
OUTPUT_WEIGHTS = SFT_DIR / "gpt2_medium_daily_dialog_weights.pth"
METRICS_PATH = OUTPUT_WEIGHTS.with_suffix(".metrics.json")

TRAIN_CONVERSATIONS = 3000
VALIDATION_CONVERSATIONS = 100
BATCH_SIZE = 1
MAX_LENGTH = 512
NUM_EPOCHS = 2
INITIAL_LR = 0.000001
PEAK_LR = 0.00001
SEED = 42

if OUTPUT_WEIGHTS.exists():
    raise FileExistsError(f"Output already exists: {OUTPUT_WEIGHTS}")

torch.manual_seed(SEED)
tokenizer = tiktoken.get_encoding("gpt2")

data = load_dataset(
    "parquet",
    data_files={"train": str(TRAIN_DATA), "validation": str(VALIDATION_DATA)},
)
train_rows = data["train"].shuffle(seed=SEED).select(range(TRAIN_CONVERSATIONS))
validation_rows = data["validation"].select(range(VALIDATION_CONVERSATIONS))

collate_batch = partial(collate_conversations, max_length=MAX_LENGTH)
train_loader = DataLoader(
    ConversationTurnDataset(train_rows, tokenizer, MAX_LENGTH),
    batch_size=BATCH_SIZE,
    collate_fn=collate_batch,
    shuffle=True,
)
validation_loader = DataLoader(
    ConversationTurnDataset(validation_rows, tokenizer, MAX_LENGTH),
    batch_size=BATCH_SIZE,
    collate_fn=collate_batch,
)

model_config = {**MODEL_CONFIG, **vars(model_configs.medium)}

# The GPT-2 weights use different layer names than our model
key_names = {
    "tok_emb": "token_embedding",
    "pos_emb": "position_embedding",
    "trf_blocks": "transformer_blocks",
    "att": "attention",
    "ff": "feed_forward_network",
}
checkpoint = torch.load(SOURCE_WEIGHTS, map_location="cpu", weights_only=True)
model = LLM(model_config)
model.load_state_dict(
    {
        ".".join(key_names.get(part, part) for part in key.split(".")): value
        for key, value in checkpoint.items()
    }
)
del checkpoint

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

before = validation_metrics(model, validation_loader, device)
print(f"Before training: {before}")

total_steps = len(train_loader) * NUM_EPOCHS
print(f"Total training batches: {total_steps}")

train_model(
    model=model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    optimizer=torch.optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=0.1),
    device=device,
    num_epochs=NUM_EPOCHS,
    eval_freq=100,
    eval_iter=10,
    start_context="### User:\nHello! How are you today?\n### Assistant:\n",
    tokenizer=tokenizer,
    initial_lr=INITIAL_LR,
    peak_lr=PEAK_LR,
    warmup_steps=total_steps // 10,
    sample_eos_id=tokenizer.eot_token,
)
save_weights(model, OUTPUT_WEIGHTS, overwrite=False)

after = validation_metrics(model, validation_loader, device)
print(f"After training: {after}")
METRICS_PATH.write_text(json.dumps({"before": before, "after": after}, indent=2))
