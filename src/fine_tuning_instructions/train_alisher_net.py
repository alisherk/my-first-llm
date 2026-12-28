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
from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.pretraining.training_code.utils import save_weights
from src.training.train_utils import train_model

WEIGHTS_DIR = Path(__file__).resolve().parent
SOURCE_WEIGHTS = (
    WEIGHTS_DIR.parent
    / "pretraining"
    / "training_code"
    / "alisher_net_phase_nine_weights.pth"
)
OUTPUT_WEIGHTS = WEIGHTS_DIR / "alisher_net_sft_weights.pth"

BATCH_SIZE = 2
NUM_EPOCHS = 2
INITIAL_LR = 0.000001
PEAK_LR = 0.00001
WEIGHT_DECAY = 0.1
EVAL_FREQ = 20
EVAL_ITER = 5


def main() -> None:
    if OUTPUT_WEIGHTS.exists():
        raise FileExistsError(f"SFT output already exists: {OUTPUT_WEIGHTS}")

    tokenizer = tiktoken.get_encoding("gpt2")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LLM(MODEL_CONFIG).to(device)
    model.load_state_dict(
        torch.load(SOURCE_WEIGHTS, map_location=device, weights_only=True),
        strict=True,
    )

    collate_batch = partial(
        collate,
        allow_max_length=MODEL_CONFIG["context_length"],
        mask_instructions=True,
    )
    train_loader = DataLoader(
        InstructionDataset(train_data, tokenizer),
        batch_size=BATCH_SIZE,
        collate_fn=collate_batch,
        shuffle=True,
        drop_last=False,
    )
    validation_loader = DataLoader(
        InstructionDataset(val_data, tokenizer),
        batch_size=BATCH_SIZE,
        collate_fn=collate_batch,
        shuffle=False,
        drop_last=False,
    )

    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = total_steps // 10
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY
    )

    prompt, _ = format_as_alpaca(val_data[0])
    prompt += "\n\n### Output:\n"
    print(
        f"Starting supervised fine-tuning from {SOURCE_WEIGHTS} on {device}; "
        f"{len(train_data)} train and {len(val_data)} validation examples, "
        f"{total_steps} steps."
    )

    train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS,
        eval_freq=EVAL_FREQ,
        eval_iter=EVAL_ITER,
        start_context=prompt,
        tokenizer=tokenizer,
        initial_lr=INITIAL_LR,
        peak_lr=PEAK_LR,
        warmup_steps=warmup_steps,
        sample_eos_id=tokenizer.eot_token,
    )

    save_weights(model, OUTPUT_WEIGHTS, overwrite=False)
    print(f"Saved SFT weights to {OUTPUT_WEIGHTS}")


if __name__ == "__main__":
    main()
