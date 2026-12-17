from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.pretraining.training_code.utils import (
    create_subset_loaders,
    create_validation_eval_loader,
    save_weights,
)
from src.training.train_utils import train_model

TEXT_DIR = Path(__file__).resolve().parent.parent / "gutenberg" / "data" / "text"
WEIGHTS_DIR = Path(__file__).resolve().parent
OUTPUT_WEIGHTS = WEIGHTS_DIR / "alisher_net_model_weights.pth"
CHECKPOINT_WEIGHTS = WEIGHTS_DIR / "alisher_net_checkpoint.pth"
CHECKPOINT_FREQ = 500
BATCH_SIZE = 2
MAX_LENGTH = MODEL_CONFIG["context_length"]
EVAL_FREQ = 100
EVAL_ITER = 5

tokenizer = tiktoken.get_encoding("gpt2")


def main() -> None:
    if OUTPUT_WEIGHTS.exists():
        raise FileExistsError(f"Phase-one output already exists: {OUTPUT_WEIGHTS}")

    training_loader, validation_loader = create_subset_loaders(
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        batch_size=BATCH_SIZE,
        text_dir=TEXT_DIR,
    )
    validation_eval_loader = create_validation_eval_loader(
        validation_loader, batch_size=BATCH_SIZE, sample_size=BATCH_SIZE * EVAL_ITER
    )
    print(
        f"Training: {len(training_loader.dataset)} sequences, {len(training_loader)} batches"
    )
    print(
        f"Validation: {len(validation_loader.dataset)} sequences, {len(validation_loader)} batches"
    )
    print(f"Validation sample: {len(validation_eval_loader.dataset)} sequences")
    training_tokens = len(training_loader) * BATCH_SIZE * MAX_LENGTH
    print(f"Training input tokens per epoch: {training_tokens:,}")

    model = LLM(MODEL_CONFIG)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    if CHECKPOINT_WEIGHTS.exists():
        print(f"Found checkpoint: {CHECKPOINT_WEIGHTS}")
        model.load_state_dict(
            torch.load(CHECKPOINT_WEIGHTS, map_location=device, weights_only=True)
        )
        print("Restarting training and the learning-rate schedule with a fresh optimizer.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.1)

    def save_checkpoint(completed_steps: int) -> None:
        if completed_steps % CHECKPOINT_FREQ == 0:
            save_weights(model, CHECKPOINT_WEIGHTS)
            print(f"Saved checkpoint after {completed_steps} steps to {CHECKPOINT_WEIGHTS}")

    num_epochs = 4
    total_steps = len(training_loader) * num_epochs
    initial_lr = 0.0001
    peak_lr = 0.0003
    warmup_steps = int(0.2 * total_steps)  # 20% warmup steps

    train_model(
        model=model,
        train_loader=training_loader,
        validation_loader=validation_eval_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=EVAL_FREQ,
        eval_iter=EVAL_ITER,
        start_context="Every journey begins with one",
        tokenizer=tokenizer,
        initial_lr=initial_lr,
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        step_callback=save_checkpoint,
    )

    save_weights(model, OUTPUT_WEIGHTS, overwrite=False)
    print(f"Saved phase-one weights to {OUTPUT_WEIGHTS}")


if __name__ == "__main__":
    main()
