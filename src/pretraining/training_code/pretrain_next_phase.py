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

tokenizer = tiktoken.get_encoding("gpt2")
WEIGHTS_DIR = Path(__file__).resolve().parent
SOURCE_WEIGHTS = WEIGHTS_DIR / "alisher_net_phase_three_weights.pth"
OUTPUT_WEIGHTS = WEIGHTS_DIR / "alisher_net_phase_four_weights.pth"
CHECKPOINT_WEIGHTS = WEIGHTS_DIR / "alisher_net_phase_four_checkpoint.pth"
TEXT_DIR = WEIGHTS_DIR.parent / "gutenberg" / "data" / "text"
NUM_EPOCHS = 3
BATCH_SIZE = 2
INITIAL_LR = 0.000003
PEAK_LR = 0.00003
EVAL_FREQ = 100
EVAL_ITER = 10
CHECKPOINT_FREQ = 1000


def main() -> None:
    if OUTPUT_WEIGHTS.exists():
        raise FileExistsError(f"Phase-four output already exists: {OUTPUT_WEIGHTS}")
    
    resuming = CHECKPOINT_WEIGHTS.exists()
    source_weights = CHECKPOINT_WEIGHTS if resuming else SOURCE_WEIGHTS
    
    if resuming:
        print(f"Found checkpoint: {CHECKPOINT_WEIGHTS}")
        print("Restarting the epoch and learning-rate schedule with a fresh optimizer.")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LLM(MODEL_CONFIG).to(device)
    model.load_state_dict(
        torch.load(source_weights, map_location=device, weights_only=True)
    )

    training_loader, validation_loader = create_subset_loaders(
        tokenizer=tokenizer,
        max_length=MODEL_CONFIG["context_length"],
        batch_size=BATCH_SIZE,
        text_dir=TEXT_DIR,
    )
    validation_eval_loader = create_validation_eval_loader(
        validation_loader, batch_size=BATCH_SIZE, sample_size=BATCH_SIZE * EVAL_ITER
    )
    print(f"Loaded weights from {source_weights}")
    print(
        f"Training: {len(training_loader.dataset)} sequences, "
        f"{len(training_loader)} batches"
    )
    print(
        f"Validation: {len(validation_eval_loader.dataset)} sampled sequences "
        f"from {len(validation_loader.dataset)}"
    )

    total_steps = len(training_loader) * NUM_EPOCHS
    warmup_steps = total_steps // 5
    print(f"Warmup: {warmup_steps} of {total_steps} steps ({INITIAL_LR} to {PEAK_LR})")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=INITIAL_LR, weight_decay=0.1
    )

    def save_checkpoint(completed_steps: int) -> None:
        if completed_steps % CHECKPOINT_FREQ == 0:
            save_weights(model, CHECKPOINT_WEIGHTS)
            print(f"Saved checkpoint after {completed_steps} steps to {CHECKPOINT_WEIGHTS}")

    train_model(
        model=model,
        train_loader=training_loader,
        validation_loader=validation_eval_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS,
        eval_freq=EVAL_FREQ,
        eval_iter=EVAL_ITER,
        start_context="To be or not to be",
        tokenizer=tokenizer,
        initial_lr=INITIAL_LR,
        peak_lr=PEAK_LR,
        warmup_steps=warmup_steps,
        step_callback=save_checkpoint,
    )

    save_weights(model, OUTPUT_WEIGHTS, overwrite=False)
    print(f"Saved phase-four weights to {OUTPUT_WEIGHTS}")


if __name__ == "__main__":
    main()
