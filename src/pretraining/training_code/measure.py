"""Measure the saved model's loss on the full pretraining validation split."""

import math
from pathlib import Path

import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.pretraining.training_code.pretrain_phase_one import (
    BATCH_SIZE,
    MAX_LENGTH,
    TEXT_DIR,
    tokenizer,
)
from src.pretraining.training_code.utils import create_subset_loaders
from src.training.loss_utils import calculate_data_loader_loss

VALIDATION_TEXT_DIR = TEXT_DIR
WEIGHTS_PATH = Path(__file__).resolve().parent / "alisher_net_model_weights.pth"


def main() -> None:
    training_loader, validation_loader = create_subset_loaders(
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
        batch_size=BATCH_SIZE,
        text_dir=VALIDATION_TEXT_DIR,
    )
    del training_loader

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LLM(MODEL_CONFIG).to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()

    print(
        f"Evaluating {len(validation_loader.dataset):,} validation sequences "
        f"in {len(validation_loader):,} batches on {device}.",
        flush=True,
    )
    print(f"Validation text: {VALIDATION_TEXT_DIR}", flush=True)
    print(f"Model weights: {WEIGHTS_PATH}", flush=True)
    with torch.inference_mode():
        validation_loss = calculate_data_loader_loss(validation_loader, model, device)

    print(f"Average validation loss: {validation_loss:.4f}")
    print(f"Validation perplexity: {math.exp(validation_loss):.2f}")


if __name__ == "__main__":
    main()
