import math
from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.pretraining.training_code.utils import create_subset_loaders
from src.training.loss_utils import calculate_data_loader_loss

PHASE_ONE_DIR = (
    Path(__file__).resolve().parent.parent
    / "gutenberg"
    / "data"
    / "archive"
    / "phase_one"
    / "text"
)
PHASE_TWO_DIR = Path(__file__).resolve().parent.parent / "gutenberg" / "data" / "text"


PHASE_ONE_WEIGHTS_PATH = (
    Path(__file__).resolve().parent / "alisher_net_phase_one_weights.pth"
)
PHASE_TWO_WEIGHTS_PATH = (
    Path(__file__).resolve().parent / "alisher_net_phase_two_weights.pth"
)

PHASE_THREE_WEIGHTS_PATH = (
    Path(__file__).resolve().parent / "alisher_net_phase_three_weights.pth"
)

BATCH_SIZE = 2
tokenizer = tiktoken.get_encoding("gpt2")

"""
Evaluation so far: 
┌──────────────────────────┬─────────────┬────────┬────────────┐
│ Validation books         │ Weights     │ Loss   │ Perplexity │
├──────────────────────────┼─────────────┼────────┼────────────┤
│ Archived phase-two books │ Phase one   │ 4.6076 │ 100.24     │
│ Archived phase-two books │ Phase two   │ 4.1774 │ 65.20      │
│ Archived phase-two books │ Phase three │ 4.2581 │ 70.68      │
│ Archived phase-two books │ Phase four  │ 4.2680 │ 71.38      │
│ Archived phase-one books │ Phase one   │ 3.9457 │ 51.71      │
│ Archived phase-one books │ Phase two   │ 3.8899 │ 48.91      │
│ Archived phase-one books │ Phase three │ 3.8995 │ 49.38      │
│ Archived phase-one books │ Phase four  │ 3.9226 │ 50.53      │
│ Phase-three mixed books  │ Phase two   │ 4.0658 │ 58.31      │
│ Phase-three mixed books  │ Phase three │ 3.8211 │ 45.65      │
│ Phase-three mixed books  │ Phase four  │ 3.8377 │ 46.42      │
│ Phase-four mixed books   │ Phase three │ 3.8352 │ 46.30      │
│ Phase-four mixed books   │ Phase four  │ 3.6266 │ 37.59      │
└──────────────────────────┴─────────────┴────────┴────────────┘

Phase four improved on its mixed validation set versus phase three,
while loss increased slightly on each of the three archived sets.
"""


def main() -> None:
    training_loader, validation_loader = create_subset_loaders(
        tokenizer=tokenizer,
        max_length=MODEL_CONFIG["context_length"],
        batch_size=BATCH_SIZE,
        text_dir=PHASE_ONE_DIR,
    )
    del training_loader

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LLM(MODEL_CONFIG).to(device)
    model.load_state_dict(
        torch.load(PHASE_TWO_WEIGHTS_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    print(
        f"Evaluating {len(validation_loader.dataset):,} validation sequences "
        f"in {len(validation_loader):,} batches on {device}.",
        flush=True,
    )
    print(f"Validation text: {PHASE_ONE_DIR}", flush=True)
    print(f"Model weights: {PHASE_TWO_WEIGHTS_PATH}", flush=True)
    with torch.inference_mode():
        validation_loss = calculate_data_loader_loss(validation_loader, model, device)

    print(f"Average validation loss: {validation_loss:.4f}")
    print(f"Validation perplexity: {math.exp(validation_loss):.2f}")


if __name__ == "__main__":
    main()
