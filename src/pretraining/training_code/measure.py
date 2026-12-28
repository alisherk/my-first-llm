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

Phase five greatly improved on raw WikiText validation versus phase four,
but loss rose on all three available Gutenberg sets. The 200-step phase-six
trial improved on cleaned WikiText, with a small increase in Gutenberg loss.
Raw and cleaned WikiText results are not directly comparable. The phase-one
archive was unavailable for phase-five and phase-six evaluation. WikiText
test was not used.

Full phase-six versus phase-seven validation (2026-12-24):

Validation set                  Sequences  Weights            Loss    Perplexity
WikiText-103 cleaned validation       233  Phase six full    4.3002        73.72
WikiText-103 cleaned validation       233  Phase seven       3.9761        53.31
WikiText-103 cleaned validation       233  Phase eight       3.8178        45.50
WikiText-103 cleaned validation       233  Phase nine        3.7992        44.66
Current Gutenberg books               768  Phase six full    3.5344        34.27
Current Gutenberg books               768  Phase seven       3.4670        32.04
Current Gutenberg books               768  Phase eight       3.4313        30.92
Current Gutenberg books               768  Phase nine        3.4397        31.18

These cover all complete 1,024-token non-overlapping input windows in each
validation split, with batch size 2 and token-weighted loss; incomplete tails
are omitted. Gutenberg uses the last 10% of each current book. The full
phase-six weights are distinct from the 200-step trial above. WikiText training
and validation have known overlap; the test split was not used.

Phase eight improved over phase seven on both sets: WikiText loss decreased
by 0.1583 and perplexity decreased by 7.81; Gutenberg loss decreased by
0.0357 and perplexity decreased by 1.12.

Phase nine reduced WikiText loss versus phase eight by 0.0186 (perplexity
decreased by 0.84), while Gutenberg loss increased by 0.0084 (perplexity
increased by 0.26).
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
