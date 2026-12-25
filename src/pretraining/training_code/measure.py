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
┌──────────────────────────┬─────────────┬─────────┬────────────┐
│ Validation set           │ Weights     │ Loss    │ Perplexity │
├──────────────────────────┼─────────────┼─────────┼────────────┤
│ Archived phase-two books │ Phase one   │  4.6076 │ 100.24     │
│ Archived phase-two books │ Phase two   │  4.1774 │ 65.20      │
│ Archived phase-two books │ Phase three │  4.2581 │ 70.68      │
│ Archived phase-two books │ Phase four  │  4.2680 │ 71.38      │
│ Archived phase-two books │ Phase five  │  4.3750 │ 79.44      │
│ Archived phase-two books │ Phase six   │  4.3955 │ 81.09      │
│ Archived phase-one books │ Phase one   │  3.9457 │ 51.71      │
│ Archived phase-one books │ Phase two   │  3.8899 │ 48.91      │
│ Archived phase-one books │ Phase three │  3.8995 │ 49.38      │
│ Archived phase-one books │ Phase four  │  3.9226 │ 50.53      │
│ Phase-three mixed books  │ Phase two   │  4.0658 │ 58.31      │
│ Phase-three mixed books  │ Phase three │  3.8211 │ 45.65      │
│ Phase-three mixed books  │ Phase four  │  3.8377 │ 46.42      │
│ Phase-three mixed books  │ Phase five  │  3.8906 │ 48.94      │
│ Phase-three mixed books  │ Phase six   │  3.9076 │ 49.78      │
│ Phase-four mixed books   │ Phase three │  3.8352 │ 46.30      │
│ Phase-four mixed books   │ Phase four  │  3.6266 │ 37.59      │
│ Phase-four mixed books   │ Phase five  │  3.6895 │ 40.03      │
│ Phase-four mixed books   │ Phase six   │  3.7046 │ 40.63      │
│ WikiText-2 raw           │ Phase four  │ 11.2034 │ 73376.27   │
│ WikiText-2 raw           │ Phase five  │  5.3417 │ 208.87     │
│ WikiText-2 cleaned       │ Phase four  │ 10.0827 │ 23924.78   │
│ WikiText-2 cleaned       │ Phase five  │  6.1180 │ 453.95     │
│ WikiText-2 cleaned       │ Phase six   │  5.6635 │ 288.17     │
└──────────────────────────┴─────────────┴─────────┴────────────┘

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
Current Gutenberg books               768  Phase six full    3.5344        34.27
Current Gutenberg books               768  Phase seven       3.4670        32.04

These cover all complete 1,024-token non-overlapping input windows in each
validation split, with batch size 2 and token-weighted loss; incomplete tails
are omitted. Gutenberg uses the last 10% of each current book. The full
phase-six weights are distinct from the 200-step trial above. WikiText training
and validation have known overlap; the test split was not used.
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
