import argparse
import math
from functools import partial
from pathlib import Path

import tiktoken
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from src.fine_tuning_instructions.train_on_smoltalk import (
    DATASET_ID,
    MAX_LENGTH,
    OUTPUT_WEIGHTS,
    SEED,
    SHUFFLE_BUFFER,
    SOURCE_WEIGHTS,
    VALIDATION_DATA_SET_SIZE,
    ConversationTurnDataset,
    collate_conversations,
    take_rows,
)
from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.loss_utils import calculate_data_loader_loss

# Phase-two SFT validation: loss 3.7718, perplexity 43.46.
# Phase-three SFT validation: loss = 3.6068, perplexity = 36.85
# Re-evaluate both models when comparing with the updated truncation policy.


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare base and SFT models on Smol-SmolTalk validation."
    )
    parser.add_argument(
        "--validation-conversations", type=int, default=VALIDATION_DATA_SET_SIZE
    )
    parser.add_argument("--shuffle-buffer", type=int, default=SHUFFLE_BUFFER)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument(
        "--base-weights",
        type=Path,
        default=SOURCE_WEIGHTS,
        help="Path to the starting model weights",
    )
    parser.add_argument(
        "--sft-weights",
        type=Path,
        default=OUTPUT_WEIGHTS,
        help="Path to the fine-tuned model weights",
    )
    args = parser.parse_args()

    if args.validation_conversations <= 0 or args.shuffle_buffer <= 0:
        parser.error("validation conversations and shuffle buffer must be positive")
    if not 8 <= args.max_length <= MODEL_CONFIG["context_length"]:
        parser.error(f"--max-length must be between 8 and {MODEL_CONFIG['context_length']}")
    for path in (args.base_weights, args.sft_weights):
        if not path.is_file():
            raise FileNotFoundError(f"Model weights not found: {path}")

    tokenizer = tiktoken.get_encoding("gpt2")
    stream = load_dataset(DATASET_ID, split="train", streaming=True)
    stream = iter(stream.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer))
    rows = take_rows(stream, args.validation_conversations)
    dataset = ConversationTurnDataset(rows, tokenizer, args.max_length)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=partial(collate_conversations, max_length=args.max_length),
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LLM(MODEL_CONFIG).to(device)
    model.eval()
    print(
        f"Validation: {len(rows)} conversations, {len(dataset)} assistant turns, "
        f"{dataset.truncated_responses} truncated replies; {device}.",
        flush=True,
    )
    print("Loss includes assistant replies and end-of-text for complete replies.", flush=True)

    for label, path in (("Base", args.base_weights), ("SFT", args.sft_weights)):
        print(f"Evaluating {label} weights: {path}", flush=True)
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        with torch.inference_mode():
            loss = calculate_data_loader_loss(loader, model, device)
        print(f"{label}: loss = {loss:.4f}, perplexity = {math.exp(loss):.2f}", flush=True)


if __name__ == "__main__":
    main()
