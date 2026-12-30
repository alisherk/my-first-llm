import math
from functools import partial

import tiktoken
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from src.fine_tuning_instructions.sft_train import (
    MAX_LENGTH,
    OUTPUT_WEIGHTS,
    SOURCE_WEIGHTS,
    VALIDATION_DATA,
    VALIDATION_DATA_SET_SIZE,
    ConversationTurnDataset,
    collate_conversations,
)
from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.loss_utils import calculate_data_loader_loss


def main() -> None:
    if VALIDATION_DATA_SET_SIZE <= 0:
        raise ValueError("Validation conversation count must be positive")
    if not 8 <= MAX_LENGTH <= MODEL_CONFIG["context_length"]:
        raise ValueError(
            f"MAX_LENGTH must be between 8 and {MODEL_CONFIG['context_length']}"
        )
    for path in (SOURCE_WEIGHTS, OUTPUT_WEIGHTS):
        if not path.is_file():
            raise FileNotFoundError(f"Model weights not found: {path}")
    if not VALIDATION_DATA.is_file():
        raise FileNotFoundError(f"DailyDialog dataset not found: {VALIDATION_DATA}")

    tokenizer = tiktoken.get_encoding("gpt2")
    data = load_dataset(
        "parquet", data_files={"validation": str(VALIDATION_DATA)}, split="validation"
    )
    if VALIDATION_DATA_SET_SIZE > len(data):
        raise ValueError(
            f"Validation conversation count exceeds available rows: {len(data)}"
        )
    rows = data.select(range(VALIDATION_DATA_SET_SIZE))
    dataset = ConversationTurnDataset(rows, tokenizer, MAX_LENGTH)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=partial(collate_conversations, max_length=MAX_LENGTH),
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LLM(MODEL_CONFIG).to(device)
    model.eval()
    print(
        f"DailyDialog validation: {len(rows)} conversations, {len(dataset)} assistant turns, "
        f"{dataset.truncated_responses} truncated replies; {device}.",
        flush=True,
    )
    print(
        "Loss includes assistant replies and end-of-text for complete replies.",
        flush=True,
    )

    for label, path in (("Base", SOURCE_WEIGHTS), ("SFT", OUTPUT_WEIGHTS)):
        print(f"Evaluating {label} weights: {path}", flush=True)

        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )

        with torch.inference_mode():
            loss = calculate_data_loader_loss(loader, model, device)

        print(
            f"{label}: loss = {loss:.4f}, perplexity = {math.exp(loss):.2f}", flush=True
        )


if __name__ == "__main__":
    main()
