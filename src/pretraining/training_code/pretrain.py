from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.data_loader import create_dataloader_v1
from src.training.train_utils import train_model_simple

TEXT_DIR = Path(__file__).resolve().parent.parent / "gutenberg" / "data" / "text"
TRAIN_RATIO = 0.9
BATCH_SIZE = 2
MAX_LENGTH = 256
BOOK_SEPARATOR = "\n<|endoftext|>\n"

tokenizer = tiktoken.get_encoding("gpt2")


def load_text_splits(text_dir: Path = TEXT_DIR) -> tuple[str, str]:
    book_paths = sorted(text_dir.glob("PG*_text.txt"))

    if not book_paths:
        raise FileNotFoundError(f"No processed Gutenberg books found in {text_dir}")

    training_parts = []
    validation_parts = []
    for path in book_paths:
        text = path.read_text(encoding="utf-8")

        if not text.strip():
            raise ValueError(f"Processed book is empty: {path}")

        split_index = int(len(text) * TRAIN_RATIO)
        training_parts.append(text[:split_index])
        validation_parts.append(text[split_index:])

    return BOOK_SEPARATOR.join(training_parts), BOOK_SEPARATOR.join(validation_parts)


def create_subset_loaders(
    tokenizer: tiktoken.Encoding = tokenizer, text_dir: Path = TEXT_DIR
):
    training_text, validation_text = load_text_splits(text_dir)

    for name, text, minimum in (
        ("training", training_text, MAX_LENGTH * BATCH_SIZE + 1),
        ("validation", validation_text, MAX_LENGTH + 1),
    ):
        token_count = len(tokenizer.encode(text, allowed_special={"<|endoftext|>"}))

        if token_count < minimum:
            raise ValueError(
                f"The {name} split has {token_count} tokens; at least {minimum} "
                "are needed. Add more processed books."
            )

    training_loader = create_dataloader_v1(
        training_text,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH,
        stride=MAX_LENGTH,
        shuffle=True,
        drop_last=True,
    )

    validation_loader = create_dataloader_v1(
        validation_text,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH,
        stride=MAX_LENGTH,
        shuffle=False,
        drop_last=False,
    )

    return training_loader, validation_loader


def count_tokens_in_full_batches(
    num_batches: int, batch_size: int, sequence_length: int
) -> int:
    return num_batches * batch_size * sequence_length


if __name__ == "__main__":
    training_loader, validation_loader = create_subset_loaders()
    print(
        f"Training: {len(training_loader.dataset)} sequences, {len(training_loader)} batches"
    )
    print(
        f"Validation: {len(validation_loader.dataset)} sequences, {len(validation_loader)} batches"
    )
    training_tokens = count_tokens_in_full_batches(
        len(training_loader), BATCH_SIZE, MAX_LENGTH
    )
    print(f"Training input tokens per epoch: {training_tokens:,}")

    torch.manual_seed(42)
    model = LLM(MODEL_CONFIG)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.1)

    num_epochs = 4
    total_steps = len(training_loader) * num_epochs
    initial_lr = 0.0001
    peak_lr = 0.0003
    warmup_steps = int(0.2 * total_steps) # 20% warmup steps

    """
    Training: 8129 sequences, 4064 batches
    Validation: 916 sequences, 458 batches

    One epoch processes 4064 training batches, with one forward pass and one backward pass per batch.
    
    each batch has:
    inputs:  [2, 256]
    targets: [2, 256]
    """

    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=training_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=5,
        eval_iter=5,
        start_context="Every journey begins with one",
        tokenizer=tokenizer,
        initial_lr=initial_lr,
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
    )

    data_file_path = Path(__file__).resolve().parent / "alisher_net_model_weights.pth"

    torch.save(model.state_dict(), data_file_path)
