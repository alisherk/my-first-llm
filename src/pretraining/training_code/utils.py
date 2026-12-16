import os
import tempfile
from pathlib import Path

import tiktoken
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.training.data_loader import create_dataloader_v1


def load_text_splits(text_dir: Path) -> tuple[str, str]:
    TRAIN_RATIO = 0.9
    BOOK_SEPARATOR = "\n<|endoftext|>\n"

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
    tokenizer: tiktoken.Encoding, max_length: int, batch_size: int, text_dir: Path
):
    training_text, validation_text = load_text_splits(text_dir)

    for name, text, minimum in (
        ("training", training_text, max_length * batch_size + 1),
        ("validation", validation_text, max_length + 1),
    ):
        token_count = len(tokenizer.encode(text, allowed_special={"<|endoftext|>"}))

        if token_count < minimum:
            raise ValueError(
                f"The {name} split has {token_count} tokens; at least {minimum} "
                "are needed. Add more processed books."
            )

    training_loader = create_dataloader_v1(
        training_text,
        batch_size=batch_size,
        max_length=max_length,
        stride=max_length,
        shuffle=True,
        drop_last=True,
    )

    validation_loader = create_dataloader_v1(
        validation_text,
        batch_size=batch_size,
        max_length=max_length,
        stride=max_length,
        shuffle=False,
        drop_last=False,
    )

    return training_loader, validation_loader


def create_validation_eval_loader(
    validation_loader: DataLoader, batch_size: int, eval_iter: int
) -> DataLoader:
    dataset = validation_loader.dataset
    sample_count = min(len(dataset), batch_size * eval_iter)
    indices = [
        (2 * index + 1) * len(dataset) // (2 * sample_count)
        for index in range(sample_count)
    ]
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)


def save_weights(model: nn.Module, path: Path, *, overwrite: bool = True) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            torch.save(model.state_dict(), file)
        if overwrite:
            temporary_path.replace(path)
        else:
            os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
