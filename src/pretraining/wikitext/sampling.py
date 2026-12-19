import random
from collections.abc import Iterator
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import TensorDataset

END_OF_TEXT = "<|endoftext|>"


def stream_tokens(
    path: Path, tokenizer: tiktoken.Encoding, chunk_size: int = 1_000_000
) -> Iterator[list[int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    pending = ""
    has_content = False
    with path.open(encoding="utf-8") as file:
        while chunk := file.read(chunk_size):
            has_content = has_content or bool(chunk.strip())
            pending += chunk
            # A special token split across reads must not be encoded as ordinary text.
            protected = max(
                (
                    size
                    for size in range(1, len(END_OF_TEXT))
                    if pending.endswith(END_OF_TEXT[:size])
                ),
                default=0,
            )
            text = pending[:-protected] if protected else pending
            stable, _ = tokenizer.encode_with_unstable(
                text, allowed_special={END_OF_TEXT}
            )
            stable_bytes = tokenizer.decode_bytes(stable)
            try:
                prefix = stable_bytes.decode("utf-8")
            except UnicodeDecodeError as error:
                if error.end != len(stable_bytes):
                    raise
                # Carry tokens ending inside a UTF-8 character into the next read.
                valid_length = error.start
                while len(stable_bytes) > valid_length:
                    stable_bytes = stable_bytes[
                        :-len(tokenizer.decode_single_token_bytes(stable.pop()))
                    ]
                prefix = stable_bytes.decode("utf-8")

            if not pending.startswith(prefix):
                raise ValueError("Tokenizer returned an invalid stable prefix")
            pending = pending[len(prefix) :]
            if stable:
                yield stable

    if not has_content:
        raise ValueError(f"WikiText training file must not be empty: {path}")
    if pending:
        yield tokenizer.encode(pending, allowed_special={END_OF_TEXT})


def iter_sequences(
    path: Path,
    tokenizer: tiktoken.Encoding,
    max_length: int,
    *,
    chunk_size: int = 1_000_000,
    include_tail: bool = False,
) -> Iterator[list[int]]:
    if max_length <= 0:
        raise ValueError("max_length must be positive")

    remainder: list[int] = []
    last_sequence: list[int] | None = None
    for token_batch in stream_tokens(path, tokenizer, chunk_size):
        tokens = remainder + token_batch
        end = 0
        for start in range(0, len(tokens) - max_length, max_length):
            last_sequence = tokens[start : start + max_length + 1]
            yield last_sequence
            end = start + max_length
        remainder = tokens[end:]
    if include_tail and len(remainder) > 1 and last_sequence is not None:
        yield (last_sequence + remainder[1:])[-(max_length + 1) :]


def scan_sequences(
    path: Path,
    tokenizer: tiktoken.Encoding,
    max_length: int,
    sample_size: int,
    seed: int,
    *,
    chunk_size: int = 1_000_000,
    include_tail: bool = False,
) -> tuple[int, TensorDataset]:
    if max_length <= 0 or sample_size <= 0:
        raise ValueError("max_length and sample_size must be positive")

    rng = random.Random(seed)
    sample: list[torch.Tensor] = []
    seen = 0
    for tokens in iter_sequences(
        path, tokenizer, max_length, chunk_size=chunk_size, include_tail=include_tail
    ):
        seen += 1
        index = seen - 1 if seen <= sample_size else rng.randrange(seen)
        if index < sample_size:
            sequence = torch.tensor(tokens)
            if seen <= sample_size:
                sample.append(sequence)
            else:
                sample[index] = sequence

    if seen < sample_size:
        raise ValueError("Not enough WikiText sequences for the configured trial")

    sequences = torch.stack(sample)
    return seen, TensorDataset(sequences[:, :-1], sequences[:, 1:])


def sample_sequences(
    path: Path,
    tokenizer: tiktoken.Encoding,
    max_length: int,
    sample_size: int,
    seed: int,
    *,
    chunk_size: int = 1_000_000,
) -> TensorDataset:
    _, sample = scan_sequences(
        path, tokenizer, max_length, sample_size, seed, chunk_size=chunk_size
    )
    return sample
