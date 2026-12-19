import random
from collections.abc import Iterator
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import Dataset, IterableDataset

from src.pretraining.wikitext.sampling import iter_sequences


class WikiTextReplayDataset(IterableDataset):
    def __init__(
        self,
        path: Path,
        tokenizer: tiktoken.Encoding,
        max_length: int,
        wiki_count: int,
        replay_dataset: Dataset,
        replay_count: int,
        seed: int,
        shuffle_buffer: int = 512,
    ):
        if wiki_count <= 0 or replay_count < 0 or shuffle_buffer <= 0:
            raise ValueError("Invalid training dataset size")
        if replay_count and not len(replay_dataset):
            raise ValueError("Gutenberg replay dataset is empty")
        self.path = path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.wiki_count = wiki_count
        self.replay_dataset = replay_dataset
        self.replay_count = replay_count
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer

    def __len__(self) -> int:
        return self.wiki_count + self.replay_count

    def _wiki_sequences(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        rng = random.Random(self.seed)
        buffer: list[torch.Tensor] = []
        for tokens in iter_sequences(
            self.path, self.tokenizer, self.max_length, include_tail=True
        ):
            sequence = torch.tensor(tokens)
            if len(buffer) < self.shuffle_buffer:
                buffer.append(sequence)
            else:
                index = rng.randrange(len(buffer))
                selected = buffer[index]
                buffer[index] = sequence
                yield selected[:-1], selected[1:]
        while buffer:
            index = rng.randrange(len(buffer))
            selected = buffer[index]
            buffer[index] = buffer[-1]
            buffer.pop()
            yield selected[:-1], selected[1:]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        wiki = iter(self._wiki_sequences())
        mix_rng = random.Random(self.seed + 1)
        replay_rng = random.Random(self.seed + 2)
        replay_indices: list[int] = []
        wiki_left = self.wiki_count
        replay_left = self.replay_count

        while wiki_left or replay_left:
            if mix_rng.randrange(wiki_left + replay_left) < wiki_left:
                try:
                    yield next(wiki)
                except StopIteration as error:
                    raise ValueError("WikiText changed after it was scanned") from error
                wiki_left -= 1
            else:
                if not replay_indices:
                    replay_indices = list(range(len(self.replay_dataset)))
                    replay_rng.shuffle(replay_indices)
                yield self.replay_dataset[replay_indices.pop()]
                replay_left -= 1
        if next(wiki, None) is not None:
            raise ValueError("WikiText changed after it was scanned")
