# my-first-llm

Set up the project environment with `uv sync`. This installs the project in
editable mode, so imports from `src` work when running scripts directly:

```sh
uv run python src/transformer_block/feed_forward_network.py
```

You can also run the same file as a module from the project root:

```sh
uv run python -m src.transformer_block.feed_forward_network
```

To train on the processed Gutenberg subset, run from the project root:

```sh
uv run python -m src.pretraining_on_gutenberg.training_on_subset.main
```

The script reads `gutenberg/data/text/`, splits each book 90/10, reports
the number of sequences and batches, and trains the model for two epochs.
