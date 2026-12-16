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
uv run python -m src.pretraining.training_code.pretrain_phase_one
```

The script reads `gutenberg/data/text/`, splits each book 90/10, reports
the number of sequences and batches, and trains the model. See the
[Gutenberg README](src/pretraining/gutenberg/README.md#download-a-bounded-subset)
for downloading books by ID and choosing a subset size.

To fine-tune GPT-2 medium on instructions, first download the pretrained weights
with `uv run python -m src.model.llm_weights.load_gpt_weights`, then run:

```sh
uv run python -m src.fine_tuning_instructions.train
uv run python -m src.fine_tuning_instructions.inference
```

Training computes loss on responses and saves
`src/fine_tuning_instructions/instruction_model_weights.pth`, which inference loads.

[Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
is a synthetic conversation dataset adapted for models under 1 billion
parameters. It could be used for future chat fine-tuning of alisher_net; it is
not yet integrated into this project.
