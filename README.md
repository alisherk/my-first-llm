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

## WikiText for additional pretraining

[WikiText](https://huggingface.co/datasets/Salesforce/wikitext) contains
Wikipedia articles for language modeling. The small `wikitext-2-raw-v1`
configuration has about 11 MB of training text and separate validation and
test splits. The larger `wikitext-103-raw-v1` has about 541 MB of training
text. Both are already processed, though some formatting artifacts remain.
Review the dataset card's licensing terms before redistributing it.

From the project root, download the splits into the Git-ignored WikiText data
directory. This uses `datasets` temporarily without adding it to the project
dependencies:

```sh
uv run --with datasets python - <<'PY'
from pathlib import Path

from datasets import load_dataset

configuration = "wikitext-2-raw-v1"  # Use "wikitext-103-raw-v1" for the larger set.
output = Path("src/pretraining/wikitext/data") / configuration
output.mkdir(parents=True, exist_ok=True)
paths = {split: output / f"{split}.txt" for split in ("train", "validation", "test")}
if any(path.exists() for path in paths.values()):
    raise FileExistsError(f"WikiText split files already exist in {output}")

dataset = load_dataset("Salesforce/wikitext", configuration, streaming=True)
for split, path in paths.items():
    with path.open("x", encoding="utf-8") as file:
        for index, row in enumerate(dataset[split]):
            if index:
                file.write("\n")
            file.write(row["text"])
    print(f"Saved {split} to {path}")
PY
```

The two configurations have identical validation and test files, and their
training data overlaps substantially. A check also found exact long-line
matches between WikiText-103 training and both held-out splits, so those splits
are not completely independent of training. Use an additional independent
evaluation set when assessing generalization.

To create cleaned copies without changing the original files, run:

```sh
uv run python -m src.pretraining.wikitext.prepare --dataset wikitext-2
uv run python -m src.pretraining.wikitext.prepare --dataset wikitext-103
```

Each command writes a separate `wikitext-2-clean-v1` or
`wikitext-103-clean-v1` directory alongside the raw dataset. The default,
when `--dataset` is omitted, is WikiText-2. Cleanup streams the files,
preserves heading text, removes balanced heading markers, reduces consecutive
blank lines, and normalizes WikiText punctuation artifacts. It refuses to
overwrite an existing cleaned directory. The test split is cleaned in the
same way but is not used for training or validation.

The existing Gutenberg loader only looks for `PG*_text.txt` and splits each
book itself, so it will not automatically train on these files. Instead,
construct loaders from WikiText's existing splits in a training script:

```python
from pathlib import Path

from src.model.config import MODEL_CONFIG
from src.training.data_loader import create_dataloader_v1

data_dir = Path("src/pretraining/wikitext/data/wikitext-2-clean-v1")
context_length = MODEL_CONFIG["context_length"]
training_loader = create_dataloader_v1(
    (data_dir / "train.txt").read_text(encoding="utf-8"),
    batch_size=2, max_length=context_length, stride=context_length,
    shuffle=True, drop_last=True,
)
validation_loader = create_dataloader_v1(
    (data_dir / "validation.txt").read_text(encoding="utf-8"),
    batch_size=2, max_length=context_length, stride=context_length,
    shuffle=False, drop_last=False,
)
```

Pass these loaders to `train_model`, initializing the model from the desired
pretrained weights. Keep `test.txt` out of training and model selection for a
final evaluation. If mixing in Gutenberg replay, use only its original
training portions, and evaluate on the archived book validation sets too.
The loader above materializes all sequences in memory. The phase-six script
instead streams WikiText-103 in chunks, shuffling within a bounded buffer.

The full phase-six run can be started or resumed from the project root:

```sh
uv run python -m src.pretraining.training_code.pretrain_next_phase
```

It starts from phase-five weights and covers all full-length WikiText-103
training windows. The final window overlaps the preceding window when needed
to include the end of the file. Gutenberg supplies approximately 30% of
training sequences; its training windows are reshuffled and reused when
exhausted. The script first scans WikiText to count the windows, so startup
takes time. It samples WikiText validation, does not use the test split, and
does not automatically evaluate archived books.

The full run writes separate `alisher_net_phase_six_full_*` weights and
checkpoints. Checkpoints include the optimizer, step, and random states. A
restart re-scans the file and skips completed batches before resuming; it
refuses to resume if the data or training settings have changed. Checkpoints
are saved at step 100 and then every 500 steps.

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
