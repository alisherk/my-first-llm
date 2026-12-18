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
test splits. It is already processed, though some formatting artifacts remain.
Review the dataset card's licensing terms before redistributing it.

From the project root, download the splits into the Git-ignored WikiText data
directory. This uses `datasets` temporarily without adding it to the project
dependencies:

```sh
uv run --with datasets python - <<'PY'
from pathlib import Path

from datasets import load_dataset

output = Path("src/pretraining/wikitext/data/wikitext-2-raw-v1")
output.mkdir(parents=True, exist_ok=True)
paths = {split: output / f"{split}.txt" for split in ("train", "validation", "test")}
if any(path.exists() for path in paths.values()):
    raise FileExistsError(f"WikiText split files already exist in {output}")

dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
for split, path in paths.items():
    path.write_text("\n".join(row["text"] for row in dataset[split]), encoding="utf-8")
    print(f"Saved {split} to {path}")
PY
```

The existing Gutenberg loader only looks for `PG*_text.txt` and splits each
book itself, so it will not automatically train on these files. Instead,
construct loaders from WikiText's existing splits in a training script:

```python
from pathlib import Path

from src.model.config import MODEL_CONFIG
from src.training.data_loader import create_dataloader_v1

data_dir = Path("src/pretraining/wikitext/data/wikitext-2-raw-v1")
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
WikiText is not currently integrated into the pretraining script.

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
