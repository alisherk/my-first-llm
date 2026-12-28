import random
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.pretraining.training_code.utils import (
    create_subset_loaders,
    create_validation_eval_loader,
    save_payload,
    save_weights,
)
from src.pretraining.wikitext.full_dataset import WikiTextReplayDataset
from src.pretraining.wikitext.sampling import scan_sequences
from src.training.data_loader import create_dataloader_v1
from src.training.train_utils import train_model

tokenizer = tiktoken.get_encoding("gpt2")
WEIGHTS_DIR = Path(__file__).resolve().parent
SOURCE_WEIGHTS = WEIGHTS_DIR / "alisher_net_phase_eight_weights.pth"
OUTPUT_WEIGHTS = WEIGHTS_DIR / "alisher_net_phase_nine_weights.pth"
CHECKPOINT = WEIGHTS_DIR / "alisher_net_phase_nine_checkpoint.pth"
GUTENBERG_TEXT_DIR = WEIGHTS_DIR.parent / "gutenberg" / "data" / "text"
WIKITEXT_DIR = WEIGHTS_DIR.parent / "wikitext" / "data" / "wikitext-103-clean-v1"
REPLAY_PERCENT = 45
REPLAY_SEED = 42
SHUFFLE_BUFFER = 512
NUM_EPOCHS = 1
BATCH_SIZE = 2
INITIAL_LR = 0.0000003
PEAK_LR = 0.000003
EVAL_FREQ = 100
EVAL_ITER = 10
CHECKPOINT_FREQ = 500


def file_identity(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def checkpoint_identity(files: list[Path], device: torch.device) -> dict:
    return {
        "files": [file_identity(path) for path in files],
        "model_config": MODEL_CONFIG,
        "device": device.type,
        "torch_version": str(torch.__version__),
        "tiktoken_version": tiktoken.__version__,
        "replay_percent": REPLAY_PERCENT,
        "seed": REPLAY_SEED,
        "shuffle_buffer": SHUFFLE_BUFFER,
        "num_epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "initial_lr": INITIAL_LR,
        "peak_lr": PEAK_LR,
        "eval_freq": EVAL_FREQ,
        "eval_iter": EVAL_ITER,
    }


def create_training_loaders(train_path, gutenberg_dataset, files, identity):
    """Scan WikiText and create the mixed training and training-evaluation loaders."""
    print("Scanning WikiText training sequences...", flush=True)
    train_eval_wiki_count = max(1, BATCH_SIZE * EVAL_ITER * (100 - REPLAY_PERCENT) // 100)
    wiki_count, wiki_eval = scan_sequences(
        train_path,
        tokenizer,
        MODEL_CONFIG["context_length"],
        train_eval_wiki_count,
        REPLAY_SEED,
        include_tail=True,
    )
    if [file_identity(path) for path in files] != identity["files"]:
        raise RuntimeError("Training data changed while being scanned")

    replay_count = wiki_count * REPLAY_PERCENT // (100 - REPLAY_PERCENT)
    train_dataset = WikiTextReplayDataset(
        train_path,
        tokenizer,
        MODEL_CONFIG["context_length"],
        wiki_count,
        gutenberg_dataset,
        replay_count,
        REPLAY_SEED,
        SHUFFLE_BUFFER,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        drop_last=False,
        generator=torch.Generator().manual_seed(REPLAY_SEED),
    )
    train_eval_replay_count = BATCH_SIZE * EVAL_ITER - train_eval_wiki_count
    if train_eval_replay_count:
        if train_eval_replay_count > len(gutenberg_dataset):
            raise ValueError("Not enough Gutenberg sequences for training evaluation")

        indices = random.Random(REPLAY_SEED).sample(
            range(len(gutenberg_dataset)), train_eval_replay_count
        )

        train_eval = ConcatDataset([wiki_eval, Subset(gutenberg_dataset, indices)])
    else:
        train_eval = wiki_eval

    train_eval_loader = DataLoader(train_eval, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, train_eval_loader, wiki_count, replay_count


def create_wikitext_validation_loader(validation_text):
    validation_loader = create_dataloader_v1(
        validation_text,
        batch_size=BATCH_SIZE,
        max_length=MODEL_CONFIG["context_length"],
        stride=MODEL_CONFIG["context_length"],
        shuffle=False,
        drop_last=False,
    )
    return create_validation_eval_loader(
        validation_loader, batch_size=BATCH_SIZE, sample_size=BATCH_SIZE * EVAL_ITER
    )


def load_training_state(device, identity):
    """Start from phase eight or restore a matching phase-nine checkpoint."""
    checkpoint = None
    if CHECKPOINT.exists():
        checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint does not match the current data or training settings")
        print(f"Resuming full training from {CHECKPOINT}")
    else:
        print(f"Starting full training from {SOURCE_WEIGHTS}")

    model = LLM(MODEL_CONFIG).to(device)
    model.load_state_dict(
        checkpoint["model"] if checkpoint is not None
        else torch.load(SOURCE_WEIGHTS, map_location=device, weights_only=True)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=0.1)

    start_step = 0
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "mps":
            torch.mps.set_rng_state(checkpoint["mps_rng"].cpu())

    return model, optimizer, start_step


def main() -> None:
    if OUTPUT_WEIGHTS.exists():
        raise FileExistsError(f"Phase-nine output already exists: {OUTPUT_WEIGHTS}")
    
    if not 0 <= REPLAY_PERCENT < 100:
        raise ValueError("REPLAY_PERCENT must be between 0 and 99")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    gutenberg_loader, _ = create_subset_loaders(
        tokenizer=tokenizer,
        max_length=MODEL_CONFIG["context_length"],
        batch_size=BATCH_SIZE,
        text_dir=GUTENBERG_TEXT_DIR,
    )
    train_path = WIKITEXT_DIR / "train.txt"
    validation_path = WIKITEXT_DIR / "validation.txt"
    validation_text = validation_path.read_text(encoding="utf-8")
    if not validation_text.strip():
        raise ValueError(f"WikiText validation file must not be empty: {validation_path}")

    files = [train_path, validation_path, *sorted(GUTENBERG_TEXT_DIR.glob("PG*_text.txt"))]
    identity = checkpoint_identity(files, device)
    train_loader, train_eval_loader, wiki_count, replay_count = create_training_loaders(
        train_path, gutenberg_loader.dataset, files, identity
    )
    validation_eval_loader = create_wikitext_validation_loader(validation_text)

    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = total_steps // 5
    identity["wiki_count"] = wiki_count
    identity["replay_count"] = replay_count
    identity["total_steps"] = total_steps

    model, optimizer, start_step = load_training_state(device, identity)

    print(
        f"Training: {wiki_count} WikiText sequences and {replay_count} Gutenberg "
        f"replay sequences, {total_steps} batches; starting at step {start_step}"
    )
    print(
        f"Gutenberg replay cycles through {len(gutenberg_loader.dataset)} training "
        f"sequences; WikiText validation uses {len(validation_eval_loader.dataset)} samples"
    )
    print(f"Warmup: {warmup_steps} of {total_steps} steps ({INITIAL_LR} to {PEAK_LR})")

    def save_checkpoint(completed_steps: int) -> None:
        if completed_steps == 500 or completed_steps % CHECKPOINT_FREQ == 0:
            state = {
                "identity": identity,
                "step": completed_steps,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
            }
            if device.type == "mps":
                state["mps_rng"] = torch.mps.get_rng_state()
            save_payload(state, CHECKPOINT)
            print(f"Saved full checkpoint after {completed_steps} steps to {CHECKPOINT}")

    train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_eval_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS,
        eval_freq=EVAL_FREQ,
        eval_iter=EVAL_ITER,
        start_context="Every journey begins with a single",
        tokenizer=tokenizer,
        initial_lr=INITIAL_LR,
        peak_lr=PEAK_LR,
        warmup_steps=warmup_steps,
        step_callback=save_checkpoint,
        start_step=start_step,
        train_eval_loader=train_eval_loader,
    )
    save_weights(model, OUTPUT_WEIGHTS, overwrite=False)
    print(f"Saved phase-nine weights to {OUTPUT_WEIGHTS}")


if __name__ == "__main__":
    main()
