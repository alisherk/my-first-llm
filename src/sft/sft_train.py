import json
import math
from functools import partial
from pathlib import Path

import tiktoken
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.pretraining.training_code.utils import save_weights
from src.sft.collate_utils import collate
from src.training.loss_utils import calculate_data_loader_loss
from src.training.train_utils import train_model

WEIGHTS_DIR = Path(__file__).resolve().parent
DATASET_DIR = WEIGHTS_DIR / "daily_dialog" / "cleaned"
TRAIN_DATA = DATASET_DIR / "train_dataset.parquet"
VALIDATION_DATA = DATASET_DIR / "validation_dataset.parquet"
SOURCE_WEIGHTS = WEIGHTS_DIR / "ali_net_phase_three_sft_weights.pth"
OUTPUT_WEIGHTS = WEIGHTS_DIR / "ali_net_phase_four_sft_weights.pth"

BATCH_SIZE = 1
MAX_LENGTH = 512
NUM_EPOCHS = 2
INITIAL_LR = 0.000001
PEAK_LR = 0.00001
WEIGHT_DECAY = 0.1
EVAL_FREQ = 100
EVAL_ITER = 10
SEED = 42
TRAINING_DATA_SET_SIZE = 5000
VALIDATION_DATA_SET_SIZE = 100


class ConversationTurnDataset(Dataset):
    def __init__(self, rows, tokenizer: tiktoken.Encoding, max_length: int):
        self.examples: list[tuple[list[int], list[int], bool]] = []
        self.truncated_responses = 0
        assistant_prefix = tokenizer.encode("### Assistant:\n")
        newline = tokenizer.encode("\n")

        if max_length <= len(assistant_prefix):
            raise ValueError("Maximum length must leave room for an assistant reply")

        for row in rows:
            messages = row.get("messages")
            if not isinstance(messages, list):
                continue

            history: list[int] = []

            for message in messages:
                if not isinstance(message, dict):
                    continue
                role = message.get("role")
                content = message.get("content")
                if not isinstance(role, str) or not isinstance(content, str):
                    continue
                if not content.strip():
                    continue

                if role.lower() == "assistant":
                    response = tokenizer.encode(content)
                    if not response:
                        continue

                    context_length = min(
                        len(history),
                        max_length // 4,
                        max_length - len(assistant_prefix) - 1,
                    )
                    response_limit = max_length - len(assistant_prefix) - context_length
                    truncated = len(response) > response_limit
                    if truncated:
                        response = response[:response_limit]
                        self.truncated_responses += 1

                    prompt_budget = max_length - len(response) - len(assistant_prefix)
                    prompt = history[-prompt_budget:] if prompt_budget else []
                    self.examples.append(
                        (prompt + assistant_prefix, response, truncated)
                    )

                    history.extend(
                        assistant_prefix + tokenizer.encode(content) + newline
                    )
                else:
                    history.extend(
                        tokenizer.encode(f"### {role.title()}:\n{content}\n")
                    )

                if len(history) > max_length:
                    history = history[-max_length:]

        if not self.examples:
            raise ValueError("No assistant turns found in the selected dataset rows")

    def __getitem__(self, index: int) -> tuple[list[int], list[int], bool]:
        return self.examples[index]

    def __len__(self) -> int:
        return len(self.examples)


def collate_conversations(batch, max_length: int):
    pairs = [(prompt, response) for prompt, response, _ in batch]

    inputs, targets = collate(
        pairs, allow_max_length=max_length, mask_instructions=True
    )

    for index, (prompt, response, truncated) in enumerate(batch):
        if truncated:
            targets[index, len(prompt) + len(response) - 1] = -100

    return inputs, targets


def validation_metrics(model, validation_loader, device):
    model.eval()
    with torch.inference_mode():
        loss = calculate_data_loader_loss(validation_loader, model, device)
    return {"loss": loss, "perplexity": math.exp(loss)}


def main() -> None:
    if OUTPUT_WEIGHTS.exists():
        raise FileExistsError(f"SFT output already exists: {OUTPUT_WEIGHTS}")

    metrics_path = OUTPUT_WEIGHTS.with_suffix(".metrics.json")
    if metrics_path.exists():
        raise FileExistsError(f"SFT metrics already exist: {metrics_path}")

    if not SOURCE_WEIGHTS.is_file():
        raise FileNotFoundError(f"Starting model weights not found: {SOURCE_WEIGHTS}")

    for path in (TRAIN_DATA, VALIDATION_DATA):
        if not path.is_file():
            raise FileNotFoundError(f"DailyDialog dataset not found: {path}")

    tokenizer = tiktoken.get_encoding("gpt2")
    torch.manual_seed(SEED)

    data = load_dataset(
        "parquet",
        data_files={"train": str(TRAIN_DATA), "validation": str(VALIDATION_DATA)},
    )

    for split, count in (
        ("train", TRAINING_DATA_SET_SIZE),
        ("validation", VALIDATION_DATA_SET_SIZE),
    ):
        if not 0 < count <= len(data[split]):
            raise ValueError(
                f"{split} conversation count must be between 1 and {len(data[split])}"
            )

    train_rows = data["train"].shuffle(seed=SEED).select(range(TRAINING_DATA_SET_SIZE))
    validation_rows = data["validation"].select(range(VALIDATION_DATA_SET_SIZE))

    max_length = MAX_LENGTH
    train_dataset = ConversationTurnDataset(train_rows, tokenizer, max_length)
    validation_dataset = ConversationTurnDataset(validation_rows, tokenizer, max_length)

    collate_batch = partial(collate_conversations, max_length=max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        collate_fn=collate_batch,
        shuffle=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        collate_fn=collate_batch,
        shuffle=False,
        drop_last=False,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = LLM(MODEL_CONFIG).to(device)
    model.load_state_dict(
        torch.load(SOURCE_WEIGHTS, map_location=device, weights_only=True),
        strict=True,
    )

    before_metrics = validation_metrics(model, validation_loader, device)
    print(
        f"Starting validation loss = {before_metrics['loss']:.4f}, "
        f"perplexity = {before_metrics['perplexity']:.2f}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY
    )

    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = total_steps // 10
    prompt = tokenizer.decode(validation_dataset.examples[0][0])
    print(f"Total training batches: {total_steps}")
    """
     Train batch and target branch example
     Input:   [User:, Hi, Assistant:, Hello, !]
     Target:  [-100,  -100, Hello,     !,     EOS]
    """

    if train_dataset.truncated_responses or validation_dataset.truncated_responses:
        print(
            "Truncated long assistant replies: "
            f"{train_dataset.truncated_responses} train, "
            f"{validation_dataset.truncated_responses} validation"
        )

    train_losses, validation_losses, tokens_seen = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=NUM_EPOCHS,
        eval_freq=EVAL_FREQ,
        eval_iter=EVAL_ITER,
        start_context=prompt,
        tokenizer=tokenizer,
        initial_lr=INITIAL_LR,
        peak_lr=PEAK_LR,
        warmup_steps=warmup_steps,
        sample_eos_id=tokenizer.eot_token,
    )

    save_weights(model, OUTPUT_WEIGHTS, overwrite=False)
    print(f"Saved DailyDialog SFT weights to {OUTPUT_WEIGHTS}")

    after_metrics = validation_metrics(model, validation_loader, device)
    metrics = {
        "source_weights": str(SOURCE_WEIGHTS),
        "output_weights": str(OUTPUT_WEIGHTS),
        "training_conversations": len(train_rows),
        "validation_conversations": len(validation_rows),
        "validation_assistant_turns": len(validation_dataset),
        "validation_before_training": before_metrics,
        "validation_after_training": after_metrics,
        "periodic_evaluation": [
            {
                "global_step": index * EVAL_FREQ,
                "tokens_seen": tokens,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "train_perplexity": math.exp(train_loss),
                "validation_perplexity": math.exp(validation_loss),
            }
            for index, (train_loss, validation_loss, tokens) in enumerate(
                zip(train_losses, validation_losses, tokens_seen, strict=True)
            )
        ],
        "periodic_evaluation_max_batches": EVAL_ITER,
    }
    with metrics_path.open("x", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
        metrics_file.write("\n")
    print(
        f"Final validation loss = {after_metrics['loss']:.4f}, "
        f"perplexity = {after_metrics['perplexity']:.2f}"
    )
    print(f"Saved SFT metrics to {metrics_path}")


if __name__ == "__main__":
    main()
