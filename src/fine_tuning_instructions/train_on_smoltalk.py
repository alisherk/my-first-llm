from collections import Counter
from functools import partial
from itertools import islice
from pathlib import Path

import tiktoken
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from src.fine_tuning_instructions.data_utils import collate
from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.pretraining.training_code.utils import save_weights
from src.training.train_utils import train_model

DATASET_ID = "HuggingFaceTB/smol-smoltalk"
WEIGHTS_DIR = Path(__file__).resolve().parent
SOURCE_WEIGHTS = WEIGHTS_DIR / "ali_net_phase_3_smoltalk_sft_weights.pth"
OUTPUT_WEIGHTS = WEIGHTS_DIR / "ali_net_phase_4_smoltalk_sft_weights.pth"

BATCH_SIZE = 1
MAX_LENGTH = 512
NUM_EPOCHS = 2
INITIAL_LR = 0.000001
PEAK_LR = 0.00001
WEIGHT_DECAY = 0.1
EVAL_FREQ = 100
EVAL_ITER = 10
SEED = 42
TRAINING_DATA_SET_SIZE = 3000
VALIDATION_DATA_SET_SIZE = 100
SHUFFLE_BUFFER = 5000


class ConversationTurnDataset(Dataset):
    def __init__(self, rows, tokenizer: tiktoken.Encoding, max_length: int):
        self.examples: list[tuple[list[int], list[int], bool]] = []
        self.sources: Counter[str] = Counter()
        self.truncated_responses = 0
        assistant_prefix = tokenizer.encode("### Assistant:\n")
        newline = tokenizer.encode("\n")
        if max_length <= len(assistant_prefix):
            raise ValueError("Maximum length must leave room for an assistant reply")

        for row in rows:
            messages = row.get("messages")
            if not isinstance(messages, list):
                continue

            source = row.get("source", "unknown")
            self.sources[source] += 1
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
                    self.examples.append((prompt + assistant_prefix, response, truncated))

                    history.extend(assistant_prefix + tokenizer.encode(content) + newline)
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


def take_rows(stream, count: int) -> list[dict]:
    rows = list(islice(stream, count))
    if len(rows) < count:
        raise ValueError(f"Dataset ended after {len(rows)} rows; needed {count}")
    return rows


def main() -> None:
    if OUTPUT_WEIGHTS.exists():
        raise FileExistsError(f"SFT output already exists: {OUTPUT_WEIGHTS}")
    
    if not SOURCE_WEIGHTS.is_file():
        raise FileNotFoundError(f"Starting model weights not found: {SOURCE_WEIGHTS}")

    tokenizer = tiktoken.get_encoding("gpt2")
    torch.manual_seed(SEED)

    stream = load_dataset(DATASET_ID, split="train", streaming=True)
    stream = iter(stream.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER))

    validation_rows = take_rows(stream, VALIDATION_DATA_SET_SIZE)
    train_rows = take_rows(stream, TRAINING_DATA_SET_SIZE)

    max_length = MAX_LENGTH
    train_dataset = ConversationTurnDataset(train_rows, tokenizer, max_length)
    validation_dataset = ConversationTurnDataset(
        validation_rows, tokenizer, max_length
    )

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

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY
    )

    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = total_steps // 10
    prompt = tokenizer.decode(validation_dataset.examples[0][0])
    print(
        f"Streaming {DATASET_ID} train split; using {len(train_rows)} train and "
        f"{len(validation_rows)} validation conversations, converted to "
        f"{len(train_dataset)} and {len(validation_dataset)} assistant turns "
        f"({total_steps} steps) on {device}; maximum length {max_length} tokens."
    )
    print(f"Starting from {SOURCE_WEIGHTS}; saving to {OUTPUT_WEIGHTS}")
    print(f"Training sources: {dict(train_dataset.sources)}")

    if train_dataset.truncated_responses or validation_dataset.truncated_responses:
        print(
            "Truncated long assistant replies: "
            f"{train_dataset.truncated_responses} train, "
            f"{validation_dataset.truncated_responses} validation"
        )

    train_model(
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
    print(f"Saved Smol-SmolTalk SFT weights to {OUTPUT_WEIGHTS}")


if __name__ == "__main__":
    main()
