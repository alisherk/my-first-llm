import json
import os
from functools import partial
from pathlib import Path

import requests
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

tokenizer = tiktoken.get_encoding("gpt2")


def download_and_load_file(file_path, url):
    if not os.path.exists(file_path):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        text_data = response.text
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


file_path = Path(__file__).resolve().parent / "instruction-data.json"
url = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
    "/main/ch07/01_main-chapter-code/instruction-data.json"
)

data = download_and_load_file(file_path, url)  # Number of entries in the dataset: 1100


# Lets now implement the prompt formatting function to turn this into Alpaca format
def format_as_alpaca(entry: dict):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    output_text = f"\n\n### Output:\n{entry['output']}" if entry["output"] else ""

    return instruction_text + input_text + output_text


# Finally, lets divide the dataset into training, validation, and test sets
train_portion = int(len(data) * 0.85)  # 85% for training
test_portion = int(len(data) * 0.1)  # 10% for testing
val_portion = len(data) - train_portion - test_portion  # Remaining 5% for validation

train_data = data[:train_portion]  # training entries 935
test_data = data[train_portion : train_portion + test_portion]  # testing entries 110
val_data = data[train_portion + test_portion :]  # validation entries 55


class InstructionDataset(Dataset):
    def __init__(self, data: list, tokenizer: tiktoken.Encoding):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            output = format_as_alpaca(entry)
            text_block = tokenizer.encode(output)
            self.encoded_texts.append(text_block)

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def collate(
    batch: list[list[int]],
    pad_token_id=50256,
    ignore_index=-100,
    allow_max_length=None,
    device="cpu",
):
    # Find the longest sequence in the batch + 1 for the extra padding token added later
    batch_max_length = max(len(item) + 1 for item in batch)

    # Pad and prepare inputs
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        """
        For example, if new_item is [10, 11] and the target length is 4, the code on line 95 makes it [10, 11, PAD], 
        and the second makes padded equal to [10, 11, PAD, PAD].
        """
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))

        inputs = torch.tensor(padded[:-1])  # Truncate the last token for inputs
        targets = torch.tensor(padded[1:])  # Shift +1 to the right for targets

        mask = targets == pad_token_id
        # replaces all but but the first padding token
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allow_max_length is not None:
            inputs = inputs[:allow_max_length]
            targets = targets[:allow_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

memoized_collate = partial(collate, device=device, allow_max_length=1024)

num_workers = 0
batch_size = 8

torch.manual_seed(42)

train_dataset = InstructionDataset(train_data, tokenizer)
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    collate_fn=memoized_collate,
    shuffle=True,
    drop_last=True,
    num_workers=num_workers,
)

val_dataset = InstructionDataset(val_data, tokenizer)
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    collate_fn=memoized_collate,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers,
)

test_dataset = InstructionDataset(test_data, tokenizer)
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    collate_fn=memoized_collate,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers,
)
