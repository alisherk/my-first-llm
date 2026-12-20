import json
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import Dataset

file_path = Path(__file__).resolve().parent / "instruction-data.json"

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)


def format_as_alpaca(entry: dict) -> tuple[str, str]:
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    output_text = f"\n\n### Output:\n{entry['output']}" if entry["output"] else ""

    return (instruction_text + input_text, output_text)


from pathlib import Path

file_path = Path(__file__).resolve().parent / "instruction-data.json"

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)


def format_as_alpaca(entry: dict) -> tuple[str, str]:
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    output_text = f"\n\n### Output:\n{entry['output']}" if entry["output"] else ""

    return (instruction_text + input_text, output_text)


import json
from pathlib import Path

file_path = Path(__file__).resolve().parent / "instruction-data.json"

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)


def format_as_alpaca(entry: dict) -> tuple[str, str]:
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""

    output_text = f"\n\n### Output:\n{entry['output']}" if entry["output"] else ""

    return (instruction_text + input_text, output_text)


class PreferenceDataset(Dataset):
    def __init__(self, data: list, tokenizer: tiktoken.Encoding):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            prompt, chosen = format_as_alpaca({**entry, "output": entry["chosen"]})
            _, rejected = format_as_alpaca({**entry, "output": entry["rejected"]})

            self.encoded_texts.append(
                (
                    tokenizer.encode(prompt),
                    tokenizer.encode(chosen),
                    tokenizer.encode(rejected),
                )
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)

def collate(
    batch: list[tuple[list[int], list[int]]],
    pad_token_id=50256,
    ignore_index=-100,
    allow_max_length=None,
    mask_instructions=True,
    device="cpu",
):
    batch_max_len = max(
        len(instruction) + len(output) + 1 for instruction, output in batch
    )

    # Pad and prepare inputs
    inputs_lst, targets_lst = [], []

    for instruction, output in batch:
        input_len = len(instruction)
        output_len = len(output)
        total_len = input_len + output_len + 1

        total_inputs = instruction + output + [pad_token_id]
        padded = total_inputs + [pad_token_id] * (batch_max_len - total_len)

        inputs = torch.tensor(padded[:-1], device=device)
        targets = torch.tensor(padded[1:], device=device)

        # replace all instructions in targets with ignore_index
        if mask_instructions:
            targets[: input_len - 1] = ignore_index

        # Keep the appended end-of-text target; ignore any padding after it.
        mask = targets == pad_token_id
        indices = torch.nonzero(mask, as_tuple=True)[0]
        if indices.numel() > 0:
            targets[indices[1:]] = ignore_index

        if allow_max_length is not None:
            inputs = inputs[:allow_max_length]
            targets = targets[:allow_max_length]

        if not (targets != ignore_index).any():
            raise ValueError(
                "Instruction exceeds the maximum length; no response targets remain"
            )

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst), torch.stack(targets_lst)    

def collate_dpo(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allow_max_length=None,
    device="cpu",
):
    chosen_batch = [(p, c) for p, c, _ in batch]
    rejected_batch = [(p, r) for p, _, r in batch]

    chosen_inputs, chosen_targets = collate(
        chosen_batch,
        pad_token_id=pad_token_id,
        ignore_index=ignore_index,
        allow_max_length=allow_max_length,
        mask_instructions=True,
        device=device,
    )
    rejected_inputs, rejected_targets = collate(
        rejected_batch,
        pad_token_id=pad_token_id,
        ignore_index=ignore_index,
        allow_max_length=allow_max_length,
        mask_instructions=True,
        device=device,
    )
    return {
        "chosen_inputs": chosen_inputs,
        "chosen_targets": chosen_targets,
        "rejected_inputs": rejected_inputs,
        "rejected_targets": rejected_targets,
    }

# Finally, lets divide the dataset into training, validation, and test sets
train_portion = int(len(data) * 0.85)  # 85% for training
test_portion = int(len(data) * 0.1)  # 10% for testing
val_portion = len(data) - train_portion - test_portion  # Remaining 5% for validation

train_data = data[:train_portion]  # training entries 935
test_data = data[train_portion : train_portion + test_portion]  # testing entries 110
val_data = data[train_portion + test_portion :]  # validation entries 55
