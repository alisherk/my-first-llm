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


class InstructionDataset(Dataset):
    def __init__(self, data: list, tokenizer: tiktoken.Encoding):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            instructions, output = format_as_alpaca(entry)
            instruction_block = tokenizer.encode(instructions)
            output_block = tokenizer.encode(output)
            self.encoded_texts.append((instruction_block, output_block))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def collate(
    batch: list[tuple[list[int], list[int]]],
    pad_token_id=50256,
    ignore_index=-100,
    allow_max_length=None,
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


def collate_simple(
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


# Finally, lets divide the dataset into training, validation, and test sets
train_portion = int(len(data) * 0.85)  # 85% for training
test_portion = int(len(data) * 0.1)  # 10% for testing
val_portion = len(data) - train_portion - test_portion  # Remaining 5% for validation

train_data = data[:train_portion]  # training entries 935
test_data = data[train_portion : train_portion + test_portion]  # testing entries 110
val_data = data[train_portion + test_portion :]  # validation entries 55
