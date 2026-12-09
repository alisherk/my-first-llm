import tiktoken
import torch
from torch.utils.data import Dataset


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
        targets[:input_len - 1] = ignore_index

        # Keep the appended end-of-text target; ignore any padding after it.
        mask = targets == pad_token_id
        indices = torch.nonzero(mask, as_tuple=True)[0]
        if indices.numel() > 0:
            targets[indices[1:]] = ignore_index

        if allow_max_length is not None:
            inputs = inputs[:allow_max_length]
            targets = targets[:allow_max_length]

        if not (targets != ignore_index).any():
            raise ValueError("Instruction exceeds the maximum length; no response targets remain")

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst), torch.stack(targets_lst)


if __name__ == "__main__":
    from src.fine_tuning_instructions.prep_data import train_data

    tokenizer = tiktoken.get_encoding("gpt2")
    output = InstructionDataset(train_data, tokenizer)
    collated_output = collate(output)