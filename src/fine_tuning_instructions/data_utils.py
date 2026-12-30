import tiktoken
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
