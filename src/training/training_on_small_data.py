from pathlib import Path

import tiktoken
import torch
from data_loader import create_dataloader_v1

from src.model.config import MODEL_CONFIG

file_path = Path(__file__).with_name("the-verdict.txt")

with open(file_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

# Tokenize the text using tiktoken
encoding = tiktoken.get_encoding("gpt2")
tokens = encoding.encode(raw_text)  # Total number of tokens: 5145
total_length = len(raw_text)  # Total length of the text: 20479

train_ratio = 0.90
split_idx = int(train_ratio * len(raw_text))  # split_index: 18431
trainining_data_set = raw_text[:split_idx]  # Length of the training data: 18431
validation_data_set = raw_text[split_idx:]  # Length of the validation data: 2048

torch.manual_seed(42)

trainining_data_loader = create_dataloader_v1(
    trainining_data_set,
    batch_size=2,
    max_length=256,
    stride=256,
    drop_last=True,
    shuffle=True,
    num_workers=0,
)

validation_data_loader = create_dataloader_v1(
    validation_data_set,
    batch_size=2,
    max_length=256,
    stride=256,
    drop_last=False,
    shuffle=False,
    num_workers=0,
)


def targets_are_shifted(x, y):
    return torch.equal(x[:, 1:], y[:, :-1])


print("Train loader:")
for x, y in trainining_data_loader:
    print(x.shape, y.shape, "Targets shifted:", targets_are_shifted(x, y))
