"""
Note that the text messages have different lengths; if we want to combine multiple training examples in a batch, we have to either
truncate all messages to the length of the shortest message in the dataset or batch
pad all messages to the length of the longest message in the dataset or batch

We choose option 2 and pad all messages to the longest message in the dataset

For that, we use <|endoftext|> as a padding token. Instead of appending a string, we can add its token id: 50256

Now why do need to pad the sequences?. Padding is mainly needed to batch sequences of different lengths into a rectangular tensor. It makes the batch shape consistent; the model's training logic should then handle those padding positions so they don’t count as meaningful text.

"""

from pathlib import Path

import pandas as pd
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

tokenizer = tiktoken.get_encoding("gpt2")
# print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})) [50256]

"""

This class automatically pads and truncates text sequences to a fixed length and returns samples of the shape (sequence length, label).
e.g Tensor([37281,   494,    89,   986, 18179,  2956, 18385,   986,   402,  1453,
            986,   536,    74,   304,  1218,  3038,  5238, 12159,   986,   314,
           1183,   467,   331,   272,   474, 16115,  2853, 31456,   334,   986,
          50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256,
          50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256,
          50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256]), tensor(0)

Our max sequence length should match embedding dimension of the model which is 1024.
"""


class SpamDataset(Dataset):
    def __init__(
        self,
        csv_file: Path,
        tokenizer: tiktoken.Encoding,
        max_length=None,
        pad_token_id=50256,
    ):
        self.data = pd.read_csv(csv_file)

        # Pre-tokenize texts
        self.encoded_texts = [tokenizer.encode(text) for text in self.data["Text"]]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            # Truncate sequences if they are longer than max_length
            self.encoded_texts = [
                encoded_text[: self.max_length] for encoded_text in self.encoded_texts
            ]

        # Pad sequences to the longest sequence
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            max_length = max(max_length, encoded_length)

        return max_length


data_sets_dir = Path(__file__).resolve().parent / "data_sets"
train_dataset = SpamDataset(
    csv_file=data_sets_dir / "train.csv", max_length=None, tokenizer=tokenizer
)

"""
The `__getitem__` method allows us to access individual samples from the dataset by their index. It returns a tuple containing the encoded text tensor and the corresponding label tensor.

e.g
train_dataset[0] returns a tuple containing the encoded text tensor and the corresponding label tensor.

so we can access individual samples from the dataset using their index.
data = train_dataset[0] or traind_data_set[0][0] or train_dataset[0][1]

__len__ method returns the number of samples in the dataset.

e.g
len(train_dataset) returns the number of samples in the training dataset.
"""

"""
print(train_dataset.max_length)
The code output shows 109 which means the the longest sequence in the training dataset has 109 tokens.

Our LLM model can handle sequences up to 1024 tokens. 

Our dataset includes longer texts than 1024 tokens, we can pass max_length=1024 when creating the dataset to truncate longer sequences.

It is also important to split sequence of tokens and their corresponding labels because this data needs to have a label for each sequence of tokens.

so our class below splits each text into sequences of tokens and ensures that each sequence has a corresponding label.
tensor([37281,   494,    89,   986, 18179,  2956, 18385,   986,   402,  1453,
          986,   536,    74,   304,  1218,  3038,  5238, 12159,   986,   314,
         1183,   467,   331,   272,   474, 16115,  2853, 31456,   334,   986,
        50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256,
        50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256,
        50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256]), tensor(0))
"""

val_dataset = SpamDataset(
    csv_file=data_sets_dir / "validation.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer,
)

test_dataset = SpamDataset(
    csv_file=data_sets_dir / "test.csv",
    max_length=train_dataset.max_length,
    tokenizer=tokenizer,
)


# Using the datasets, we can instantiate the data loaders similarly to when we were working with text data
num_workers = 0
batch_size = 8

torch.manual_seed(42)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    drop_last=True,
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

"""
There are 1,045 training examples in our text dataset.
That is 130 batches in the training loader with 8 examples per batch.

Each training batch contains:

• Inputs: [8, 109] — 8 messages, each padded to 109 token IDs.
• Labels: [8] — one spam/not-spam label per message.

"""
