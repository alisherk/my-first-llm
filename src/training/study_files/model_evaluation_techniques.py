from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader

from src.model.config import MODEL_CONFIG
from src.model.main import GPTModel
from src.training.data_loader import create_dataloader_v1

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

"""
We have 9 batches in the train loader based on the printed shapes and 1 batch in the validation loader.

Train loader:
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])

Validation loader:
torch.Size([2, 256]) torch.Size([2, 256])

print("Train loader:")
for x, y in trainining_data_loader:
    print(x.shape, y.shape)

print("Validation loader:")
for x, y in validation_data_loader:
    print(x.shape, y.shape)
"""


# now lets create a utility func to calculate the cross entropy loss of a given batch
def calculate_batch_cross_entropy_loss(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device,
) -> torch.Tensor:
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)
    logits_flat = logits.reshape(-1, logits.size(-1))
    target_batch_flat = target_batch.reshape(-1)

    loss = torch.nn.functional.cross_entropy(logits_flat, target_batch_flat)
    return loss


def calculate_data_loader_loss(
    data_loader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    num_batches=None,
):
    total_loss = 0.0

    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Reduce the number of batches to match the total number of batches in the data loader
        # if num_batches exceeds the number of batches in the data loader
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calculate_batch_cross_entropy_loss(
                input_batch, target_batch, model, device
            )
            total_loss += loss.item()
        else:
            break

    return total_loss / num_batches


model = GPTModel(MODEL_CONFIG)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

with torch.no_grad():
    train_loss = calculate_data_loader_loss(trainining_data_loader, model, device)
    validation_loss = calculate_data_loader_loss(validation_data_loader, model, device)

"""
# print(f"Train loss: {train_loss}") Train loss: 10.961239708794487
# print(f"Validation loss: {validation_loss}") Validation loss: 10.977778434753418

our loss is 10.961239708794487 for the training set and 10.977778434753418 for the validation set
which is quite high, indicating that the model has not been trained yet
"""
