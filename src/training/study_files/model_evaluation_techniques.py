from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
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

Train loader batch would have 2 rows with 256 columns. The batch has both input and target sequences of the same shape.
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])

x tensor([
          [12036,   683,     0,  3226,  1781,   314,  4001,   284,   466,   262,
          4286,   329,  2147,   438,    40,  1297,  9074,    13,   520,  5493,
           523,   618,   673,  2540,   284,   336,   321,   647,  1223,   546,
           607,  8098,    13,   314,  3505,  1972,   572,   257, 40426, 10956,
          9546,   546,   262, 15393,   852,  4808,  3810,    62,   438,  1219,
            11,   314,   373, 19716,   306,    11,   616, 13674,  8759,  2763,
             0,   314,   373, 24380,   284,  3589,   588,   530,   286,   616,
           898,  1650,  1010,    13,   198,   198,     1,  6423,   314,   373,
          2077,   510,   290,  1364,  3436,   351,   683,    13,   314,   550,
          1908,   477,   616, 20348,   287,  5963,    11,   290,   314,   550,
           691,   284,   900,   510,   262,  1396,   417,   290,   651,   284,
           670,    13,   679,   550,   587,  2636,   691,  8208,    12, 14337,
          2250,    11,   290,   339,  3724,  6451,    11,   286,  2612,  4369,
            11,   523,   326,   612,   550,   587,   645, 15223,   670,   286,
          8166,   438, 14363,  1986,   373,  1598,   290, 36519,    13,   314,
           550,  1138,   683,  1752,   393,  5403,    11,   812,   878,    11,
           290,  1807,   683, 32081,   290, 44852,    88,    13,  2735,   314,
          2497,   326,   339,   373, 21840,    13,   198,   198,     1,    40,
           373,  9675,   379,   717,    11,   351,   257,  6974, 19713, 14676,
            25,  9675,   284,   423,   616,  1021,   319,   884,   257,   705,
         32796,  2637,  3244,   465,  6283,  1204,    12, 46965,  9449,  2540,
           284,  2689,   502, 24506,   306,   438,   292,   314, 10226,   262,
          1182,   287,   314,  2936,   355,   611,   339,   547,  4964,   502,
           466,   340,    13,   383, 18098,   373,  3940,   416,   262,  1807,
            25,   611,   339,  4808, 22474,    62,  4964,   502,    11,   644,
           561,   339,   910,   284,   616,   835],

        [  271, 10899,   550,   366,  7109, 14655,   683,   866,   526,  1114,
          9074,    13,   402,   271, 10899,   438,   292,   884,   438, 18108,
           407, 11196, 10597,  3016,   257,   614,   706,  3619,   338, 10568,
           550,   587,  2077,    13,   632,  1244,   307,   326,   339,   550,
          6405,   607,   438, 20777,   339,  8288,   465, 10152,   438, 13893,
           339,  1422,   470,   765,   284,   467,   319, 12036,    26,   475,
           340,   561,   423,   587,  1327,   284,  5879,   326,   339,   550,
          1813,   510,   465, 12036,   780,   339,   550,  6405,   607,    13,
           198,   198,  5189,  1781,    11,   611,   673,   550,   407, 17901,
           683,   866,    11,   673,   550,  8603,    11,   355,  4544,  9325,
           701, 42397,    11,  4054,   284,   366, 26282,   683,   510,     1,
           438,  7091,   550,   407,  2957,   683,   736,   284,   262,  1396,
           417,    13,  1675,  1234,   262, 14093,   656,   465,  1021,   757,
           438, 10919,   257,   410,  5040,   329,   257,  3656,     0,   887,
          9074,    13,   402,   271, 10899,  4120,   284,   423,   595,    67,
          1328,   340,   438,   392,   314,  2936,   340,  1244,   307,  3499,
           284,  1064,   503,  1521,    13,   198,   198,   464,   748,   586,
           652,  1204,   286,   262, 34686, 41976, 37733,  2346,   284,   884,
         14177,  8233,  1020,  5768,    26,   290,  1719,    11,   319,   616,
           835,   284, 22489, 40089,    11,  4978,   257, 19350,   286,  3619,
           338,  3652,   436,    81,  5286,  8812,  2114,  1022,   262,   279,
          1127,    11,   314,   550,  3589, 28068,   294,  1555,   262,  1306,
          1110,    13,   198,   198,    40,  1043,   262,  3155,   379,  8887,
         11061,   511, 18057,    12,    83,  6037,    26,   290,  9074,    13,
           402,   271, 10899,   338,  7062,   373,   523,  2429,   498,   326,
            11,   287,   262, 29543,  2745,    11]])

y tensor([[  683,     0,  3226,  1781,   314,  4001,   284,   466,   262,  4286,
           329,  2147,   438,    40,  1297,  9074,    13,   520,  5493,   523,
           618,   673,  2540,   284,   336,   321,   647,  1223,   546,   607,
          8098,    13,   314,  3505,  1972,   572,   257, 40426, 10956,  9546,
           546,   262, 15393,   852,  4808,  3810,    62,   438,  1219,    11,
           314,   373, 19716,   306,    11,   616, 13674,  8759,  2763,     0,
           314,   373, 24380,   284,  3589,   588,   530,   286,   616,   898,
          1650,  1010,    13,   198,   198,     1,  6423,   314,   373,  2077,
           510,   290,  1364,  3436,   351,   683,    13,   314,   550,  1908,
           477,   616, 20348,   287,  5963,    11,   290,   314,   550,   691,
           284,   900,   510,   262,  1396,   417,   290,   651,   284,   670,
            13,   679,   550,   587,  2636,   691,  8208,    12, 14337,  2250,
            11,   290,   339,  3724,  6451,    11,   286,  2612,  4369,    11,
           523,   326,   612,   550,   587,   645, 15223,   670,   286,  8166,
           438, 14363,  1986,   373,  1598,   290, 36519,    13,   314,   550,
          1138,   683,  1752,   393,  5403,    11,   812,   878,    11,   290,
          1807,   683, 32081,   290, 44852,    88,    13,  2735,   314,  2497,
           326,   339,   373, 21840,    13,   198,   198,     1,    40,   373,
          9675,   379,   717,    11,   351,   257,  6974, 19713, 14676,    25,
          9675,   284,   423,   616,  1021,   319,   884,   257,   705, 32796,
          2637,  3244,   465,  6283,  1204,    12, 46965,  9449,  2540,   284,
          2689,   502, 24506,   306,   438,   292,   314, 10226,   262,  1182,
           287,   314,  2936,   355,   611,   339,   547,  4964,   502,   466,
           340,    13,   383, 18098,   373,  3940,   416,   262,  1807,    25,
           611,   339,  4808, 22474,    62,  4964,   502,    11,   644,   561,
           339,   910,   284,   616,   835,   286],
        [10899,   550,   366,  7109, 14655,   683,   866,   526,  1114,  9074,
            13,   402,   271, 10899,   438,   292,   884,   438, 18108,   407,
         11196, 10597,  3016,   257,   614,   706,  3619,   338, 10568,   550,
           587,  2077,    13,   632,  1244,   307,   326,   339,   550,  6405,
           607,   438, 20777,   339,  8288,   465, 10152,   438, 13893,   339,
          1422,   470,   765,   284,   467,   319, 12036,    26,   475,   340,
           561,   423,   587,  1327,   284,  5879,   326,   339,   550,  1813,
           510,   465, 12036,   780,   339,   550,  6405,   607,    13,   198,
           198,  5189,  1781,    11,   611,   673,   550,   407, 17901,   683,
           866,    11,   673,   550,  8603,    11,   355,  4544,  9325,   701,
         42397,    11,  4054,   284,   366, 26282,   683,   510,     1,   438,
          7091,   550,   407,  2957,   683,   736,   284,   262,  1396,   417,
            13,  1675,  1234,   262, 14093,   656,   465,  1021,   757,   438,
         10919,   257,   410,  5040,   329,   257,  3656,     0,   887,  9074,
            13,   402,   271, 10899,  4120,   284,   423,   595,    67,  1328,
           340,   438,   392,   314,  2936,   340,  1244,   307,  3499,   284,
          1064,   503,  1521,    13,   198,   198,   464,   748,   586,   652,
          1204,   286,   262, 34686, 41976, 37733,  2346,   284,   884, 14177,
          8233,  1020,  5768,    26,   290,  1719,    11,   319,   616,   835,
           284, 22489, 40089,    11,  4978,   257, 19350,   286,  3619,   338,
          3652,   436,    81,  5286,  8812,  2114,  1022,   262,   279,  1127,
            11,   314,   550,  3589, 28068,   294,  1555,   262,  1306,  1110,
            13,   198,   198,    40,  1043,   262,  3155,   379,  8887, 11061,
           511, 18057,    12,    83,  6037,    26,   290,  9074,    13,   402,
           271, 10899,   338,  7062,   373,   523,  2429,   498,   326,    11,
           287,   262, 29543,  2745,    11,   314]])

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


model = LLM(MODEL_CONFIG)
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
