import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import GPTModel

torch.manual_seed(42)
model = GPTModel(MODEL_CONFIG)

tokenizer = tiktoken.get_encoding("gpt2")
batch = []
text1 = "Every effort moves you"
text2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(text1)))
batch.append(torch.tensor(tokenizer.encode(text2)))
batch = torch.stack(batch)
"""
batch tensor([[6109, 3626, 6100,  345], [6109, 1110, 6622,  257]])
"""
logits = model(batch)  # torch.Size([2, 4, 50257])

"""
Lets calculate memory requirements for the model
"""
total_size_in_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
total_size_mb = total_size_in_bytes / (1024**2) # Total size in MB: 622 MB

"""
# total parameters in the model
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}") # Total parameters: 163009536

total_attention_params = sum(p.numel() for p in model.transformer_blocks.parameters())
print(f"Total attention parameters: {total_attention_params}")


total_number_of_params_in_feed_forward = sum(
    p.numel() for p in model.transformer_blocks[0].feed_forward_network.parameters()
)
print(f"Total number of parameters in feed forward network: {total_number_of_params_in_feed_forward}")


total_number_of_params_in_multi_head_attention = sum(
    p.numel() for p in model.transformer_blocks[0].attention.parameters()
)
print(f"Total number of parameters in multi-head attention: {total_number_of_params_in_multi_head_attention}")
"""
