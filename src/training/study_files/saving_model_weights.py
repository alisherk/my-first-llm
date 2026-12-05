# The recommended way in PyTorch is to save the model weights, the so-called state_dict by applying the torch.save function to the .state_dict() method:

"""
It's common to train LLMs with adaptive optimizers like Adam or AdamW instead of regular SGD
These adaptive optimizers store additional parameters for each model weight, so it makes sense to save them as well in case we plan to continue the pretraining later

torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    },
    "model_and_optimizer.pth"
"""

# Loading the model weights can be done using the .load_state_dict() method:
import torch

from src.model.config import MODEL_CONFIG as config
from src.model.main import LLM

model = LLM(config)
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

"""
save the file containing the model weights using torch.save
torch.save(model.state_dict(), "model_weights.pth")
"""

"""

This is have we can load the model weights
name_of_checkpoint_file = "whatever_checkpoint.pth"
model.load_state_dict(torch.load(name_of_checkpoint_file, map_location=device, weights_only=True))
model.eval();

"""

# this have we can choose to load the model and continue training from the checkpoint if needed
checkpoint = torch.load(
    "model_and_optimizer.pth",
    map_location=device,
    weights_only=True,
)

model = LLM(config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

"""
.th file contains matrices for our LLM and we can access all of them by there key like this:
import torch

state_dict = torch.load("model_weights.pth", weights_only=True)

# 1. See every key and its tensor shape
for key, tensor in state_dict.items():
    print(f"{key:45s} -> {tuple(tensor.shape)}")

# 2. Access a specific matrix by its key
token_emb = state_dict["token_embedding.weight"]
out_proj = state_dict["out_head.weight"]

# accessing transformer block weights
# Print keys inside the first transformer block
for key, tensor in state_dict.items():
    if key.startswith("transformer_blocks.0."):
        print(f"{key:60s} {tuple(tensor.shape)}")

q_weight = state_dict["transformer_blocks.0.att.q_proj.weight"]
k_weight = state_dict["transformer_blocks.0.att.k_proj.weight"]
v_weight = state_dict["transformer_blocks.0.att.v_proj.weight"]

"""
