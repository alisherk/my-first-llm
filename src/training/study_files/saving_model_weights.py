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
