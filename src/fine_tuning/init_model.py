"""
In the following code, we demonstrate how to fine-tune a pre-trained GPT model using the classification fine tuning.

It entails 3 stages:
Stage 1:
Download the dataset
Preprosess the dataset
Create the data loader for training and evaluation

Stage 2:
Initialize the pre-trained GPT model with weights
Modify the model for fine-tuning
Implement evaluation metrics

Stage 3:
Fine-tune the model on the dataset
Evaluate the model's performance
Use the model on new data-set
"""

from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM
from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.small),
    "qkv_bias": True,
}

file_name = "gpt2-small-124M.pth"
# file_name = "gpt2-medium-355M.pth"
# file_name = "gpt2-large-774M.pth"
# file_name = "gpt2-xl-1558M.pth"
weights_path = Path(__file__).resolve().parent / "llm_weights" / file_name

gpt = LLM(model_config)
checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
key_names = {
    "tok_emb": "token_embedding",
    "pos_emb": "position_embedding",
    "trf_blocks": "transformer_blocks",
    "att": "attention",
    "ff": "feed_forward_network",
}
state_dict = {}
for key, value in checkpoint.items():
    mapped_key = ".".join(key_names.get(part, part) for part in key.split("."))
    if mapped_key in state_dict:
        raise ValueError(f"Duplicate checkpoint key after conversion: {mapped_key}")
    state_dict[mapped_key] = value

gpt.load_state_dict(state_dict)
gpt.eval()


device = torch.device("mps")
gpt.to(device)

tokenizer = tiktoken.get_encoding("gpt2")

input_ids = text_to_token_ids("Hello how are you", tokenizer).to(device)
output_ids = generate(
    model=gpt,
    user_input=input_ids,
    max_new_tokens=50,
    context_size=model_config["context_length"],
    temperature=0.8,
    top_k=40,
)

print(token_ids_to_text(output_ids, tokenizer))
