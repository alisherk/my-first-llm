from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text

device = torch.device("mps")
tokenizer = tiktoken.get_encoding("gpt2")

model = LLM(MODEL_CONFIG).to(device)
file_name= "alisher_net_phase_six_full_weights.pth"
file_path = Path(__file__).resolve().parent / file_name

model.load_state_dict(
    torch.load(file_path, map_location=device, weights_only=True)
)
model.eval()

input_ids = text_to_token_ids("What is the capital of France?", tokenizer).to(device)
output_ids = generate(
    model=model,
    user_input=input_ids,
    max_new_tokens=25,
    temperature=0.6,
    top_k=25,
    context_size=MODEL_CONFIG["context_length"],
)
print(token_ids_to_text(output_ids, tokenizer))
