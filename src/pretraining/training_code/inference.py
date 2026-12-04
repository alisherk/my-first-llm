import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text

device = torch.device("mps")
tokenizer = tiktoken.get_encoding("gpt2")

model = LLM(MODEL_CONFIG).to(device)
name_of_checkpoint_file = "model_weights.pth"
model.load_state_dict(
    torch.load(name_of_checkpoint_file, map_location=device, weights_only=True)
)
model.eval()

input_ids = text_to_token_ids("A journey starts with one", tokenizer).to(device)
output_ids = generate(
    model=model,
    user_input=input_ids,
    max_new_tokens=50,
    temperature=0.8,
    top_k=50,
    context_size=MODEL_CONFIG["context_length"],
)
print(token_ids_to_text(output_ids, tokenizer))
