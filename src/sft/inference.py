from pathlib import Path

import tiktoken
import torch

from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text

tokenizer = tiktoken.get_encoding("gpt2")

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.small),
    "qkv_bias": True,
}


weights_path = Path(__file__).resolve().parent / "ali_net_phase_two_sft_weights.pth"

model = LLM(model_config)
model.load_state_dict(
    torch.load(weights_path, map_location="cpu", weights_only=True), strict=True
)

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)
model.eval()

user_message = "What are some commonly used graphs to show trends in data?"
prompt = f"### User:\n{user_message}\n### Assistant:\n"
input_ids = text_to_token_ids(prompt, tokenizer).to(device)
output_ids = generate(
    model=model,
    user_input=input_ids,
    max_new_tokens=250,
    temperature=0.7,
    top_k=50,
    context_size=MODEL_CONFIG["context_length"],
)

print("------------- Output -------------")
print(token_ids_to_text(output_ids[:, input_ids.shape[1]:], tokenizer))
