from pathlib import Path

import tiktoken
import torch

from src.fine_tuning_instructions.prep_data import val_data
from src.fine_tuning_instructions.prep_data2 import format_as_alpaca
from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text

tokenizer = tiktoken.get_encoding("gpt2")

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.medium),
    "qkv_bias": True,
}


weights_path = Path(__file__).resolve().parent / "instruction_model_weights.pth"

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

instructions, _ = format_as_alpaca(val_data[0])

print("Instructions:", instructions)

input_ids = text_to_token_ids(
    instructions, tokenizer
).to(device)
output_ids = generate(
    model=model,
    user_input=input_ids,
    max_new_tokens=25,
    temperature=0.0,
    top_k=50,
    context_size=MODEL_CONFIG["context_length"],
)

print("------------- Output -------------")
print(token_ids_to_text(output_ids, tokenizer))
