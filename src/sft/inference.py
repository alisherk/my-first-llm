from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text

WEIGHTS_DIR = Path(__file__).resolve().parent
WEIGHTS = [
    WEIGHTS_DIR / "ali_net_phase_two_sft_weights.pth",
    WEIGHTS_DIR / "ali_net_phase_three_sft_weights.pth",
]
MAX_NEW_TOKENS = 250
PROMPTS = [
    "Hello! How are you today?",
    "What do you like to do for fun?",
    "Can you tell me a short joke?",
    # Includes earlier turns to test follow-ups
    ("My cat is named Luna.\n### Assistant:\nThat is a lovely name.\n"
    "### User:\nWhat is my cat's name?"),
]

tokenizer = tiktoken.get_encoding("gpt2")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = LLM(MODEL_CONFIG).to(device)
model.eval()

for weights in WEIGHTS:
    print(f"\n===== {weights.name} =====")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    for prompt in PROMPTS:
        text = f"### User:\n{prompt}\n### Assistant:\n"
        input_ids = text_to_token_ids(text, tokenizer).to(device)
        output_ids = generate(
            model=model,
            user_input=input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            context_size=MODEL_CONFIG["context_length"],
        )
        reply = token_ids_to_text(output_ids[:, input_ids.shape[1] :], tokenizer)
        print(f"\n{text}{reply}")
