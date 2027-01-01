from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM
from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text

SFT_DIR = Path(__file__).resolve().parent
WEIGHTS = [
    SFT_DIR.parent / "model" / "llm_weights" / "gpt2-medium-355M.pth",
    SFT_DIR / "gpt2_medium_daily_dialog_weights.pth",
]
MAX_NEW_TOKENS = 100
PROMPTS = [
    "Hello! How are you today?",
    "What do you like to do for fun?",
    "Can you tell me a short joke?",
    # Includes earlier turns to test follow-ups
    ("My cat is named Luna.\n### Assistant:\nThat is a lovely name.\n"
    "### User:\nWhat is my cat's name?"),
]

# The original GPT-2 weights use different layer names than our model
KEY_NAMES = {
    "tok_emb": "token_embedding",
    "pos_emb": "position_embedding",
    "trf_blocks": "transformer_blocks",
    "att": "attention",
    "ff": "feed_forward_network",
}

tokenizer = tiktoken.get_encoding("gpt2")
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = LLM({**MODEL_CONFIG, **vars(model_configs.medium)}).to(device)
model.eval()

for weights in WEIGHTS:
    if not weights.is_file():
        print(f"\nSkipping {weights.name}: not found (train it with train_gen.py)")
        continue

    print(f"\n===== {weights.name} =====")
    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(
        {
            ".".join(KEY_NAMES.get(part, part) for part in key.split(".")): value
            for key, value in state_dict.items()
        }
    )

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
