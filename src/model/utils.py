import tiktoken
import torch

from src.model.main import GPTModel

tokenizer = tiktoken.get_encoding("gpt2")


def generate_text_simple(
    model: GPTModel, input: torch.Tensor, max_new_tokens: int, context_size: int
) -> torch.Tensor:
    for _ in range(max_new_tokens):
        safe_input = input[:, -context_size:]

        with torch.no_grad():
            logits = model(safe_input)

        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        next_token = torch.argmax(probas, dim=-1, keepdim=True)
        input = torch.cat([input, next_token], dim=1)

    return input


def text_to_token_ids(text: str, tokenizer: tiktoken.Encoding) -> torch.Tensor:
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: tiktoken.Encoding) -> str:
    token_ids = token_ids.squeeze(0).tolist()
    return tokenizer.decode(token_ids)
