import tiktoken
import torch
from torch import nn
    
tokenizer = tiktoken.get_encoding("gpt2")


def generate(
    model: nn.Module,
    user_input: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
):
    for _ in range(max_new_tokens):
        safe_input = user_input[:, -context_size:]

        with torch.no_grad():
            logits = model(safe_input)

        logits = logits[:, -1, :]  # grab the last row and all columns (vocab logits)

        # New: Filter logits with top_k sampling
        if top_k is not None:
            # Keep only top_k values
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]

            logits = torch.where(
                logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits
            )

        # New: Apply temperature scaling
        if temperature > 0.0:
            logits = logits / temperature

            # New (not in book): numerical stability tip to get equivalent results on mps device
            # subtract rowwise max before softmax
            logits = logits - logits.max(dim=-1, keepdim=True).values

            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=-1)  # (batch_size, vocab_size)

            # Sample from the distribution
            predicted_token = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)

        # Otherwise same as before: get idx of the vocab entry with the highest logits value
        else:
            predicted_token = torch.argmax(
                logits, dim=-1, keepdim=True
            )  # (batch_size, 1)

        if (
            predicted_token == eos_id
        ):  # Stop generating early if end-of-sequence token is encountered and eos_id is specified
            break

        user_input = torch.cat((user_input, predicted_token), dim=1)

    return user_input


def generate_text_simple(
    model: nn.Module, input: torch.Tensor, max_new_tokens: int, context_size: int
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
