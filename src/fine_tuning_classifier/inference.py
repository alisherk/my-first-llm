# now we can evaluate our model on example prompt
from pathlib import Path

import tiktoken
import torch
from torch import nn

from src.fine_tuning_classifier.spam_classifier import SpamClassifier
from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.small),
    "qkv_bias": True,
}


def classify_review(
    text: str,
    model: SpamClassifier,
    tokenizer: tiktoken.Encoding,
    device: torch.device | str,
    max_length=None,
):
    model.eval()

    input_ids = tokenizer.encode(text)
    supported_context_length = model.backbone.position_embedding.num_embeddings

    if max_length is None:
        max_length = supported_context_length
    elif max_length <= 0 or max_length > supported_context_length:
        raise ValueError(
            f"max_length must be between 1 and {supported_context_length}, got {max_length}"
        )

    input_ids = input_ids[:max_length]
    if not input_ids:
        raise ValueError("Classification input must contain at least one token")

    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(
        0
    )  # add batch dimension

    # Model inference
    with torch.no_grad():
        logits = model(input_tensor)
    predicted_label = torch.argmax(logits, dim=-1).item()

    # Return the classified result
    return "spam" if predicted_label == 1 else "not spam"


tokenizer = tiktoken.get_encoding("gpt2")

weights_path = Path(__file__).resolve().parent / "classifier_weights.pth"
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

backbone = LLM(model_config)
backbone.out_head = nn.Identity()
classifier = SpamClassifier(backbone, num_classes=2, pad_token_id=tokenizer.eot_token)
classifier.load_state_dict(
    torch.load(weights_path, map_location="cpu", weights_only=True)
)
classifier.to(device)
classifier.eval()

text = "Hello there. Can you please come for dinner tonight?"
print(classify_review(text, classifier, tokenizer, device))
