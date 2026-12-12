import argparse
from pathlib import Path

import tiktoken
import torch

from src.fine_tuning_instructions.data_utils import format_as_alpaca, val_data
from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM
from src.training.text_utils import generate, text_to_token_ids, token_ids_to_text


def load_model(config: dict, weights_path: Path) -> LLM:
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found: {weights_path}. "
            "Run inference after training has finished saving it."
        )

    model = LLM(config)

    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True), strict=True
    )
    model.eval()
    return model


def main() -> None:
    model_config = {
        **MODEL_CONFIG,
        **vars(model_configs.medium),
        "qkv_bias": True,
    }
    weights_path = (
        Path(__file__).resolve().parent
        / "lora_fine_tuned_instruction_model_weights.pth"
    )
    model = load_model(model_config, weights_path)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model.to(device)

    tokenizer = tiktoken.get_encoding("gpt2")
    args = argparse.Namespace(instruction=val_data[12]["instruction"])
    prompt, _ = format_as_alpaca(
        {"instruction": args.instruction, "input": "", "output": ""}
    )
    prompt += "\n\n### Output:\n"
    input_ids = text_to_token_ids(prompt, tokenizer).to(device)
    output_ids = generate(
        model=model,
        user_input=input_ids,
        max_new_tokens=100,
        temperature=0.0,
        top_k=50,
        context_size=model_config["context_length"],
        eos_id=tokenizer.eot_token,
    )

    print(token_ids_to_text(output_ids, tokenizer))


if __name__ == "__main__":
    main()
