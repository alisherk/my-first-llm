"""
In the following code, we demonstrate how to fine-tune a pre-trained GPT model using the classification fine tuning.

It entails 3 stages:
Stage 1:
Download the dataset
Preprosess the dataset
Create the data loader for training and evaluation

Stage 2:
Initialize the pre-trained GPT model with weights
Modify the model for fine-tuning
Implement evaluation metrics

Stage 3:
Fine-tune the model on the dataset
Evaluate the model's performance
Use the model on new data-set
"""

from pathlib import Path

import tiktoken
import torch

from src.model.config import MODEL_CONFIG, model_configs
from src.model.main import LLM
from src.training.text_utils import generate, text_to_token_ids

model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.small),
    "qkv_bias": True,
}

file_name = "gpt2-small-124M.pth"
# file_name = "gpt2-medium-355M.pth"
# file_name = "gpt2-large-774M.pth"
# file_name = "gpt2-xl-1558M.pth"
weights_path = Path(__file__).resolve().parent / "llm_weights" / file_name

model = LLM(model_config)
checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
key_names = {
    "tok_emb": "token_embedding",
    "pos_emb": "position_embedding",
    "trf_blocks": "transformer_blocks",
    "att": "attention",
    "ff": "feed_forward_network",
}
state_dict = {}
for key, value in checkpoint.items():
    mapped_key = ".".join(key_names.get(part, part) for part in key.split("."))
    if mapped_key in state_dict:
        raise ValueError(f"Duplicate checkpoint key after conversion: {mapped_key}")
    state_dict[mapped_key] = value

model.load_state_dict(state_dict)
model.eval()


device = torch.device("mps")
model.to(device)

tokenizer = tiktoken.get_encoding("gpt2")

prompt = (
    "Is the following text 'spam'? Answer with 'yes' or 'no':"
    " 'You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award.'"
)

input_ids = text_to_token_ids(prompt, tokenizer).to(device)
output_ids = generate(
    model=model,
    user_input=input_ids,
    max_new_tokens=50,
    context_size=model_config["context_length"],
    temperature=0.8,
    top_k=40,
)

"""
print(token_ids_to_text(output_ids, tokenizer))

The model's output:

"Is the following text 'spam'? Answer with 'yes' or 'no': 'You are a winner you have been specially selected to receive $1000 cash or a $2000 award.'If the recipient is not a winner, it means that they are not considered to be an eligible winner of the contest. When a 'winner' is not selected as a prize, the winner will receive $500 cash or $2000"

Obviously, it is strugling to follow our instructions accurately.
"""

"""
We must modify the pretrained LLM to prepare for classification fine-tuning. To do so, we will replace the original output layer, which maps the hidden representation to the vocab of 50257 with a smaller output layer that maps to 2 classes corresponding to '0(not spam)' and '1(spam)'.

Since the start with a pretrained LLM, it is not necessary to fine-tune all model layers. In neural network-based language models, the lower layers generally capture basic language structures and semantic information that are applicable across a wide range of tasks and datasets. Therefore, we can freeze these lower layers and only fine-tune the higher layers and the newly added classification head for our specific task. 
"""

# to get the model ready for classification, we first freeze all layers
for param in model.parameters():
    param.requires_grad = False

# new we add a classification head
num_classes = 2
model.out_head = torch.nn.Linear(model_config["emb_dim"], num_classes)

"""
This new model.out_head output layer has its requires_grad set to True by default, so it will be trainable while the rest of the model remains frozen. This allows us to fine-tune only the classification head for our specific task. Technically, training the output layer is suffecient. However, fine-tuning additional layers can noticeably improve performance by allowing the model to better adapt its higher-level representations to the classification task.
"""

# To make the final LayerNorm and last transformer block trainable, we need to unfreeze them
for param in model.transformer_blocks[-1].parameters():
    param.requires_grad = True
for param in model.final_norm.parameters():
    param.requires_grad = True