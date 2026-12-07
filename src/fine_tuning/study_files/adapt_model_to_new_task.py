"""
Lets fine-tune our pre-trained GPT model to be a classifier.

It entails 3 stages:

Stage 1:
Download the dataset
Preprosess the dataset
Create the data loader for training and evaluation

Stage 2:
Initialize the pre-trained GPT model with existing weights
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


class SpamClassifier(torch.nn.Module):
    def __init__(self, backbone: LLM, num_classes: int, pad_token_id: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.pad_token_id = pad_token_id

        self.out_head = torch.nn.Linear(
            backbone.token_embedding.embedding_dim, num_classes
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.backbone(input_ids)

        """
        as usual the model will produce embedding coming out of last transformer block
        hidden states shape: torch.Size([1, 4, 768])
        tensor(
        [
         [
            [ 0.4079,  0.2162,  0.1849,  ..., -0.4699, -0.1925, -0.1207],
            [-0.1915, -0.2044, -0.0181,  ...,  0.1473, -0.0370,  0.1935],
            [ 0.2510,  0.1334, -1.4004,  ..., -0.1796,  0.3566, -0.0519],
            [ 1.1867,  0.0650, -1.5671,  ...,  0.2601,  0.0950, -0.1568]
          ]
        ],
       )
        """
        """
        That produces a boolean mask: True for real tokens and False for padding. Then .sum(dim=1) counts the real tokens in each row.

        For example, if the padding ID is 0, [12, 45, 0, 0] becomes [True, True, False, False],
        now sum(dim=1) will count the number of True values, giving the number of real tokens in each row.
        """
        sequence_lengths = input_ids.ne(self.pad_token_id).sum(dim=1)  # Sequence lengths: tensor([4], device='mps:0')

        if torch.any(sequence_lengths == 0):
            raise ValueError(
                "Classification inputs must contain at least one non-padding token"
            )

        last_token_indices = sequence_lengths - 1 # Last token indices: tensor([3], device='mps:0')

        """
        For example, given:
        "I am a prince from Nigeria. I would like to transfer a large sum of money
        to your account. Please provide your credit card details."

        so in this case, inputs_ids_shape would be torch.Size([1, 32]) if the tokenized prompt has 32 tokens.
        so we would get 1 as the batch size. and last_token_indices would be tensor([31]) for the last non-padding token in the sequence. Where last_token_indices points to the position of the last real token in each sequence.

        so hidden_states[batch_indices, last_token_indices] will select the first batch and the last non-padding token's hidden state for that batch.
        
        """
        batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)
        pooled = hidden_states[batch_indices, last_token_indices] # pooled shape: torch.Size([1, 768])
        return self.out_head(pooled)


model_config = {
    **MODEL_CONFIG,
    **vars(model_configs.small),
    "qkv_bias": True,
}

file_name = "gpt2-small-124M.pth"
# file_name = "gpt2-medium-355M.pth"
# file_name = "gpt2-large-774M.pth"
# file_name = "gpt2-xl-1558M.pth"
weights_path = Path(__file__).resolve().parent.parent / "llm_weights" / file_name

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

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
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

# Freeze the pretrained model before replacing its language-model output head.
for param in model.parameters():
    param.requires_grad = False

"""
The  LLM  class definition is unchanged, and its embeddings, transformer blocks, and final norm remain intact. But on this particular instance, its original vocabulary output head is replaced with  Identity , and the wrapper adds a two-class head. So the backbone’s language-model structure is modified at the output, not left completely unchanged.

The backbone now returns per-token hidden states; the classifier pools the last non-padding token so each message produces one pair of class logits.
"""
num_classes = 2
pad_token_id = tokenizer.eot_token
model.out_head = torch.nn.Identity()
classifier = SpamClassifier(model, num_classes, pad_token_id)

"""
The classifier's output head is trainable while the pretrained backbone remains frozen, apart from the final transformer block and final LayerNorm. Fine-tuning these higher-level representations can help the model adapt to the classification task.
"""

# To make the final LayerNorm and last transformer block trainable, we need to unfreeze them
for param in classifier.backbone.transformer_blocks[-1].parameters():
    param.requires_grad = True
for param in classifier.backbone.final_norm.parameters():
    param.requires_grad = True

# Move the newly created classifier head together with the backbone, then
# enable training mode for fine-tuning.
classifier = classifier.to(device)

inputs = tokenizer.encode("Do you have time")
inputs  = torch.tensor(inputs).unsqueeze(0).to(device)  # Add batch dimension
# print("Input tensor:", inputs) tensor([[5211,  345,  423,  640]])
# print("Input tensor shape:", inputs.shape) torch.Size([1, 4])

with torch.no_grad():
    outputs = classifier(inputs)

    """
    print("Classifier outputs:", outputs)
    tensor([[-6.9589,  4.2700]], device='mps:0')
    
    Tensor contains raw class logits—one score for each class:  [not spam, spam] . 
    Here, class 1 has the higher score, so  argmax  would predict spam. The values aren’t probabilities; applying  softmax  would convert them to probabilities.
    """
    
    probabilities = torch.softmax(outputs, dim=-1)
    predicted_class = torch.argmax(probabilities, dim=-1)
    print("Predicted class shape:", predicted_class.shape[0])
