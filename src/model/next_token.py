import tiktoken
import torch

from src.model.config import MODEL_CONFIG
from src.model.main import GPTModel

torch.manual_seed(42)
model = GPTModel(MODEL_CONFIG)

tokenizer = tiktoken.get_encoding("gpt2")
batch = []
text1 = "Every effort moves you"
text2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(text1)))
batch.append(torch.tensor(tokenizer.encode(text2)))
batch = torch.stack(batch)
"""
batch tensor([[6109, 3626, 6100,  345], [6109, 1110, 6622,  257]])
"""
logits = model(batch)  # torch.Size([2, 4, 50257]) 
"""
Because GPT is an autoregressive (next-token prediction) model, the output tensor of shape [2, 4, 50257] gives you predictions at every single position in the sequence, though you only care about the final position when generating new text.

• 2 (Batch Size): Your two input sequences (text1 and text2).

• 4 (Sequence Length): The 4 input tokens per sequence. Each position outputs a prediction for the token immediately following it:
	• Position 0 ("Every") → predicts position 1 ("effort")
	• Position 1 ("effort") → predicts position 2 ("moves")
	• Position 2 ("moves") → predicts position 3 ("you")
	• Position 3 ("you") → predicts position 4 (the brand-new next token)
"""

def generate_text_simple(model: GPTModel, input: torch.Tensor, max_new_tokens: int, context_size: int) -> torch.Tensor: 
    for _ in range(max_new_tokens):
        safe_input = input[:, -context_size:] # select the last `context_size` tokens

        with torch.no_grad():
            logits = model(safe_input)

        logits = logits[:, -1, :] # select the last vector corresponding to the next token prediction
        probas = torch.softmax(logits, dim=-1) # convert logits to probabilities for the next token prediction
        next_token = torch.argmax(probas, dim=-1, keepdim=True) # select the token with the highest probability as the next token
        input = torch.cat([input, next_token], dim=1) # append the predicted next token to the sequence
           
    return input

start_context = "Hello, I am"
encoded_text = tokenizer.encode(start_context) #[15496, 11, 314, 716] 
encoded_tensor = torch.tensor(encoded_text).unsqueeze(0)  # Add batch dimension from ([15496,    11,   314,   716]) -> ([[15496,    11,   314,   716]])

model.eval() # disable dropout as we are not training the model
out = generate_text_simple(model, encoded_tensor, max_new_tokens=6, context_size=MODEL_CONFIG["context_length"])
"""
out length: torch.Size([1, 10])
tensor([[15496,    11,   314,   716, 47981, 43145,  7508, 43085, 18786,   597]])
"""
decoded_text = tokenizer.decode(out.squeeze(0).tolist())
"""
Hello, I am ShinraXXX infolicense financially any
"""

print(decoded_text)