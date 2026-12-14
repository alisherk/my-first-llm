# the main function for pre-training LLM

import tiktoken
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from src.model.config import MODEL_CONFIG
from src.model.main import LLM
from src.training.loss_utils import (
    calculate_batch_cross_entropy_loss,
    calculate_data_loader_loss,
    predict,
)
from src.training.text_utils import (
    generate,
    generate_text_simple,
    text_to_token_ids,
    token_ids_to_text,
)


def evaluate_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    eval_iter: int,
):
    model.eval()

    with torch.no_grad():
        train_loss = calculate_data_loader_loss(
            train_loader, model, device, num_batches=eval_iter
        )

        val_loss = calculate_data_loader_loss(
            val_loader, model, device, num_batches=eval_iter
        )

    model.train()

    return train_loss, val_loss


def generate_and_print_sample(
    model: nn.Module,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    start_context: str,
):
    model.eval()

    """
    we use the context size of the model's position embedding which is (1024, 768) which is a look-up table for positions up to 1024.

    There is no row 1024 in that table. PyTorch indexes positions with torch.arange(num_tokens, device=x.device). If num_tokens is 1025, requesting index 1024 raises an IndexError.

    It is just a safa way to access logits in the input sequence by taking the last `context_size` tokens.
    input = input[:, -context_size:]
    """
    context_size = model.position_embedding.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, input=encoded, max_new_tokens=50, context_size=context_size
        )

    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()


def train_model_simple(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer: tiktoken.Encoding,
):
    training_losses, validation_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()

            logits = predict(model, input_batch, device)
            loss = calculate_batch_cross_entropy_loss(logits, target_batch)
            loss.backward()

            optimizer.step()

            tokens_seen += input_batch.numel()

            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, validation_loader, device, eval_iter
                )

                training_losses.append(train_loss)
                validation_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                print(
                    f"Epoch {epoch}: Global step {global_step} train loss = {train_loss}, validation loss = {val_loss}"
                )

        generate_and_print_sample(model, tokenizer, device, start_context=start_context)

    return training_losses, validation_losses, track_tokens_seen


"""
weight_decay is a regularization hyperparameter that gently shrinks the model's weights on every training step so they do not grow overly large to memorize the training data.
lr * weight_decay * w
"""
if __name__ == "__main__":
    from src.training.study_files.model_evaluation_techniques import (
        trainining_data_loader,
        validation_data_loader,
    )

    torch.manual_seed(42)
    model = LLM(MODEL_CONFIG)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
    num_epochs = 2
    tokenizer = tiktoken.get_encoding("gpt2")

    """
    if we have 9 batches each epoch would process 9 training steps (forward and backward passes).
    so if our epoch is 2 then we would have 2 * 9 = 18 training steps in total.
    """

    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=trainining_data_loader,
        validation_loader=validation_data_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=5,
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer,
    )

"""
As we can see from below logs, our training loss improves while the validation loss remains unchanged after epoch 2, indicating overfitting.

When a 163M-parameter model overfits a 5,145-token dataset, the hidden states at the end of a prompt like "Every effort moves you" get shaped into a very specific emb_dim vector pattern that only occurs for that exact training passage,causing out_head to strongly favor the exact next word from your story rather than a general grammatical continuation.

When a 163M-parameter model trains for too many epochs on a ~5,145-token text, gradient descent tunes the weights so sharply around the training passages that the hidden states land in very specific regions of vector space.
Without variety and volume across your training data, the model cannot learn broad patterns that generalize to new text.

Epoch 0: train loss = 9.837327766418458, validation loss = 10.051867485046387
Epoch 0: train loss = 8.17168083190918, validation loss = 8.396608352661133
Every effort moves you, the,,,,, the,,, the,,,,,,, the, the,,, the,,,,, the, the,,,, the,, the,, the.    
Epoch 1: train loss = 6.762831592559815, validation loss = 7.109189033508301
Epoch 1: train loss = 6.117420673370361, validation loss = 6.656219482421875
Every effort moves you, the, and, and, and, and, the the, the, the, and, and, the, and, and, the, and, the, and, and, and, the, and, the, the, the,
Epoch 2: train loss = 5.748173713684082, validation loss = 6.472709655761719
Epoch 2: train loss = 5.485882949829102, validation loss = 6.4654316902160645
Every effort moves you the                                                 
Epoch 3: train loss = 5.469745254516601, validation loss = 6.488028526306152
Epoch 3: train loss = 4.63059549331665, validation loss = 6.448738098144531
Every effort moves you of the was to have, and of the of the of the fact, and of the of theI of theI of the fact. Gisburn.            "I.   
Epoch 4: train loss = 4.346171855926514, validation loss = 6.27567195892334
Every effort moves you, the fact.                                              
Epoch 5: train loss = 4.047963714599609, validation loss = 6.164699554443359
Epoch 5: train loss = 3.631909799575806, validation loss = 6.1545634269714355
Every effort moves you?"                           "I"I must.    "I didn't you know you know you know you know
Epoch 6: train loss = 2.7776402473449706, validation loss = 6.178908824920654
Epoch 6: train loss = 2.6513318061828612, validation loss = 6.201310157775879
Every effort moves you?"                                                 
Epoch 7: train loss = 2.0324237823486326, validation loss = 6.204822540283203
Epoch 7: train loss = 1.654485821723938, validation loss = 6.217111587524414
Every effort moves you?"  "I turned back to my work.".  "Oh, and his pictures."Oh
"""


token_ids = generate(
    model=model.to(device),
    user_input=text_to_token_ids("Every effort moves you", tokenizer).to(device),
    max_new_tokens=15,
    context_size=MODEL_CONFIG["context_length"],
    top_k=25,
    temperature=1.4,
)

"""
print("Output text:\n", token_ids_to_text(token_ids, tokenizer)) 
Output text:
 Every effort moves you to with me-- me was I-- of on of the't I Mrs
"""
# The recommended way in PyTorch is to save the model weights, the so-called state_dict by applying the torch.save function to the .state_dict() method:

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    },
    "model_and_optimizer.pth",
)
