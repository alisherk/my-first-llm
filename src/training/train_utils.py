import math
from collections.abc import Callable

import tiktoken
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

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
    eos_id: int | None = None,
):
    model.eval()
    
    context_size = model.position_embedding.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    with torch.no_grad():
        if eos_id is None:
            token_ids = generate_text_simple(
                model=model, input=encoded, max_new_tokens=50, context_size=context_size
            )
        else:
            token_ids = generate(
                model=model, user_input=encoded, max_new_tokens=50,
                context_size=context_size, eos_id=eos_id,
            )

    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()


def train_model(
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
    initial_lr: float,
    peak_lr: float,
    warmup_steps: int,
    sample_eos_id: int | None = None,
    step_callback: Callable[[int], None] | None = None,
    start_step: int = 0,
    train_eval_loader: DataLoader | None = None,
):
    if start_step < 0 or start_step > num_epochs * len(train_loader):
        raise ValueError("start_step is outside the training run")
    training_losses, validation_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = start_step - 1
    skipped_steps = 0

    # Each epoch contains roughly 409K batched linear-layer operations and 5,597 optimizer steps.
    # These estimates depend on the number of batches and the model architecture.
    # "Batched" means two sequences are processed together in a single batch.
    for epoch in range(num_epochs):
        if (epoch + 1) * len(train_loader) <= start_step:
            skipped_steps += len(train_loader)
            continue
        model.train()

        for input_batch, target_batch in train_loader:
            if skipped_steps < start_step:
                skipped_steps += 1
                continue
            global_step += 1
            if warmup_steps > 0 and global_step < warmup_steps:
                lr = initial_lr + (peak_lr - initial_lr) * global_step / warmup_steps

            else:
                progress = (global_step - warmup_steps) / (num_epochs * len(train_loader) - warmup_steps)
                
                lr = initial_lr + 0.5 * (peak_lr - initial_lr) * (1 + math.cos(math.pi * progress))


            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad()

            logits = predict(model, input_batch, device)
            
            loss = calculate_batch_cross_entropy_loss(logits, target_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            tokens_seen += input_batch.numel() # if batch shape is [2, 256], this would add 512 tokens seen
            del logits, loss

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model,
                    train_eval_loader if train_eval_loader is not None else train_loader,
                    validation_loader,
                    device,
                    eval_iter,
                )

                training_losses.append(train_loss)
                validation_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                print(
                    f"Epoch {epoch}: Global step {global_step}, train loss = {train_loss}, validation loss = {val_loss}"
                )

            if step_callback is not None:
                step_callback(global_step + 1)

        generate_and_print_sample(
            model, tokenizer, device, start_context=start_context, eos_id=sample_eos_id
        )

    return training_losses, validation_losses, track_tokens_seen
