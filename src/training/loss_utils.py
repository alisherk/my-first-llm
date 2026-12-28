import torch
from torch.utils.data import DataLoader


def predict(
    model: torch.nn.Module,
    input_batch: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    return model(input_batch.to(device))


def calculate_batch_cross_entropy_loss(
    logits: torch.Tensor,
    target_batch: torch.Tensor,
) -> torch.Tensor:
    """Calculate cross entropy from [batch, sequence, vocab] logits and targets."""
    target_batch = target_batch.to(logits.device)
    logits_flat = logits.reshape(-1, logits.size(-1))
    target_batch_flat = target_batch.reshape(-1)

    return torch.nn.functional.cross_entropy(logits_flat, target_batch_flat)


def calculate_data_loader_loss(
    data_loader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    num_batches=None,
):
    total_loss = 0.0
    total_tokens = 0

    if num_batches is not None and num_batches <= 0:
        raise ValueError("num_batches must be positive")
    
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Reduce the number of batches to match the total number of batches in the data loader
        # if num_batches exceeds the number of batches in the data loader
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            batch_tokens = (target_batch != -100).sum().item()
            if batch_tokens == 0:
                continue
            logits = predict(model, input_batch, device)
            loss = calculate_batch_cross_entropy_loss(logits, target_batch)
            total_loss += loss.item() * batch_tokens
            total_tokens += batch_tokens
            del logits, loss
        else:
            break

    if total_tokens == 0:
        raise ValueError("No non-ignored target tokens in the selected batches")

    return total_loss / total_tokens
