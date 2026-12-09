from pathlib import Path

import torch

from src.fine_tuning_classifier.classifier_adapter import classifier
from src.fine_tuning_classifier.eval_utils import (
    calculate_dataset_accuracy,
    calculate_loss_per_batch,
    calculate_loss_per_loader,
)
from src.fine_tuning_classifier.prep_data import train_loader, val_loader


def evaluate_model(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: str,
    eval_iter: int,
):
    model.eval()
    with torch.no_grad():
        train_loss = calculate_loss_per_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calculate_loss_per_loader(
            val_loader, model, device, num_batches=eval_iter
        )

    model.train()

    return train_loss, val_loss


def train_classifier(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()  # Set model to training mode

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # Reset loss gradients from previous batch iteration
            loss = calculate_loss_per_batch(input_batch, target_batch, model, device)
            loss.backward()  # Calculate loss gradients
            optimizer.step()  # Update model weights using loss gradients
            examples_seen += input_batch.shape[
                0
            ]  # New: track examples instead of tokens
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Epoch {epoch + 1} (Step {global_step:01d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )

        # Calculate accuracy after each epoch
        train_accuracy = calculate_dataset_accuracy(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calculate_dataset_accuracy(
            val_loader, model, device, num_batches=eval_iter
        )
        print(f"Training accuracy: {train_accuracy * 100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


torch.manual_seed(42)
optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3, weight_decay=0.1)
device = next(classifier.parameters()).device

train_classifier(
    classifier,
    train_loader,
    val_loader,
    optimizer,
    device=device,
    num_epochs=3,
    eval_freq=50,
    eval_iter=5,
)

# save the trained model
weights_path = Path(__file__).resolve().parent / "classifier_weights.pth"
torch.save(classifier.state_dict(), weights_path)
