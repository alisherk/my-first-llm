import torch
from torch import nn
from torch.utils.data import DataLoader

from src.fine_tuning_classifier.classifier_adapter import classifier
from src.fine_tuning_classifier.prep_data import test_loader, train_loader, val_loader


def calculate_dataset_accuracy(
    data_loader: DataLoader, model: nn.Module, device: str, num_batches=None
):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)

            predicted_labels = torch.argmax(logits, dim=-1)
            """
            Predicted labels: tensor([0, 0, 0, 1, 1, 1, 1, 0], device='mps:0')
               Target labels: tensor([0, 0, 0, 1, 1, 1, 1, 0], device='mps:0')
            number of examples so far: 40
            """

            num_examples += predicted_labels.shape[
                0
            ]  # collect the total number of examples seen so far
            correct_predictions += (predicted_labels == target_batch).sum().item()
            """
            Correct predictions: 39 
            number of examples so far: 40
            """
        else:
            break

    return (
        correct_predictions / num_examples
    )  # divide the number of correct predictions by the total number of examples to get accuracy


# Let's use this function to determine the accuracies across various datasets estimated from 10 batches each.
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
classifier = classifier.to(device)

train_accuracy = calculate_dataset_accuracy(
    train_loader, classifier, device, num_batches=10
)
val_accuracy = calculate_dataset_accuracy(
    val_loader, classifier, device, num_batches=10
)
test_accuracy = calculate_dataset_accuracy(
    test_loader, classifier, device, num_batches=10
)

"""
print(f"Train Accuracy: {train_accuracy:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

Train Accuracy: 0.5000
Validation Accuracy: 0.4625
Test Accuracy: 0.4125

As you can see prediction accuracies are near a random guess level, which would be 50% in this case, to improve the model's performance, we need to train for classification. 

Before we do so we need to define a loss function we can also use cross entropy loss for classification.

"""


def calculate_loss_per_batch(
    input_batch: torch.Tensor, target_batch: torch.Tensor, model: nn.Module, device: str
):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)

    return torch.nn.functional.cross_entropy(logits, target_batch)


def calculate_loss_per_loader(
    data_loader: DataLoader, model: nn.Module, device: str, num_batches=None
):
    total_loss = 0.0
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
            loss = calculate_loss_per_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break

    return total_loss / num_batches
