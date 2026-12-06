import torch
from torch import nn
from torch.utils.data import DataLoader

from src.fine_tuning.classier_adapter import classifier
from src.fine_tuning.prep_data_loaders import test_loader, train_loader, val_loader

"""
to determine the accuracy of a model over a given data loader.
We apply the argmax-based preduction code to all examples in the dataset
and calculate the proportion of correct predictions.
"""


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
                logits = model(input_batch)[:, -1, :]
            predicted_labels = torch.argmax(logits, dim=-1)

            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break

    return correct_predictions / num_examples


# Lets use this function to determine the acciracies acrosss various datasets estimated from 10 batches each.
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
classifier = classifier.to(device)

train_accuracy = calculate_dataset_accuracy(
    train_loader, classifier, device, num_batches=10
)
val_accuracy = calculate_dataset_accuracy(
    val_loader, classifier, device, num_batches=10
)

print(f"Train Accuracy: {train_accuracy:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f}")

test_accuracy = calculate_dataset_accuracy(
    test_loader, classifier, device, num_batches=10
)
print(f"Test Accuracy: {test_accuracy:.4f}")
