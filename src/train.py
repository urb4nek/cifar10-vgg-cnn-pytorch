# src/train.py

import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from model import VGG16_CIFAR
from dataset import get_dataloaders


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion,
    optimizer,
    device,
):
    """
    Trains the model for a single epoch.
    Returns average loss and accuracy.
    """
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def main():
    # --------------------
    # Configuration
    # --------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_epochs = 30          # change explicitly (a good range is from 10 to 20)
    batch_size = 128
    learning_rate = 1e-3

    # Output filenames
    checkpoint_name = f"vgg16_cifar10_{num_epochs}ep.pth"
    log_name = f"training_log_{num_epochs}ep.csv"

    # --------------------
    # Data
    # --------------------
    train_loader, _ = get_dataloaders(batch_size=batch_size)

    # --------------------
    # Model
    # --------------------
    model = VGG16_CIFAR(num_classes=10)
    model.to(device)

    # --------------------
    # Loss and optimizer
    # --------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --------------------
    # Training loop
    # --------------------
    history = []
    best_acc = 0.0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        history.append({
            "epoch": epoch + 1,
            "loss": train_loss,
            "accuracy": train_acc,
        })

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Loss: {train_loss:.4f} | "
            f"Accuracy: {train_acc:.4f}"
        )

        # Save best model
        if train_acc > best_acc:
            best_acc = train_acc
            torch.save(model.state_dict(), checkpoint_name)

    # --------------------
    # Save training log
    # --------------------
    with open(log_name, mode="w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "loss", "accuracy"]
        )
        writer.writeheader()
        writer.writerows(history)

    print(f"\nTraining finished.")
    print(f"Best accuracy: {best_acc:.4f}")
    print(f"Model saved as: {checkpoint_name}")
    print(f"Log saved as: {log_name}")


if __name__ == "__main__":
    main()
