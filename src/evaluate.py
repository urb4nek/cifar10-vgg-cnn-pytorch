# src/evaluate.py

import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from model import VGG16_CIFAR
from dataset import get_dataloaders


def evaluate(
    model,
    dataloader,
    device,
):
    model.eval()  # puts the model in evaluation mode

    all_preds = []
    all_labels = []

    with torch.no_grad():  # disables gradient computation
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, dim=1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return all_labels, all_preds


def main():
    # --------------------
    # Configuration
    # --------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128

    # --------------------
    # Data
    # --------------------
    _, test_loader = get_dataloaders(batch_size=batch_size)

    # --------------------
    # Model
    # --------------------
    model = VGG16_CIFAR(num_classes=10)
    model.load_state_dict(torch.load("vgg16_cifar10.pth", map_location=device))
    model.to(device)

    # --------------------
    # Evaluation
    # --------------------
    labels, preds = evaluate(model, test_loader, device)

    cm = confusion_matrix(labels, preds)

    print("Confusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()
