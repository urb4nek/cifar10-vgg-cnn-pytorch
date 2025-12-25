# CIFAR-10 Image Classification with VGG-like CNN (PyTorch)

This repository contains a complete implementation and analysis of a
VGG-style convolutional neural network trained **from scratch** on the
CIFAR-10 dataset using PyTorch.

The project emphasizes:
- clean project structure
- reproducible experiments
- quantitative and qualitative evaluation
- interpretability of model errors

This is intended as a **technical portfolio project**, not a benchmark
optimization exercise.

---

## Dataset

- **CIFAR-10**
- 60,000 RGB images (32×32)
- 10 classes:
  Airplane, Automobile, Bird, Cat, Deer,
  Dog, Frog, Horse, Ship, Truck

---

## Model

- VGG-like CNN adapted for low-resolution images
- Stacked convolutional blocks:
  - Conv2D + ReLU
  - MaxPooling
- Fully connected classifier
- No pretrained weights

The architecture is intentionally simple to highlight fundamental CNN concepts.

---

## Training Setup

- Optimizer: Adam
- Loss function: CrossEntropyLoss
- Batch size: 128
- Learning rate: 1e-3
- Epoch configurations:
  - 10 epochs
  - 20 epochs
  - 30 epochs

Each experiment is logged and saved independently.

---

## Results

Training accuracy improves with the number of epochs, with diminishing returns
after 20 epochs.

Approximate results:

| Epochs | Training Accuracy |
|------|-------------------|
| 10   | ~0.73 |
| 20   | ~0.82 |
| 30   | ~0.84 |

Loss and accuracy curves are available in the analysis notebook.

---

## Analysis

The `notebooks/analysis.ipynb` notebook includes:

- Training curves (loss and accuracy)
- Comparison across epoch counts
- Confusion matrix
- Qualitative inspection of misclassified samples

Most remaining errors arise from visually similar classes and low-resolution
ambiguity inherent to CIFAR-10.

---

## Project Structure

```text
vgg-cifar10/
├── src/
│   ├── model.py
│   ├── dataset.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── analysis.ipynb
├── training_log_10ep.csv
├── training_log_20ep.csv
├── training_log_30ep.csv
├── vgg16_cifar10_10ep.pth
├── vgg16_cifar10_20ep.pth
├── vgg16_cifar10_30ep.pth
├── requirements.txt
└── README.md