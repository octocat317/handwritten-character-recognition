import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Convert images into PyTorch tensors
# transform = transforms.ToTensor()
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Lambda(lambda img: img.transpose(1, 2))]
)

# Load training dataset
train_dataset = datasets.EMNIST(
    root="./data", split="balanced", train=True, download=True, transform=transform
)

# Load testing dataset
test_dataset = datasets.EMNIST(
    root="./data", split="balanced", train=False, download=True, transform=transform
)

print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))

# Inspect one sample
image, label = train_dataset[0]

print("Image shape:", image.shape)
print("Label:", label)
print("Pixel range:", image.min().item(), image.max().item())

# Display sample image
# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.axis("off")
# plt.show()

import random

# Display 25 randomly selected samples
fig, axes = plt.subplots(5, 5, figsize=(10, 10))

for ax in axes.flat:
    idx = random.randrange(len(train_dataset))
    image, label = train_dataset[idx]

    ax.imshow(image.squeeze(), cmap="gray")
    ax.set_title(f"Label: {label}")
    ax.axis("off")

plt.tight_layout()
plt.show()

from torch.utils.data import DataLoader

BATCH_SIZE = 128

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Training batches:", len(train_loader))
print("Testing batches:", len(test_loader))

print("\nNumber of classes:", len(train_dataset.classes))
print("Class mapping:")

for i, character in enumerate(train_dataset.classes):
    print(f"{i}: {character}")

images, labels = next(iter(train_loader))

print("\nBatch image shape:", images.shape)
print("Batch label shape:", labels.shape)
print("First 10 labels:", labels[:10])
