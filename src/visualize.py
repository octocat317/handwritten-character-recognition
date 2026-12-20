import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from src.dataset import test_dataset
from src.model import CharacterCNN


# Load model
device = torch.device("cpu")

model = CharacterCNN(num_classes=47)
model.load_state_dict(torch.load("models/character_cnn.pth", map_location=device))
model.to(device)
model.eval()

test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

classes = test_dataset.classes
num_classes = len(classes)

# Generate predictions
confusion = np.zeros((num_classes, num_classes), dtype=int)

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        for actual, predicted in zip(labels, predictions):
            confusion[actual.item(), predicted.item()] += 1


# Plot normalized confusion matrix
row_totals = confusion.sum(axis=1, keepdims=True)
normalized = confusion / row_totals

plt.figure(figsize=(16, 14))
plt.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="Proportion")
plt.xticks(range(num_classes), classes, rotation=90, fontsize=7)
plt.yticks(range(num_classes), classes, fontsize=7)
plt.xlabel("Predicted character")
plt.ylabel("Actual character")
plt.title("EMNIST Balanced - Normalized Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
plt.close()


# Plot random sample predictions
rng = np.random.default_rng(42)
indices = rng.choice(len(test_dataset), size=25, replace=False)

fig, axes = plt.subplots(5, 5, figsize=(10, 11))

with torch.no_grad():
    for ax, index in zip(axes.flat, indices):
        image, actual = test_dataset[int(index)]

        output = model(image.unsqueeze(0))
        predicted = output.argmax(dim=1).item()

        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(
            f"Actual: {classes[actual]} | Pred: {classes[predicted]}",
            color="green" if actual == predicted else "red",
            fontsize=8,
        )
        ax.axis("off")

plt.suptitle("Sample Character Predictions")
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=200)
plt.close()

print("Visualizations saved successfully!")
