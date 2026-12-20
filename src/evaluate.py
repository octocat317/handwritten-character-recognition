import torch
from torch.utils.data import DataLoader
from src.dataset import test_dataset
from src.model import CharacterCNN

model = CharacterCNN()
model.load_state_dict(torch.load("models/character_cnn.pth", map_location="cpu"))
model.eval()

test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")
