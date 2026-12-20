import torch
import torch.nn as nn


class CharacterCNN(nn.Module):
    def __init__(self, num_classes=47):
        super().__init__()

        self.features = nn.Sequential(
            # First convolution block
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Second convolution block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = CharacterCNN()

    dummy_input = torch.rand(1, 1, 28, 28)
    output = model(dummy_input)

    print("Output shape:", output.shape)
    print(model)
