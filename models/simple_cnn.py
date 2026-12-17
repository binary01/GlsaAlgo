import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """A stable CNN for CIFAR-style continual-learning experiments."""

    def __init__(self, num_classes=10):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))

        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.dropout = nn.Dropout(p=0.25)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, inputs):
        features = self.pool(F.relu(self.bn1(self.conv1(inputs))))
        features = self.pool(F.relu(self.bn2(self.conv2(features))))

        features = self.adaptive_pool(features)
        features = torch.flatten(features, start_dim=1)

        features = F.relu(self.fc1(features))
        features = self.dropout(features)

        return self.fc2(features)