import torch.nn as nn
from torchvision import models


class SingleHeadResNet18(nn.Module):
    """
    Pretrained ResNet18 model with its initial layers frozen.

    Only layer4 and the final fully connected classifier are trainable.
    """

    def __init__(self, num_classes=10):
        super().__init__()

        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT,
        )

        # Freeze early feature-extraction layers.
        for name, parameter in backbone.named_parameters():
            trainable = "layer4" in name or "fc" in name
            parameter.requires_grad = trainable

        backbone.fc = nn.Linear(
            backbone.fc.in_features,
            num_classes,
        )

        self.backbone = backbone

    def forward(self, inputs):
        return self.backbone(inputs)