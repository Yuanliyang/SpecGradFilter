import torch
import torch.nn as nn
import torch.nn.functional as F


def GN(ch, groups=2):
    return nn.GroupNorm(groups, ch)

class VGGSmall(nn.Module):
    """
    A small VGG-like network for CIFAR-10/100.
    Now using GroupNorm instead of BatchNorm.
    """

    def __init__(self, num_classes=10, num_groups=2):
        super(VGGSmall, self).__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            GN(64, num_groups),                # GroupNorm
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            GN(64, num_groups),                # GroupNorm
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2, 2),    # 32 → 16

            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            GN(128, num_groups),               # GroupNorm
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            GN(128, num_groups),               # GroupNorm
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2, 2),    # 16 → 8

            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            GN(256, num_groups),               # GroupNorm
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            GN(256, num_groups),               # GroupNorm
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1))  # Output: 256 × 1 × 1
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
