"""Four-block eye-state CNN trained from random initialization."""
from torch import nn


class CustomEyeCNN(nn.Module):
    """Classify RGB eye crops (N, 3, 64, 64) into Closed=0 / Open=1 logits."""

    def __init__(self, in_channels: int = 3, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        if in_channels < 1 or num_classes != 2:
            raise ValueError("Expected positive in_channels and exactly two classes")
        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(in_channels, 32), block(32, 64),
                                       block(64, 128), block(128, 256),
                                       nn.AdaptiveAvgPool2d((1, 1)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(256, 128),
                                        nn.ReLU(inplace=True), nn.Dropout(dropout),
                                        nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))
