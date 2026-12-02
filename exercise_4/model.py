"""
Exercise 4: Effect of Model Width and Depth
PUSL3123 - AI and Machine Learning

Defines a configurable CNN architecture (`WidthDepthCNN`) and the six
experimental configurations (three width variations and three depth variations)
for controlled investigation on CIFAR-10.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn


class WidthDepthCNN(nn.Module):
    """
    Configurable Convolutional Neural Network for Width and Depth experiments.

    Architecture design:
      - Stage 1 (32x32 -> 16x16): `stage1_layers` Conv2d(3x3, pad=1)+ReLU layers, followed by MaxPool2d(2, 2).
      - Stage 2 (16x16 -> 8x8):   `stage2_layers` Conv2d(3x3, pad=1)+ReLU layers, followed by MaxPool2d(2, 2).
      - Classifier head:          Flatten -> Linear(last_channels * 8 * 8, num_classes).

    Keeping two MaxPool2d(2, 2) stages ensures every variation feeds an 8x8 spatial
    feature map to the linear classifier, isolating the effect of channel width and
    convolutional depth from spatial downsampling differences.
    """

    def __init__(
        self,
        stage1_channels: List[int],
        stage2_channels: List[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if not stage1_channels or not stage2_channels:
            raise ValueError("Both stage1_channels and stage2_channels must be non-empty.")

        layers: List[nn.Module] = []
        in_ch = 3

        # Stage 1: spatial resolution 32x32 -> 16x16
        for out_ch in stage1_channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1))
            layers.append(nn.ReLU())
            in_ch = out_ch
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        # Stage 2: spatial resolution 16x16 -> 8x8
        for out_ch in stage2_channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1))
            layers.append(nn.ReLU())
            in_ch = out_ch
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        self.features = nn.Sequential(*layers)
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(in_ch * 8 * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        return self.classifier(x)


EXPERIMENT_CONFIGS: List[Dict] = [
    # --- Width Study (Fixed depth: 2 Conv + 1 FC = 3 trainable layers) ---
    {
        "key": "width_narrow",
        "label": "Width 1: Narrow (8-16)",
        "group": "width",
        "level": "Narrow (8, 16)",
        "stage1_channels": [8],
        "stage2_channels": [16],
        "conv_layers": 2,
        "trainable_layers": 3,
    },
    {
        "key": "width_medium",
        "label": "Width 2: Medium (16-32)",
        "group": "width",
        "level": "Medium (16, 32)",
        "stage1_channels": [16],
        "stage2_channels": [32],
        "conv_layers": 2,
        "trainable_layers": 3,
    },
    {
        "key": "width_wide",
        "label": "Width 3: Wide (32-64)",
        "group": "width",
        "level": "Wide (32, 64)",
        "stage1_channels": [32],
        "stage2_channels": [64],
        "conv_layers": 2,
        "trainable_layers": 3,
    },
    # --- Depth Study (Fixed width: 32 kernels per conv layer) ---
    {
        "key": "depth_2",
        "label": "Depth 1: Shallow (2 Conv)",
        "group": "depth",
        "level": "2 Conv Layers",
        "stage1_channels": [32],
        "stage2_channels": [32],
        "conv_layers": 2,
        "trainable_layers": 3,
    },
    {
        "key": "depth_3",
        "label": "Depth 2: Medium (3 Conv)",
        "group": "depth",
        "level": "3 Conv Layers",
        "stage1_channels": [32],
        "stage2_channels": [32, 32],
        "conv_layers": 3,
        "trainable_layers": 4,
    },
    {
        "key": "depth_4",
        "label": "Depth 3: Deep (4 Conv)",
        "group": "depth",
        "level": "4 Conv Layers",
        "stage1_channels": [32, 32],
        "stage2_channels": [32, 32],
        "conv_layers": 4,
        "trainable_layers": 5,
    },
]


def build_model(config: Dict, num_classes: int = 10) -> WidthDepthCNN:
    """Instantiate a WidthDepthCNN from an experiment configuration dict."""
    return WidthDepthCNN(
        stage1_channels=config["stage1_channels"],
        stage2_channels=config["stage2_channels"],
        num_classes=num_classes,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(2, 3, 32, 32)
    for cfg in EXPERIMENT_CONFIGS:
        m = build_model(cfg)
        out = m(x)
        params = count_trainable_parameters(m)
        print(
            f"{cfg['label']:28s} | Conv: {cfg['conv_layers']} | "
            f"Trainable: {cfg['trainable_layers']} | Params: {params:>7,} | Out: {tuple(out.shape)}"
        )
