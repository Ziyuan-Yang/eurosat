"""Small CNN and the three ResNet-50 initialization settings."""

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        layers = []
        for input_channels, output_channels in zip(
            (3, 32, 64, 128), (32, 64, 128, 256), strict=True
        ):
            layers += [
                nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels), nn.ReLU(), nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, image):
        return self.head(self.features(image))


def expand_first_conv(model, channels=13):
    old = model.conv1
    new = nn.Conv2d(
        channels, old.out_channels, old.kernel_size, old.stride,
        old.padding, bias=False,
    )
    with torch.no_grad():
        mean_filter = old.weight.mean(1, keepdim=True)
        new.weight.copy_(mean_filter.repeat(1, channels, 1, 1) * (3 / channels))
    model.conv1 = new


def build_model(name, num_classes=10):
    if name == "small_cnn":
        return SmallCNN(num_classes)
    if name in {"resnet50_imagenet_rgb", "resnet50_imagenet_13"}:
        import timm

        model = timm.create_model("resnet50", pretrained=True, num_classes=num_classes)
        if name.endswith("_13"):
            expand_first_conv(model)
        return model
    if name == "resnet50_satellite_13":
        from torchgeo.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.SENTINEL2_ALL_MOCO
        expected = [
            "B1", "B2", "B3", "B4", "B5", "B6", "B7",
            "B8", "B8a", "B9", "B10", "B11", "B12",
        ]
        if list(weights.meta["bands"]) != expected:
            raise RuntimeError(f"Unexpected pretrained band order: {weights.meta['bands']}")
        return resnet50(weights=weights, num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")
