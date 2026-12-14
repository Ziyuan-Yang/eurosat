"""Model definitions for the EuroSAT baselines and transfer-learning setups."""

import torch
from torch import nn

# Positions of Sentinel-2 B04 (red), B03 (green), and B02 (blue) in the
# 13-band order. ImageNet models take channels in red, green, blue order.
RGB_IN_13 = (3, 2, 1)


class SmallCNN(nn.Module):
    """Four-block convolutional baseline trained without pretraining."""

    def __init__(self, num_classes=10):
        super().__init__()
        layers = []
        for input_channels, output_channels in zip(
            (3, 32, 64, 128), (32, 64, 128, 256), strict=True
        ):
            layers += [
                nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, image):
        return self.head(self.features(image))


def expand_first_conv(model, channels=13, rgb_positions=RGB_IN_13):
    """Widen an ImageNet convolution from three to 13 input bands."""
    old = model.conv1
    new = nn.Conv2d(
        channels,
        old.out_channels,
        old.kernel_size,
        old.stride,
        old.padding,
        bias=False,
    )
    with torch.no_grad():
        weight = old.weight.mean(1, keepdim=True).repeat(1, channels, 1, 1)
        for rgb_index, band_index in enumerate(rgb_positions):
            weight[:, band_index] = old.weight[:, rgb_index]
        new.weight.copy_(weight * (3 / channels))
    model.conv1 = new


class ProjectedResNet(nn.Module):
    """A learnable 13-to-3 projection followed by an ImageNet ResNet-50."""

    def __init__(self, backbone, channels=13, rgb_positions=RGB_IN_13):
        super().__init__()
        self.project = nn.Conv2d(channels, 3, 1, bias=False)
        with torch.no_grad():
            self.project.weight.zero_()
            for rgb_index, band_index in enumerate(rgb_positions):
                self.project.weight[rgb_index, band_index] = 1
        self.backbone = backbone

    def forward(self, image):
        return self.backbone(self.project(image))


def imagenet_resnet50(num_classes, pretrained=True):
    import timm

    return timm.create_model(
        "resnet50", pretrained=pretrained, num_classes=num_classes
    )


def build_model(name, num_classes=10, pretrained=True):
    """Construct one of the model variants used in the experiments."""
    if name == "small_cnn":
        return SmallCNN(num_classes)
    if name == "resnet50_imagenet_rgb":
        return imagenet_resnet50(num_classes, pretrained)
    if name == "resnet50_imagenet_13":
        model = imagenet_resnet50(num_classes, pretrained)
        expand_first_conv(model)
        return model
    if name == "resnet50_imagenet_proj13":
        return ProjectedResNet(imagenet_resnet50(num_classes, pretrained))
    if name == "resnet50_satellite_13":
        from torchgeo.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.SENTINEL2_ALL_MOCO
        expected = [
            "B1",
            "B2",
            "B3",
            "B4",
            "B5",
            "B6",
            "B7",
            "B8",
            "B8a",
            "B9",
            "B10",
            "B11",
            "B12",
        ]
        if list(weights.meta["bands"]) != expected:
            raise RuntimeError(
                f"Unexpected pretrained band order: {weights.meta['bands']}"
            )
        if not pretrained:
            return resnet50(weights=None, num_classes=num_classes, in_chans=13)
        return resnet50(weights=weights, num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")
