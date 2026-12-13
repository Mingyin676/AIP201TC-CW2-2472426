"""An 18-layer residual network with names matching the published ResNet-18 weights."""
import hashlib
from pathlib import Path

import torch
from torch import nn

WEIGHT_FILE = "resnet18-f37072fd.pth"
WEIGHT_HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = None
        if stride != 1 or channels != in_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x):
        skip = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)) + skip)


class ResNet18(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self.stage(64, 64, 1)
        self.layer2 = self.stage(64, 128, 2)
        self.layer3 = self.stage(128, 256, 2)
        self.layer4 = self.stage(256, 512, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def stage(in_channels, channels, stride):
        return nn.Sequential(BasicBlock(in_channels, channels, stride), BasicBlock(channels, channels, 1))

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(self.avgpool(x).flatten(1))


def training_model(method, classes, weights_dir):
    model = ResNet18(classes)
    if method == "scratch":
        return model
    path = Path(weights_dir) / WEIGHT_FILE
    if method not in ("frozen", "finetune"):
        raise ValueError(f"Unknown training strategy: {method}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHT_HASH:
        raise ValueError(f"Unexpected ImageNet weights: {path}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    # Keep the same freshly initialised breed classifier for all three strategies.
    state["fc.weight"] = model.fc.weight.detach()
    state["fc.bias"] = model.fc.bias.detach()
    model.load_state_dict(state, strict=True)
    if method == "frozen":
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
    return model
