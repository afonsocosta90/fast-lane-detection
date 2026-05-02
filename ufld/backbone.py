import torch.nn as nn
import torchvision


_BACKBONES = {
    "18": torchvision.models.resnet18,
    "34": torchvision.models.resnet34,
    "50": torchvision.models.resnet50,
    "101": torchvision.models.resnet101,
    "152": torchvision.models.resnet152,
}


class ResNet(nn.Module):
    """ResNet feature extractor that returns the last three stages.

    `pretrained=False` here means *no torchvision ImageNet weights* — when we
    load the official UFLD checkpoint, all backbone weights are overwritten
    anyway, so downloading ImageNet weights would just waste bandwidth.
    """

    def __init__(self, layers="18"):
        super().__init__()
        if layers not in _BACKBONES:
            raise ValueError(f"Unsupported backbone '{layers}'. Choose one of {list(_BACKBONES)}.")

        model = _BACKBONES[layers](weights=None)
        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x2 = self.layer2(x)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x2, x3, x4
