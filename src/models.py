import segmentation_models_pytorch as smp
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50

from unet import UNet


class DeepLab(nn.Module):
    """torchvision DeepLabV3 returns a dict, we only need the "out" mask."""

    def __init__(self):
        super().__init__()
        self.model = deeplabv3_resnet50(weights=None, weights_backbone="DEFAULT", num_classes=3)

    def forward(self, x):
        return self.model(x)["out"]


def get_model(name):
    if name == "unet":
        return UNet()
    if name == "unet_noskip":
        return UNet(use_skip=False)
    if name == "resnet34_pretrained":
        return smp.Unet("resnet34", encoder_weights="imagenet", classes=3)
    if name == "resnet34_random":
        return smp.Unet("resnet34", encoder_weights=None, classes=3)
    if name == "deeplabv3":
        return DeepLab()
    raise ValueError(f"unknown model: {name}")
