import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

IMAGE_SIZE = 256

# ImageNet mean and std, because the pretrained encoders expect them
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class PetDataset(Dataset):
    """Returns an image (3, 256, 256) and a mask (256, 256).

    Mask classes: 0 = pet, 1 = background, 2 = boundary
    """

    def __init__(self, split, root="data"):
        self.data = OxfordIIITPet(root, split=split, target_types="segmentation", download=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        image, mask = self.data[i]
        size = [IMAGE_SIZE, IMAGE_SIZE]

        image = F.resize(image.convert("RGB"), size)
        # nearest keeps the labels as whole classes, bilinear would mix them
        mask = F.resize(mask, size, interpolation=InterpolationMode.NEAREST)

        image = F.normalize(F.to_tensor(image), MEAN, STD)
        mask = torch.from_numpy(np.array(mask)).long() - 1  # 1,2,3 -> 0,1,2
        return image, mask
