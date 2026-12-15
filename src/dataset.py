import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

IMAGE_SIZE = 256
VAL_SIZE = 552  # 15% of the 3680 trainval images
SPLIT_SEED = 42  # fixed, so every model gets the same split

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


def get_datasets(root="data"):
    """Returns the train, validation and test datasets."""
    trainval = PetDataset("trainval", root)
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    order = torch.randperm(len(trainval), generator=generator).tolist()

    val = Subset(trainval, order[:VAL_SIZE])
    train = Subset(trainval, order[VAL_SIZE:])
    test = PetDataset("test", root)
    return train, val, test
