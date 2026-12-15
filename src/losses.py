import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits, mask, eps=1e-6):
    probs = logits.softmax(dim=1)                                  # [B, 3, H, W]
    target = F.one_hot(mask, num_classes=3).permute(0, 3, 1, 2).float()  # [B, 3, H, W]

    # sum over batch, height and width -> one value per class
    intersection = (probs * target).sum(dim=(0, 2, 3))
    total = (probs + target).sum(dim=(0, 2, 3))

    dice = (2 * intersection + eps) / (total + eps)
    return 1 - dice.mean()


def ce_dice_loss(logits, mask):
    return F.cross_entropy(logits, mask) + dice_loss(logits, mask)


LOSSES = {
    "ce": nn.CrossEntropyLoss(),
    "dice": dice_loss,
    "ce_dice": ce_dice_loss,
}


if __name__ == "__main__":
    mask = torch.randint(0, 3, (2, 64, 64))
    one_hot = F.one_hot(mask, num_classes=3).permute(0, 3, 1, 2).float()
    perfect = one_hot * 20
    wrong = -one_hot * 20

    for name, loss in LOSSES.items():
        print(name, "perfect:", loss(perfect, mask).item(), "wrong:", loss(wrong, mask).item())