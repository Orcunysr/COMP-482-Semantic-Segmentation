import torch
import torch.nn as nn
import torch.nn.functional as F

from metrics import foreground, inner_band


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


def edge_weights(mask, width=3, weight=5.0):
    """Per-pixel weights [B, H, W]: `weight` within `width` pixels of the pet edge
    (on either side), 1 everywhere else."""
    fg = foreground(mask)
    near_edge = inner_band(fg, width) | inner_band(~fg, width)
    return 1 + (weight - 1) * near_edge.float()


def boundary_ce_dice_loss(logits, mask):
    """CE + Dice, where the CE of pixels near the pet edge counts 5 times as much.

    Only the weighting differs from ce_dice_loss, so ce_dice is the control
    for our own hypothesis.
    """
    w = edge_weights(mask)
    ce = F.cross_entropy(logits, mask, reduction="none")
    return (w * ce).sum() / w.sum() + dice_loss(logits, mask)


LOSSES = {
    "ce": nn.CrossEntropyLoss(),
    "dice": dice_loss,
    "ce_dice": ce_dice_loss,
    "boundary_ce_dice": boundary_ce_dice_loss,
}


if __name__ == "__main__":
    mask = torch.randint(0, 3, (2, 64, 64))
    one_hot = F.one_hot(mask, num_classes=3).permute(0, 3, 1, 2).float()
    perfect = one_hot * 20
    wrong = -one_hot * 20

    for name, loss in LOSSES.items():
        print(name, "perfect:", loss(perfect, mask).item(), "wrong:", loss(wrong, mask).item())

    # a square pet: the weighted pixels should form a ring around its edge
    square = torch.ones(1, 32, 32, dtype=torch.long)
    square[:, 8:24, 8:24] = 0
    print((edge_weights(square)[0, 16] > 1).int().tolist())  # weighted pixels along the middle row
