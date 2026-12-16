import torch
import torch.nn.functional as F

BACKGROUND = 1  # class index of background in the trimap (0 = pet, 2 = boundary)
BOUNDARY = 2


def confusion_matrix(pred, mask, num_classes=3):
    pred = pred.flatten().long()
    mask = mask.flatten().long()
    idx = mask * num_classes + pred
    cm = torch.bincount(idx, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes)


def compute_metrics(cm, eps=1e-6):
    cm = cm.float()
    tp = cm.diag()
    true = cm.sum(dim=1)
    pred = cm.sum(dim=0)

    iou = tp / (true + pred - tp + eps)
    dice = (2.0 * tp) / (true + pred + eps)
    accuracy = tp.sum() / (cm.sum() + eps)

    return {
        "iou": iou,
        "miou": iou.mean(),
        "dice": dice.mean(),
        "accuracy": accuracy,
    }


def foreground(mask):
    """3-class trimap -> binary pet mask.

    The trimap boundary class lies on the pet outline, so it counts as pet,
    the same as in the segmentation_models_pytorch binary example.
    """
    return mask != BACKGROUND


def inner_band(fg, width):
    """Pixels of a binary mask [B, H, W] that are within `width` pixels of its edge."""
    # erosion = 1 - dilation of the complement; max pooling is a dilation
    outside = (~fg).float().unsqueeze(1)
    near_outside = F.max_pool2d(outside, 2 * width + 1, stride=1, padding=width)
    return fg & (near_outside.squeeze(1) > 0)


def binary_scores(pred, mask, width=3, eps=1e-6):
    """Per-image foreground IoU and boundary IoU for 3-class predictions [B, H, W].

    Boundary IoU (Cheng et al., 2021) compares only the bands of `width`
    pixels inside the edges of the predicted and the true pet masks.
    Pixels on the image border do not count as edges.

    fg_iou_core skips the pixels that the ground truth marks as boundary. A method
    without a boundary class (GrabCut) has to call them pet or background, and
    fg_iou counts every "background" there as an error, even on the true outline.
    """
    p, g = foreground(pred), foreground(mask)
    core = mask != BOUNDARY
    pb, gb = inner_band(p, width), inner_band(g, width)

    def iou(a, b):
        inter = (a & b).sum(dim=(1, 2)).float()
        union = (a | b).sum(dim=(1, 2)).float()
        return (inter + eps) / (union + eps)

    return {
        "fg_iou": iou(p, g),
        "fg_iou_core": iou(p & core, g & core),
        "boundary_iou": iou(pb, gb),
    }


if __name__ == "__main__":
    mask = torch.tensor([0, 0, 1, 2])
    pred = torch.tensor([0, 1, 1, 2])

    cm = confusion_matrix(pred, mask, num_classes=3)
    metrics = compute_metrics(cm)

    print("Confusion Matrix:\n", cm)
    print("IoU:", metrics["iou"].tolist())
    print("mIoU:", round(metrics["miou"].item(), 3))
    print("Dice:", round(metrics["dice"].item(), 3))
    print("Accuracy:", round(metrics["accuracy"].item(), 3))

    # a square pet, and the same square shifted by 2 pixels
    true = torch.ones(1, 64, 64, dtype=torch.long)
    true[:, 16:48, 16:48] = 0
    shifted = torch.roll(true, shifts=2, dims=2)
    scores = binary_scores(shifted, true, width=3)
    print("fg IoU:", round(scores["fg_iou"].item(), 3))              # high, the masks overlap a lot
    print("boundary IoU:", round(scores["boundary_iou"].item(), 3))  # much lower

    # a perfect outline drawn in the middle of a 4 px wide boundary band, without a boundary class
    trimap = torch.ones(1, 64, 64, dtype=torch.long)
    trimap[:, 14:50, 14:50] = 2
    trimap[:, 18:46, 18:46] = 0
    outline = torch.ones(1, 64, 64, dtype=torch.long)
    outline[:, 16:48, 16:48] = 0
    scores = binary_scores(outline, trimap)
    print("outline fg IoU:", round(scores["fg_iou"].item(), 3))            # punished for the band
    print("outline fg IoU core:", round(scores["fg_iou_core"].item(), 3))  # 1.0
