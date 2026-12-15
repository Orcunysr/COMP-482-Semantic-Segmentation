import torch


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