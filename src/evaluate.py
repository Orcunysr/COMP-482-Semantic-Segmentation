import time

import torch

from metrics import binary_scores, compute_metrics, confusion_matrix


def predict(model, image, tta=False):
    """Class probabilities [B, 3, H, W]. With tta, average with the flipped image."""
    with torch.autocast("cuda", enabled=(image.device.type == "cuda")):
        probs = model(image).float().softmax(dim=1)
        if tta:
            flipped = model(image.flip(dims=[3])).float().softmax(dim=1)
            probs = (probs + flipped.flip(dims=[3])) / 2
    return probs


@torch.no_grad()
def test_model(model, loader, device, tta=False, band_width=3, post=None):
    """Runs the model once over the loader and returns every metric we report.

    Returns a dict with the 3-class metrics (from one confusion matrix over all
    pixels), mean foreground IoU and boundary IoU, and per-image scores that we
    use to pick good and bad examples. post(probs, image) can refine the
    probabilities before the argmax, for example with the CRF in crf.py.
    """
    model.eval()
    cm = torch.zeros(3, 3, dtype=torch.long)
    fg_iou, fg_iou_core, boundary_iou, preds = [], [], [], []

    for image, mask in loader:
        image = image.to(device)
        probs = predict(model, image, tta)
        if post is not None:
            probs = post(probs, image)
        pred = probs.argmax(dim=1).cpu()
        cm += confusion_matrix(pred, mask)
        scores = binary_scores(pred, mask, width=band_width)
        fg_iou.append(scores["fg_iou"])
        fg_iou_core.append(scores["fg_iou_core"])
        boundary_iou.append(scores["boundary_iou"])
        preds.append(pred.to(torch.uint8))  # 3669 x 256 x 256 bytes, about 240 MB

    results = compute_metrics(cm)
    results["per_image_fg_iou"] = torch.cat(fg_iou)
    results["per_image_boundary_iou"] = torch.cat(boundary_iou)
    results["fg_iou"] = results["per_image_fg_iou"].mean()
    results["fg_iou_core"] = torch.cat(fg_iou_core).mean()
    results["boundary_iou"] = results["per_image_boundary_iou"].mean()
    results["preds"] = torch.cat(preds)
    return results


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def inference_time(model, device, size=256, runs=50):
    """Milliseconds per image at batch size 1, after a warm-up."""
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)
    for _ in range(10):
        predict(model, x)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        predict(model, x)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000


def summary_row(name, results):
    """One flat row for the results table."""
    iou = results["iou"].tolist()
    return {
        "run": name,
        "miou": results["miou"].item(),
        "iou_pet": iou[0],
        "iou_background": iou[1],
        "iou_boundary": iou[2],
        "dice": results["dice"].item(),
        "accuracy": results["accuracy"].item(),
        "fg_iou": results["fg_iou"].item(),
        "fg_iou_core": results["fg_iou_core"].item(),
        "boundary_iou": results["boundary_iou"].item(),
    }


if __name__ == "__main__":
    from torch.utils.data import DataLoader, TensorDataset

    from unet import UNet

    # shape check on random data, no dataset needed
    images = torch.randn(4, 3, 64, 64)
    masks = torch.randint(0, 3, (4, 64, 64))
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    model = UNet()

    for tta in [False, True]:
        results = test_model(model, loader, "cpu", tta=tta)
        print("tta" if tta else "plain", summary_row("random", results))
    print("parameters:", count_parameters(model))
    print("ms per image (cpu):", round(inference_time(model, "cpu", size=64, runs=5), 1))
