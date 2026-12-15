import cv2
import numpy as np
import torch

from dataset import MEAN, STD
from metrics import BACKGROUND

PET = 0


def to_uint8(image):
    """Normalized tensor (3, H, W) -> uint8 BGR array (H, W, 3), which OpenCV expects."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    rgb = ((image * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    return np.ascontiguousarray(rgb[:, :, ::-1])


def grabcut(image, margin=0.05, iterations=5):
    """GrabCut (Rother et al., 2004) started from a fixed rectangle.

    Most pets are near the centre, so the rectangle is the whole image minus a
    margin on each side. No ground truth is used. Returns a mask with the same
    class ids as the trimap: 0 = pet, 1 = background (GrabCut has no boundary class).
    """
    bgr = to_uint8(image)
    h, w = bgr.shape[:2]
    rect = (int(margin * w), int(margin * h), int((1 - 2 * margin) * w), int((1 - 2 * margin) * h))

    gc_mask = np.zeros((h, w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, rect, bg_model, fg_model, iterations, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # happens when one of the colour models has too few pixels; call it all background
        return torch.full((h, w), BACKGROUND, dtype=torch.long)

    is_pet = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    return torch.from_numpy(np.where(is_pet, PET, BACKGROUND)).long()


if __name__ == "__main__":
    from metrics import binary_scores

    # synthetic test: a red disc on a noisy grey background
    rng = np.random.default_rng(0)
    rgb = np.full((128, 128, 3), 0.5) + rng.normal(0, 0.05, (128, 128, 3))
    yy, xx = np.mgrid[:128, :128]
    disc = (yy - 64) ** 2 + (xx - 64) ** 2 < 35 ** 2
    rgb[disc] = [0.8, 0.1, 0.1]

    image = (torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) - torch.tensor(MEAN).view(3, 1, 1))
    image = image / torch.tensor(STD).view(3, 1, 1)
    true = torch.from_numpy(np.where(disc, PET, BACKGROUND)).long()

    pred = grabcut(image)
    scores = binary_scores(pred[None], true[None])
    print("fg IoU:", round(scores["fg_iou"].item(), 3), "boundary IoU:", round(scores["boundary_iou"].item(), 3))
