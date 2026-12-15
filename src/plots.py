import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from classical import to_uint8

BLUE, ORANGE = "#257de0", "#f47230"  # first two colours of a colourblind-safe palette
GRID = "#e0e0e0"


def _style(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def learning_curves(runs, log_dir="logs", path=None):
    """Loss and mIoU versus epoch, train (solid) and validation (dashed), one row per run."""
    fig, axes = plt.subplots(len(runs), 2, figsize=(9, 2.6 * len(runs)), squeeze=False)

    for row, run in enumerate(runs):
        log = pd.read_csv(f"{log_dir}/{run}.csv")
        loss_ax, miou_ax = axes[row]

        loss_ax.plot(log.epoch, log.train_loss, color=BLUE, lw=2, label="train")
        loss_ax.plot(log.epoch, log.val_loss, color=ORANGE, lw=2, ls="--", label="validation")
        if "train_miou" in log:  # logs written before train mIoU was added do not have it
            miou_ax.plot(log.epoch, log.train_miou, color=BLUE, lw=2, label="train")
        miou_ax.plot(log.epoch, log.val_miou, color=ORANGE, lw=2, ls="--", label="validation")

        loss_ax.set_ylabel(f"{run}\nloss", fontsize=8)
        miou_ax.set_ylabel("mIoU")
        for ax in (loss_ax, miou_ax):
            _style(ax)
            ax.set_xlabel("epoch")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_title("Loss")
    axes[0, 1].set_title("Mean IoU (3 classes)")

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def mean_std_table(rows, group):
    """rows: list of dicts from evaluate.summary_row, plus a `group` key.
    Returns a table with 'mean ± std' strings, one line per group (e.g. per model)."""
    df = pd.DataFrame(rows).drop(columns="run")
    stats = df.groupby(group).agg(["mean", "std", "count"])
    out = pd.DataFrame(index=stats.index)
    for col in df.columns.drop(group):
        mean, std, n = stats[col]["mean"], stats[col]["std"], stats[col]["count"]
        out[col] = [f"{m:.3f} ± {s:.3f}" if c > 1 else f"{m:.3f}" for m, s, c in zip(mean, std, n)]
    return out


# overlay colours per trimap class: pet, background (not drawn), boundary
CLASS_COLOURS = np.array([[0x25, 0x7d, 0xe0], [0, 0, 0], [0xf4, 0x72, 0x30]]) / 255


def overlay(rgb, mask, alpha=0.45):
    """rgb: float (H, W, 3) in [0, 1]; mask: (H, W) with 0 pet, 1 background, 2 boundary."""
    mask = np.asarray(mask)
    out = rgb.copy()
    drawn = mask != 1
    out[drawn] = (1 - alpha) * rgb[drawn] + alpha * CLASS_COLOURS[mask[drawn]]
    return out


def show_cases(dataset, indices, preds, scores=None, path=None, titles=None):
    """One row per test image: image, ground truth, then one column per model.

    preds: {model name: uint8 tensor [N, H, W]} predictions for the whole dataset
    scores: {model name: per-image boundary IoU tensor [N]}, written above each mask
    """
    names = list(preds)
    cols = 2 + len(names)
    fig, axes = plt.subplots(len(indices), cols, figsize=(2.2 * cols, 2.3 * len(indices)), squeeze=False)

    for row, i in enumerate(indices):
        image, mask = dataset[i]
        rgb = to_uint8(image)[:, :, ::-1] / 255.0
        panels = [("image", rgb), ("ground truth", overlay(rgb, mask))]
        for name in names:
            title = name
            if scores is not None:
                title += f"\nbIoU {scores[name][i]:.2f}"
            panels.append((title, overlay(rgb, preds[name][i].long())))

        for col, (title, picture) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(picture)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0 or col >= 2:
                ax.set_title(title, fontsize=8)
        label = titles[row] if titles else f"test #{i}"
        axes[row, 0].set_ylabel(label, fontsize=8)

    fig.text(0.5, 0.0, "blue = pet, orange = boundary, no colour = background", ha="center", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def best_and_worst(per_image_score, k=4):
    """Indices of the k highest and k lowest scoring test images."""
    order = torch.argsort(per_image_score)
    return order[-k:].flip(0).tolist(), order[:k].tolist()
