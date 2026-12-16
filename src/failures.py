import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from metrics import foreground


def thin_share(fg, width=4):
    """Share of the pet [B, H, W] that is thinner than about 2 * width pixels (legs, tails, ears).

    Opening (erosion, then dilation) removes thin parts; we count what is gone.
    """
    k = 2 * width + 1
    x = fg.float().unsqueeze(1)
    eroded = 1 - F.max_pool2d(1 - x, k, stride=1, padding=width)
    opened = F.max_pool2d(eroded, k, stride=1, padding=width).squeeze(1) > 0
    return (fg & ~opened).sum(dim=(1, 2)) / fg.sum(dim=(1, 2)).clamp_min(1)


def describe_images(masks, preds, score, names, batch_size=256):
    """One row per test image: its score, what makes it hard, and what kind of error was made.

    masks, preds: [N, H, W] with the trimap classes, score: [N], names: image file names
    missed: pet pixels predicted as background / pet pixels
    extra: background pixels predicted as pet / pet pixels
    """
    rows = []
    for start in range(0, len(masks), batch_size):
        g = foreground(masks[start:start + batch_size])
        p = foreground(preds[start:start + batch_size])
        area = g.sum(dim=(1, 2)).clamp_min(1)
        rows.append(pd.DataFrame({
            "pet_share": g.float().mean(dim=(1, 2)).numpy(),
            "thin_share": thin_share(g).numpy(),
            "touches_border": (g[:, 0].any(1) | g[:, -1].any(1) | g[:, :, 0].any(1) | g[:, :, -1].any(1)).numpy(),
            # connectedComponents also counts the background
            "pet_parts": [cv2.connectedComponents(m.numpy().astype(np.uint8))[0] - 1 for m in g],
            "missed": ((g & ~p).sum(dim=(1, 2)) / area).numpy(),
            "extra": ((p & ~g).sum(dim=(1, 2)) / area).numpy(),
        }))
    table = pd.concat(rows, ignore_index=True)
    table.insert(0, "name", list(names))
    table.insert(1, "score", np.asarray(score))
    # in Oxford-IIIT Pet the file names of cats start with a capital letter
    table.insert(2, "species", ["cat" if n[0].isupper() else "dog" for n in table["name"]])
    return table


def group_scores(table):
    """Mean score, missed and extra for easy and hard groups of test images."""
    def thirds(column):
        ranks = table[column].rank(method="first")
        return pd.qcut(ranks, 3, labels=["low", "middle", "high"]).astype(str)

    groups = {
        "species": table["species"],
        "pet size": thirds("pet_share"),
        "thin parts": thirds("thin_share"),
        "touches image border": table["touches_border"].map({True: "yes", False: "no"}),
        "pet mask in several parts": (table["pet_parts"] > 1).map({True: "yes", False: "no"}),
    }
    parts = {}
    for name, group in groups.items():
        stats = table.groupby(group)[["score", "missed", "extra"]].mean()
        stats.insert(0, "images", table.groupby(group).size())
        order = [v for v in ["low", "middle", "high", "no", "yes", "cat", "dog"] if v in stats.index]
        parts[name] = stats.loc[order]
    return pd.concat(parts, names=["property", "group"])


if __name__ == "__main__":
    # image 0: a plain square pet, image 1: the same square with a 4 px thin tail that is missed
    masks = torch.ones(2, 64, 64, dtype=torch.long)
    masks[:, 20:44, 10:34] = 0
    preds = masks.clone()
    masks[1, 30:34, 34:60] = 0

    table = describe_images(masks, preds, torch.tensor([1.0, 0.8]), ["Bengal_1.jpg", "beagle_1.jpg"])
    print(table.round(3).to_string())
