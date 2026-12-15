import matplotlib.pyplot as plt
import torch
from dataset import MEAN, STD, get_datasets

train, val, test = get_datasets()

mean = torch.tensor(MEAN).view(3, 1, 1)
std = torch.tensor(STD).view(3, 1, 1)

fig, axes = plt.subplots(6, 3, figsize=(9, 18))

for i in range(6):
    image, mask = train[i]

    # 1. Normalize işlemini geri al ve [0, 1] aralığına kırp
    img = (image * std + mean).clamp(0, 1)

    # 2. (C, H, W) -> (H, W, C) boyut sırasına çevir ve NumPy'a aktar
    img_np = img.permute(1, 2, 0).detach().cpu().numpy()

    # Maske tek kanallı (H, W) veya (1, H, W) gelebilir; 2D yapalım
    if isinstance(mask, torch.Tensor):
        mask_np = mask.squeeze().detach().cpu().numpy()
    else:
        mask_np = mask.squeeze()

    # 3. axes[i, 0]: Orijinal görüntü
    axes[i, 0].imshow(img_np)
    axes[i, 0].set_title(f"Image {i}")
    axes[i, 0].axis("off")

    # 4. axes[i, 1]: Maske (vmin=0, vmax=2)
    axes[i, 1].imshow(mask_np, vmin=0, vmax=2)
    axes[i, 1].set_title(f"Mask {i}")
    axes[i, 1].axis("off")

    # 5. axes[i, 2]: Görüntü + üstüne maske (alpha=0.4)
    axes[i, 2].imshow(img_np)
    axes[i, 2].imshow(mask_np, vmin=0, vmax=2, alpha=0.4)
    axes[i, 2].set_title(f"Overlay {i}")
    axes[i, 2].axis("off")

plt.tight_layout()
plt.savefig("data_check.png")
plt.show()