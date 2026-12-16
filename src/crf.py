import torch
import torch.nn.functional as F

from dataset import STD


@torch.no_grad()
def crf(probs, image, weight=3.0, sigma_rgb=0.1, sigma_xy=3.0, radius=5, iterations=5):
    """Refines class probabilities so that similar neighbouring pixels get the same class.

    Mean-field inference of a CRF with a Potts model (Kraehenbuehl and Koltun, 2011).
    Every pixel is only connected to the pixels in a small window around it, as in
    ConvCRF (Teichmann and Cipolla, 2018), so it runs on the GPU without a CRF library.

    probs: [B, C, H, W] softmax output, image: [B, 3, H, W] normalized input image
    weight: how much the neighbours count compared with the network (0 = no change)
    sigma_rgb: colour difference (colours in [0, 1]) at which neighbours stop helping
    sigma_xy: the same for the distance in pixels
    """
    h, w = probs.shape[2:]
    # only colour differences are used, so the mean does not have to be added back
    rgb = image * torch.tensor(STD, device=image.device).view(1, 3, 1, 1)
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
               if (dy, dx) != (0, 0)]

    def neighbour(padded, dy, dx):
        """The value at (y + dy, x + dx) for every pixel (y, x)."""
        return padded[:, :, radius + dy:radius + dy + h, radius + dx:radius + dx + w]

    pad = (radius,) * 4
    rgb_padded = F.pad(rgb, pad)
    inside = F.pad(torch.ones_like(rgb[:, :1]), pad)  # 0 for neighbours outside the image

    # how similar every neighbour is: near in the image and near in colour
    kernels = []
    for dy, dx in offsets:
        colour = ((neighbour(rgb_padded, dy, dx) - rgb) ** 2).sum(dim=1, keepdim=True)
        distance = dy ** 2 + dx ** 2
        kernel = torch.exp(-colour / (2 * sigma_rgb ** 2) - distance / (2 * sigma_xy ** 2))
        kernels.append(kernel * neighbour(inside, dy, dx))
    total = sum(kernels) + 1e-6

    unary = probs.clamp_min(1e-6).log()
    q = probs
    for _ in range(iterations):
        q_padded = F.pad(q, pad)
        # weighted average of what the neighbours believe
        message = sum(k * neighbour(q_padded, dy, dx) for k, (dy, dx) in zip(kernels, offsets)) / total
        q = (unary + weight * message).softmax(dim=1)
    return q


if __name__ == "__main__":
    # synthetic test: a clear disc in the image, but a noisy prediction
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    true = ((yy - 32) ** 2 + (xx - 32) ** 2 >= 18 ** 2).long()[None]  # 0 = pet, 1 = background
    image = torch.randn(1, 3, 64, 64) * 0.2
    image[:, 0] += 2.0 * (true == 0)
    logits = F.one_hot(true, 3).permute(0, 3, 1, 2).float() + torch.randn(1, 3, 64, 64)
    probs = logits.softmax(dim=1)

    refined = crf(probs, image)
    print("accuracy before:", round((probs.argmax(1) == true).float().mean().item(), 3))
    print("accuracy after:", round((refined.argmax(1) == true).float().mean().item(), 3))
    print("probabilities sum to 1:", torch.allclose(refined.sum(dim=1), torch.ones(1, 64, 64)))
    print("weight 0 changes nothing:", torch.allclose(crf(probs, image, weight=0.0), probs, atol=1e-4))
