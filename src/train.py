import csv
import os
import torch
from torch.utils.data import DataLoader, Subset

from dataset import get_datasets
from losses import LOSSES
from metrics import compute_metrics, confusion_matrix
from unet import UNet


def get_device():
    if torch.cuda.is_available():
        return "cuda"  # Colab
    if torch.backends.mps.is_available():
        return "mps"  # Mac
    return "cpu"


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0

    for image, mask in loader:
        image, mask = image.to(device), mask.to(device)
        logits = model(image)
        loss = loss_fn(logits, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0
    cm = torch.zeros(3, 3, dtype=torch.long)

    with torch.no_grad():
        for image, mask in loader:
            image, mask = image.to(device), mask.to(device)
            logits = model(image)
            loss = loss_fn(logits, mask)
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            cm += confusion_matrix(pred.cpu(), mask.cpu())

    return total_loss / len(loader), compute_metrics(cm)


def fit(name, model, loss_fn, train_loader, val_loader, epochs, device, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_miou = 0.0

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"{name}.csv")
    ckpt_path = os.path.join("checkpoints", f"{name}_best.pt")

    with open(log_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_miou"])

        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
            val_loss, val_metrics = evaluate(model, val_loader, loss_fn, device)
            val_miou = val_metrics["miou"].item()

            writer.writerow([epoch, train_loss, val_loss, val_miou])
            f.flush()

            if val_miou > best_miou:
                best_miou = val_miou
                torch.save(model.state_dict(), ckpt_path)

            print(
                f"[{name}] epoch {epoch}/{epochs} | "
                f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | val_mIoU: {val_miou:.4f}"
            )

    return best_miou


if __name__ == "__main__":
    # Sanity check: the model should be able to memorize 4 images
    torch.manual_seed(0)
    device = get_device()
    train, val, test = get_datasets()
    loader = DataLoader(Subset(val, range(4)), batch_size=4)

    model = UNet().to(device)
    loss_fn = LOSSES["ce_dice"]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(50):
        loss = train_one_epoch(model, loader, loss_fn, optimizer, device)
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}: loss {loss:.3f}")

    val_loss, metrics = evaluate(model, loader, loss_fn, device)
    print(f"after training: loss {val_loss:.3f}, mIoU {metrics['miou']:.3f}")