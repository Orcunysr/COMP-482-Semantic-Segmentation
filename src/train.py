import csv
import os
import time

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


def train_one_epoch(model, loader, loss_fn, optimizer, device, scaler=None):
    model.train()
    total_loss = 0
    cm = torch.zeros(3, 3, dtype=torch.long)

    for image, mask in loader:
        image, mask = image.to(device), mask.to(device)
        # mixed precision: faster on the Colab GPU, off on other devices
        with torch.autocast("cuda", enabled=(device == "cuda")):
            logits = model(image)
        loss = loss_fn(logits.float(), mask)

        optimizer.zero_grad()
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item()
        # metric on the augmented training batches, for the learning curves
        cm += confusion_matrix(logits.argmax(dim=1).cpu(), mask.cpu())

    return total_loss / len(loader), compute_metrics(cm)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0
    cm = torch.zeros(3, 3, dtype=torch.long)

    with torch.no_grad():
        for image, mask in loader:
            image, mask = image.to(device), mask.to(device)
            with torch.autocast("cuda", enabled=(device == "cuda")):
                logits = model(image)
            loss = loss_fn(logits.float(), mask)
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            cm += confusion_matrix(pred.cpu(), mask.cpu())

    return total_loss / len(loader), compute_metrics(cm)


def fit(name, model, loss_fn, train_loader, val_loader, epochs, device, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    start_epoch = 1
    best_miou = 0.0
    history = []

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    log_path = f"logs/{name}.csv"
    best_path = f"checkpoints/{name}_best.pt"
    last_path = f"checkpoints/{name}_last.pt"

    # continue from the last epoch if this run was interrupted
    if os.path.exists(last_path):
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_miou = state["best_miou"]
        history = state["history"]
        print(f"[{name}] {state['epoch']} epochs already done")

    for epoch in range(start_epoch, epochs + 1):
        start = time.time()
        train_loss, train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scaler)
        val_loss, val_metrics = evaluate(model, val_loader, loss_fn, device)
        train_miou = train_metrics["miou"].item()
        val_miou = val_metrics["miou"].item()
        seconds = time.time() - start
        history.append([epoch, train_loss, val_loss, train_miou, val_miou, seconds])

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), best_path)

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_miou": best_miou,
            "history": history,
        }, last_path)

        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "train_miou", "val_miou", "seconds"])
            writer.writerows(history)

        print(
            f"[{name}] epoch {epoch}/{epochs} | train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | train_mIoU: {train_miou:.4f} | "
            f"val_mIoU: {val_miou:.4f} | {seconds:.0f} s"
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
        loss, _ = train_one_epoch(model, loader, loss_fn, optimizer, device)
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}: loss {loss:.3f}")

    val_loss, metrics = evaluate(model, loader, loss_fn, device)
    print(f"after training: loss {val_loss:.3f}, mIoU {metrics['miou']:.3f}")