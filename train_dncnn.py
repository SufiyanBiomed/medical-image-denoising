import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.data import PairedXrayDataset, make_patient_splits
from src.dncnn import DnCNN


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def epoch_loss(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total, count = 0.0, 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        target_residual = noisy - clean
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_train):
            _, predicted_residual = model(noisy)
            loss = criterion(predicted_residual, target_residual)
            if is_train:
                loss.backward()
                optimizer.step()
        total += loss.item() * noisy.size(0)
        count += noisy.size(0)
    return total / max(count, 1)


def main():
    parser = argparse.ArgumentParser(description="Train DnCNN using patient-wise splits.")
    parser.add_argument("--clean-dir", default="data/clean")
    parser.add_argument("--noisy-dir", default="data/lowdose_025")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=17)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint", default="checkpoints/best_dncnn.pth")
    parser.add_argument("--split-file", default="splits/dncnn_patient_split.json")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.image_size) < 1:
        parser.error("epochs, batch-size, and image-size must be positive.")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dataset = PairedXrayDataset(args.noisy_dir, args.clean_dir, args.image_size)
    indices, manifest = make_patient_splits(dataset, seed=args.seed)
    split_path = Path(args.split_file)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps({
        "seed": args.seed, "image_size": args.image_size,
        "splits": manifest
    }, indent=2), encoding="utf-8")

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(Subset(dataset, indices["train"]), shuffle=True, **loader_options)
    val_loader = DataLoader(Subset(dataset, indices["validation"]), shuffle=False, **loader_options)
    print(f"Images: {len(dataset)} | train: {len(indices['train'])} | "
          f"validation: {len(indices['validation'])} | test: {len(indices['test'])}")
    print("Patient split saved:", split_path)

    model = DnCNN(channels=args.channels, depth=args.depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    best = float("inf")
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = epoch_loss(model, train_loader, criterion, device, optimizer)
        val_loss = epoch_loss(model, val_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs} | train residual MSE {train_loss:.6f} "
              f"| val residual MSE {val_loss:.6f}")
        if val_loss < best:
            best = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation_residual_mse": val_loss,
                "channels": args.channels,
                "depth": args.depth,
                "image_size": args.image_size,
                "seed": args.seed,
                "model_name": "DnCNN",
            }, checkpoint_path)
            print("Saved best checkpoint:", checkpoint_path)

    print(f"Training complete. Best validation residual MSE: {best:.6f}")
    print("Test patients were not used for training or model selection.")


if __name__ == "__main__":
    main()
