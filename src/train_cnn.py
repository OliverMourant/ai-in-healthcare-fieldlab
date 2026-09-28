"""
Baseline CNN training script, tuned for a team running on limited compute
(free-tier Colab/Kaggle GPU, or a personal laptop). See reports/cnn_compute_notes.md
for the reasoning behind each choice below.

Usage:
    python src/train_cnn.py --metadata data/raw/metadata.csv --images data/raw/images \
        --epochs 10 --batch-size 32 --image-size 224 --subsample 2000
"""
import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import models

from dataset import ClinicalImageDataset


def build_model(num_classes=2, pretrained=True, in_channels=1):
    # Transfer learning: start from ImageNet weights rather than training from
    # scratch. Cuts both the compute needed and the amount of data needed to
    # get a reasonable model — the single biggest lever for a small clinical
    # imaging dataset on limited compute.
    model = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    if in_channels != 3:
        # swap the first conv to accept grayscale (most CT/MRI/X-ray data is 1-channel)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=224,
                     help="Lower this (e.g. 128) first if you're hitting memory limits.")
    ap.add_argument("--subsample", type=int, default=None,
                     help="Cap dataset size for fast local prototyping before a full run.")
    ap.add_argument("--grad-accum-steps", type=int, default=1,
                     help="Simulate a larger batch size without more memory: "
                          "e.g. batch-size 16 * grad-accum-steps 4 = effective batch 64.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    dataset = ClinicalImageDataset(args.metadata, args.images, image_size=args.image_size)
    if args.subsample:
        dataset = torch.utils.data.Subset(dataset, range(min(args.subsample, len(dataset))))

    n_val = max(1, int(0.2 * len(dataset)))
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])

    # num_workers > 0 streams images from disk in parallel with GPU compute,
    # instead of loading everything into RAM up front.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=2, pin_memory=(device.type == "cuda"))

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Mixed precision: roughly halves GPU memory use and speeds up training on
    # any recent NVIDIA GPU, at negligible accuracy cost. No-op safely on CPU.
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels) / args.grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            running_loss += loss.item() * args.grad_accum_steps

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        print(f"epoch {epoch+1}/{args.epochs} | "
              f"train_loss={running_loss/len(train_loader):.4f} | "
              f"val_acc={correct/total:.3f} | "
              f"time={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
