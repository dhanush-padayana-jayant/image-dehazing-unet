"""Single-image dehazing with a U-Net (PyTorch).

Trains a U-Net that maps a hazy image to its clear counterpart using an MSE loss,
then reports a held-out test loss and saves a hazy / ground-truth / dehazed figure.

Dataset: "Hazy Clear Dataset" on Kaggle (pulavendranselvaraj/hazy-clear-dataset).
Expected layout:  <data_dir>/input/hazy/*.png   and   <data_dir>/input/clear/*.png
Hazy and clear images are paired by the number in their file names.

Usage:
    python dehaze_unet.py --data_dir dataset --epochs 20
"""
import argparse
import os
import re

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        # Encoder
        self.encoder1 = self.conv_block(in_channels, 64)
        self.encoder2 = self.conv_block(64, 128)
        self.encoder3 = self.conv_block(128, 256)
        self.encoder4 = self.conv_block(256, 512)
        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)
        # Decoder (inputs include the skip connections)
        self.decoder4 = self.upconv_block(1024, 512)
        self.decoder3 = self.upconv_block(1024, 256)
        self.decoder2 = self.upconv_block(512, 128)
        self.decoder1 = self.upconv_block(256, 64)
        self.final_conv = nn.Conv2d(128, out_channels, kernel_size=1)

    @staticmethod
    def conv_block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def upconv_block(in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        pool = nn.MaxPool2d(kernel_size=2)
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(pool(enc1))
        enc3 = self.encoder3(pool(enc2))
        enc4 = self.encoder4(pool(enc3))
        bottleneck = self.bottleneck(pool(enc4))

        dec4 = torch.cat((self.decoder4(bottleneck), enc4), dim=1)
        dec3 = torch.cat((self.decoder3(dec4), enc3), dim=1)
        dec2 = torch.cat((self.decoder2(dec3), enc2), dim=1)
        dec1 = torch.cat((self.decoder1(dec2), enc1), dim=1)
        return self.final_conv(dec1)


class DehazingDataset(Dataset):
    """Pairs hazy and clear images by the number in their file names."""

    def __init__(self, hazy_dir, clean_dir, transform=None):
        def index(folder):
            files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png"))]
            return {self.number(f): f for f in files if self.number(f) is not None}

        hazy_map, clean_map = index(hazy_dir), index(clean_dir)
        keys = sorted(set(hazy_map) & set(clean_map), key=int)
        if not keys:
            raise ValueError("No matching hazy/clear pairs found.")
        self.hazy = [os.path.join(hazy_dir, hazy_map[k]) for k in keys]
        self.clean = [os.path.join(clean_dir, clean_map[k]) for k in keys]
        self.transform = transform

    @staticmethod
    def number(filename):
        match = re.search(r"\d+", filename)
        return match.group(0) if match else None

    def __len__(self):
        return len(self.hazy)

    def __getitem__(self, idx):
        hazy = Image.open(self.hazy[idx]).convert("RGB")
        clean = Image.open(self.clean[idx]).convert("RGB")
        if self.transform:
            hazy, clean = self.transform(hazy), self.transform(clean)
        return hazy, clean


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for hazy, clean in loader:
            hazy, clean = hazy.to(device), clean.to(device)
            if training:
                optimizer.zero_grad()
            loss = criterion(model(hazy), clean)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def save_samples(model, loader, device, path, n=5):
    model.eval()
    hazy, clean = next(iter(loader))
    n = min(n, hazy.size(0))
    with torch.no_grad():
        out = model(hazy.to(device)).cpu().clamp(0, 1)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for i in range(n):
        for ax, img, title in zip(
            axes[i], (hazy[i], clean[i], out[i]), ("Hazy", "Clear (ground truth)", "Dehazed")
        ):
            ax.imshow(img.permute(1, 2, 0).numpy())
            ax.set_title(title)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    print(f"Saved sample figure to {path}")


def main():
    p = argparse.ArgumentParser(description="Train a U-Net for image dehazing.")
    p.add_argument("--data_dir", default="dataset", help="folder containing input/hazy and input/clear")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--size", type=int, default=256, help="images are resized to size x size")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.out_dir, exist_ok=True)

    tfm = transforms.Compose([transforms.Resize((args.size, args.size)), transforms.ToTensor()])
    data = DehazingDataset(
        os.path.join(args.data_dir, "input", "hazy"),
        os.path.join(args.data_dir, "input", "clear"),
        tfm,
    )
    n_train = int(0.8 * len(data))
    n_val = int(0.1 * len(data))
    splits = random_split(
        data,
        [n_train, n_val, len(data) - n_train - n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_set, val_set, test_set = splits
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    test_loader = DataLoader(test_set, batch_size=args.batch_size)
    print(f"Pairs: {len(data)} (train {len(train_set)}, val {len(val_set)}, test {len(test_set)})")

    model = UNet().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs}  train MSE {tr:.4f}  val MSE {va:.4f}")

    print(f"Test MSE: {run_epoch(model, test_loader, criterion, device):.4f}")
    torch.save(model.state_dict(), os.path.join(args.out_dir, "dehazing_unet.pth"))
    save_samples(model, test_loader, device, os.path.join(args.out_dir, "test_samples.png"))


if __name__ == "__main__":
    main()
