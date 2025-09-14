import argparse
import os
from dataclasses import dataclass
from typing import Tuple, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class Config:
    data_dir: str = "./data"
    batch_size: int = 64
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    model: str = "cnn"
    label_smoothing: float = 0.0
    use_jitter: bool = False
    seed: int = 42
    out_dir: str = "./experiments"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def get_transforms(use_jitter: bool) -> Tuple[transforms.Compose, transforms.Compose]:
    train_t = [transforms.RandomResizedCrop(32, scale=(0.9, 1.0))]
    if use_jitter:
        train_t.append(transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05))
    train_t += [transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
    test_t = [transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
    return transforms.Compose(train_t), transforms.Compose(test_t)


def make_shift_transform(kind: str) -> transforms.Compose:
    if kind == "lighting":
        t = transforms.Compose([
            transforms.ColorJitter(brightness=0.4, contrast=0.4),
            transforms.ToTensor(), 
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    elif kind == "occlusion":
        t = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomErasing(p=1.0, scale=(0.06, 0.12), ratio=(0.3, 3.3), value=0, inplace=False),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    elif kind == "viewpoint":
        t = transforms.Compose([
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),
            transforms.ToTensor(), 
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    else:
        t = transforms.Compose([
            transforms.ToTensor(), 
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    return t


def get_loaders(cfg: Config) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_tf, test_tf = get_transforms(cfg.use_jitter)
    train_ds = datasets.CIFAR10(root=cfg.data_dir, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(root=cfg.data_dir, train=False, download=True, transform=test_tf)
    # simple val split from train
    val_size = 5000
    train_size = len(train_ds) - val_size
    train_ds, val_ds = torch.utils.data.random_split(train_ds, [train_size, val_size], generator=torch.Generator().manual_seed(cfg.seed))
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    return train_loader, val_loader, test_loader


def get_shift_loader(cfg: Config, kind: str) -> DataLoader:
    t = make_shift_transform(kind)
    ds = datasets.CIFAR10(root=cfg.data_dir, train=False, download=True, transform=t)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)


def build_model(name: str, num_classes: int = 10) -> nn.Module:
    if name == "cnn":
        return SmallCNN(num_classes)
    if name == "mobilenet":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.last_channel, num_classes)
        return m
    raise ValueError(f"Unknown model {name}")


def accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    return (pred.argmax(dim=1) == target).float().mean().item() * 100.0


def expected_calibration_error(logits: torch.Tensor, target: torch.Tensor, n_bins: int = 15) -> float:
    probs = logits.softmax(dim=1)
    conf, pred = probs.max(dim=1)
    acc = (pred == target).float()
    ece = 0.0
    for b in torch.linspace(0, 1, n_bins + 1):
        pass
    bin_edges = torch.linspace(0, 1, n_bins + 1)
    for i in range(n_bins):
        m = (conf > bin_edges[i]) & (conf <= bin_edges[i + 1])
        if m.any():
            ece += torch.abs(acc[m].float().mean() - conf[m].float().mean()) * m.float().mean()
    return float(ece.item() * 100.0)


def train_eval(cfg: Config, eval_shifts: bool = False) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    train_loader, val_loader, test_loader = get_loaders(cfg)
    model = build_model(cfg.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    best_val = -1.0
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
        # validation
        model.eval()
        with torch.no_grad():
            accs, eces = [], []
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                accs.append(accuracy(logits, y))
                eces.append(expected_calibration_error(logits, y))
            val_acc = float(np.mean(accs))
            val_ece = float(np.mean(eces))
        history.append({"epoch": epoch, "val_acc": val_acc, "val_ece": val_ece})
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), os.path.join(cfg.out_dir, "best.pt"))

    # test
    model.load_state_dict(torch.load(os.path.join(cfg.out_dir, "best.pt"), map_location=device))
    model.eval()
    with torch.no_grad():
        accs, eces = [], []
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            accs.append(accuracy(logits, y))
            eces.append(expected_calibration_error(logits, y))
    test_acc = float(np.mean(accs))
    test_ece = float(np.mean(eces))

    # save history
    pd.DataFrame(history).to_csv(os.path.join(cfg.out_dir, "history.csv"), index=False)

    metrics: Dict[str, float] = {"val_acc": best_val, "test_acc": test_acc, "test_ece": test_ece}
    if eval_shifts:
        shifts = ["lighting", "occlusion", "viewpoint"]
        for s in shifts:
            loader = get_shift_loader(cfg, s)
            s_accs, s_eces = [], []
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                s_accs.append(accuracy(logits, y))
                s_eces.append(expected_calibration_error(logits, y))
            metrics[f"acc_{s}"] = float(np.mean(s_accs))
            metrics[f"ece_{s}"] = float(np.mean(s_eces))
        pd.DataFrame([metrics]).to_csv(os.path.join(cfg.out_dir, "results_shifts.csv"), index=False)

    return metrics


def run_many(base_cfg: Config, seeds: List[int], eval_shifts: bool, exp_dir: str) -> None:
    rows: List[Dict[str, float]] = []
    for sd in seeds:
        cfg = base_cfg
        cfg.seed = sd
        os.makedirs(os.path.join(exp_dir, str(sd)), exist_ok=True)
        cfg.out_dir = os.path.join(exp_dir, str(sd))
        rows.append(train_eval(cfg, eval_shifts=eval_shifts))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(exp_dir, "results_agg.csv"), index=False)
    summary = df.agg(['mean','std']).reset_index()
    summary.to_csv(os.path.join(exp_dir, "summary.csv"), index=False)


def plot_history(exp_dir: str) -> None:
    df = pd.read_csv(os.path.join(exp_dir, "history.csv"))
    plt.figure(figsize=(5,3))
    plt.plot(df["epoch"], df["val_acc"], label="Val Acc")
    plt.plot(df["epoch"], df["val_ece"], label="Val ECE")
    plt.xlabel("Epoch"); plt.ylabel("Metric"); plt.legend(); plt.tight_layout()
    os.makedirs("figures", exist_ok=True)
    plt.savefig(os.path.join("figures", "main_results.pdf"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out-dir", default="./experiments/baseline")
    p.add_argument("--model", default="cnn", choices=["cnn", "mobilenet"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--use-jitter", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=str, default="")
    p.add_argument("--eval-shifts", action="store_true")
    args = p.parse_args()
    cfg = Config(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        label_smoothing=args.label_smoothing,
        use_jitter=args.use_jitter,
        seed=args.seed,
    )
    os.makedirs(cfg.out_dir, exist_ok=True)
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]
        run_many(cfg, seeds, eval_shifts=args.eval_shifts, exp_dir=cfg.out_dir)
        print({"multi_seed_dir": cfg.out_dir})
    else:
        metrics = train_eval(cfg, eval_shifts=args.eval_shifts)
        plot_history(cfg.out_dir)
        pd.DataFrame([metrics]).to_csv(os.path.join(cfg.out_dir, "results.csv"), index=False)
        print(metrics)


if __name__ == "__main__":
    main()


