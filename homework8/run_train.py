from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

import reference_train as R


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            labels = labels.float().unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            loss_sum += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def train_phase(model, loader, eval_loader, criterion, optimizer, device, tag):
    history = {"train_loss": [], "train_accuracy": [],
               "evaluation_loss": [], "evaluation_accuracy": []}
    for epoch in range(1, R.EPOCHS_PER_PHASE + 1):
        t0 = time.time()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            labels = labels.float().unsqueeze(1)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
            total += labels.size(0)
        e_loss, e_acc = evaluate(model, eval_loader, criterion, device)
        history["train_loss"].append(loss_sum / total)
        history["train_accuracy"].append(correct / total)
        history["evaluation_loss"].append(e_loss)
        history["evaluation_accuracy"].append(e_acc)
        print(f"[{tag}] epoch {epoch:2d} | train_loss {loss_sum/total:.4f} "
              f"| train_acc {correct/total:.4f} | eval_loss {e_loss:.4f} "
              f"| eval_acc {e_acc:.4f} | {time.time()-t0:.1f}s", flush=True)
    return history


def main():
    data_dir = Path("data/data")
    out = Path("runs/reference")
    R.seed_everything()
    torch.set_num_threads(2)
    device = torch.device("cpu")

    baseline_dataset = datasets.ImageFolder(data_dir / "train", transform=R.evaluation_transform())
    evaluation_dataset = datasets.ImageFolder(data_dir / "test", transform=R.evaluation_transform())
    print("train", len(baseline_dataset), "eval", len(evaluation_dataset), flush=True)

    eval_loader = R.make_loader(evaluation_dataset, shuffle=False)
    model = R.HairModel().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

    baseline = train_phase(model, R.make_loader(baseline_dataset, shuffle=True, seed=R.SEED),
                           eval_loader, criterion, optimizer, device, "base")
    aug_ds = datasets.ImageFolder(data_dir / "train", transform=R.augmented_train_transform())
    augmented = train_phase(model, R.make_loader(aug_ds, shuffle=True, seed=R.SEED + 1),
                            eval_loader, criterion, optimizer, device, "aug")

    out.mkdir(parents=True, exist_ok=True)
    (out / "history_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    (out / "history_augmented.json").write_text(json.dumps(augmented, indent=2) + "\n", encoding="utf-8")

    summary = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "Q3_baseline_median_train_accuracy": statistics.median(baseline["train_accuracy"]),
        "Q4_baseline_train_loss_std_pop": float(np.std(baseline["train_loss"], ddof=0)),
        "Q5_augmented_mean_eval_loss": statistics.mean(augmented["evaluation_loss"]),
        "Q6_augmented_last5_mean_eval_accuracy": statistics.mean(augmented["evaluation_accuracy"][-5:]),
    }
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
