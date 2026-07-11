 
import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import torchvision.models as models
from sklearn.metrics import average_precision_score

from ResNet import ResNet


def slog(msg: str):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="IN4310 Task 2: train and evaluate ResNets")
    p.add_argument("--data-root", type=str, default="", help="Dataset root. If empty, auto-detect.")
    p.add_argument("--splits-dir", type=str, default="./outputs", help="Directory with train.csv, val.csv, test.csv")
    p.add_argument("--outputs-dir", type=str, default="./outputs", help="Directory for plots + scores + artifacts")
    p.add_argument("--model-dir", type=str, default="./saved_models", help="Directory to save checkpoints")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def resolve_data_root(user_value: str) -> Path:
    if user_value:
        p = Path(user_value)
        if not p.exists():
            raise FileNotFoundError(f"--data-root not found: {p}")
        return p

    candidates = [
        Path("./mandatory1_data"),
        Path("/itf-fi-ml/shared/courses/IN3310/mandatory1_data"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Dataset not found. Put it in ./mandatory1_data or pass --data-root /itf-fi-ml/shared/courses/IN3310/mandatory1_data"
    )


class SceneDataset(Dataset):
    def __init__(self, csv_path: Path, data_root: Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.data_root = Path(data_root)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.data_root / row["relpath"]).convert("RGB")
        label = int(row["label"])
        if self.transform:
            img = self.transform(img)
        return img, label


def build_dataloaders(data_root: Path, splits_dir: Path, batch_size: int, img_size: int):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    eval_transform = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    for p in (train_csv, val_csv, test_csv):
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}. Run prepare_data.py first.")

    train_dataset = SceneDataset(train_csv, data_root, train_transform)
    val_dataset = SceneDataset(val_csv, data_root, eval_transform)
    test_dataset = SceneDataset(test_csv, data_root, eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    class_map = (
        pd.read_csv(train_csv)[["label", "label_name"]]
        .drop_duplicates()
        .sort_values("label")
    )
    class_names = class_map["label_name"].tolist()

    return train_loader, val_loader, test_loader, class_names

#2c
def evaluate(model, loader, criterion, device, class_names, num_classes):
    model.eval()
    all_labels, all_scores, all_preds, total_loss = [], [], [], 0.0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            total_loss += criterion(logits, labels).item()
            all_scores.append(torch.softmax(logits, 1).cpu().numpy())
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_scores = np.concatenate(all_scores)
    all_preds = np.concatenate(all_preds)

    acc = {}
    ap = {}
    for c in range(num_classes):
        cname = class_names[c]
        mask = all_labels == c
        if mask.any():
            acc[cname] = float((all_preds[mask] == c).mean())
            ap[cname] = float(average_precision_score(mask.astype(int), all_scores[:, c]))
        else:
            acc[cname] = float("nan")
            ap[cname] = float("nan")

    mAP = float(np.nanmean(list(ap.values())))
    return total_loss / max(len(loader), 1), acc, ap, mAP, all_scores, all_labels

# 2b
def train_model(
    model,
    train_loader,
    val_loader,
    test_loader,
    optimizer,
    criterion,
    device,
    class_names,
    num_classes,
    num_epochs,
    run_name,
    model_dir: Path,
):
    history = {"train_loss": [], "val_loss": [], "test_loss": [], "val_mAP": [], "val_mean_acc": []}
    best_mAP = -1.0
    best_path = model_dir / f"{run_name}_best.pth"

    for epoch in range(1, num_epochs + 1):
        slog(f"{run_name} | Epoch {epoch}/{num_epochs} START")
        model.train()
        ep_loss = 0.0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()

        val_loss, val_acc, _, val_mAP, _, _ = evaluate(
            model, val_loader, criterion, device, class_names, num_classes
        )
        test_loss, _, _, _, _, _ = evaluate(
            model, test_loader, criterion, device, class_names, num_classes
        )

        tr_loss = ep_loss / max(len(train_loader), 1)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["test_loss"].append(test_loss)
        history["val_mAP"].append(val_mAP)
        history["val_mean_acc"].append(float(np.nanmean(list(val_acc.values()))))

        slog(
            f"{run_name} | Epoch {epoch}/{num_epochs} DONE | "
            f"train_loss={tr_loss:.4f} val_loss={val_loss:.4f} test_loss={test_loss:.4f} val_mAP={val_mAP:.4f}"
        )

        if val_mAP > best_mAP:
            best_mAP = val_mAP
            torch.save(model.state_dict(), best_path)
            slog(f"{run_name} | New best model saved | val_mAP={best_mAP:.4f}")

    return history, best_path


def plot_history(history, title: str, out_path: Path):
    fig = plt.figure(figsize=(10, 4))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(history["train_loss"], label="train")
    ax1.plot(history["val_loss"], label="val")
    ax1.plot(history["test_loss"], label="test")
    ax1.set_title(f"{title} Loss")
    ax1.set_xlabel("epoch")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(history["val_mAP"], label="val mAP")
    ax2.plot(history["val_mean_acc"], label="val mean acc")
    ax2.set_title(f"{title} Metrics")
    ax2.set_xlabel("epoch")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class(acc_dict, ap_dict, title: str, out_path: Path):
    names = list(acc_dict.keys())
    acc_vals = [acc_dict[n] for n in names]
    ap_vals = [ap_dict[n] for n in names]
    x = np.arange(len(names))

    fig = plt.figure(figsize=(12, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.bar(x, acc_vals)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=45, ha="right")
    ax1.set_ylim(0, 1)
    ax1.set_title(f"{title} Accuracy per class")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.bar(x, ap_vals)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=45, ha="right")
    ax2.set_ylim(0, 1)
    ax2.set_title(f"{title} AP per class")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_pretrained_resnet18(num_classes: int):
    try:
        model = models.resnet18(pretrained=True)
        used_pretrained = True
    except Exception:
        model = models.resnet18(pretrained=False)
        used_pretrained = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model, used_pretrained


def main():
    args = parse_args()

    slog("STEP 0 Setup started")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_root = resolve_data_root(args.data_root)
    splits_dir = Path(args.splits_dir)
    outputs_dir = Path(args.outputs_dir)
    model_dir = Path(args.model_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"DATA_ROOT: {data_root}")
    print("Setup complete")
    slog("STEP 0 Setup done")

    slog("STEP 1c Dataloaders started")
    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        data_root, splits_dir, args.batch_size, args.img_size
    )
    num_classes = len(class_names)
    print(f"Classes: {class_names}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")
    slog("STEP 1c Dataloaders done")

    slog("STEP 2a ResNet variant checks started")
    dummy = torch.randn(2, 3, args.img_size, args.img_size)
    for n in [18, 34, 50, 101, 152]:
        m = ResNet(img_channels=3, num_layers=n, num_classes=num_classes)
        out = m(dummy)
        params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"ResNet-{n:<3} output={tuple(out.shape)} params={params:.1f}M")
    slog("STEP 2a ResNet variant checks done")

    criterion = nn.CrossEntropyLoss()

    slog("STEP 2d Hyperparameter training started")

    run_hist = {}
    run_ckpt = {}

    m1 = ResNet(img_channels=3, num_layers=18, num_classes=num_classes).to(device)
    h1, p1 = train_model(
        m1,
        train_loader,
        val_loader,
        test_loader,
        optim.Adam(m1.parameters(), lr=1e-3),
        criterion,
        device,
        class_names,
        num_classes,
        args.epochs,
        "run1_adam_1e3",
        model_dir,
    )
    run_hist["run1_adam_1e3"] = h1
    run_ckpt["run1_adam_1e3"] = p1
    plot_history(h1, "Run1 Adam 1e-3", outputs_dir / "Run1_Adam_1e-3_history.png")

    m2 = ResNet(img_channels=3, num_layers=18, num_classes=num_classes).to(device)
    h2, p2 = train_model(
        m2,
        train_loader,
        val_loader,
        test_loader,
        optim.SGD(m2.parameters(), lr=1e-2, momentum=0.9, weight_decay=1e-4),
        criterion,
        device,
        class_names,
        num_classes,
        args.epochs,
        "run2_sgd_1e2",
        model_dir,
    )
    run_hist["run2_sgd_1e2"] = h2
    run_ckpt["run2_sgd_1e2"] = p2
    plot_history(h2, "Run2 SGD 1e-2", outputs_dir / "Run2_SGD_1e-2_history.png")

    m3 = ResNet(img_channels=3, num_layers=18, num_classes=num_classes).to(device)
    h3, p3 = train_model(
        m3,
        train_loader,
        val_loader,
        test_loader,
        optim.Adam(m3.parameters(), lr=1e-4),
        criterion,
        device,
        class_names,
        num_classes,
        args.epochs,
        "run3_adam_1e4",
        model_dir,
    )
    run_hist["run3_adam_1e4"] = h3
    run_ckpt["run3_adam_1e4"] = p3
    plot_history(h3, "Run3 Adam 1e-4", outputs_dir / "Run3_Adam_1e-4_history.png")

    slog("STEP 2d Hyperparameter training done")

    slog("STEP 2e Test eval + softmax save started")
    run_scores = [(float(np.nanmax(run_hist[name]["val_mAP"])), name) for name in run_ckpt]
    best_val_mAP, best_run = max(run_scores, key=lambda x: x[0])
    best_weights = run_ckpt[best_run]
    print(f"Best: {best_run}  val mAP={best_val_mAP:.4f}  weights: {best_weights}")

    best_model = ResNet(img_channels=3, num_layers=18, num_classes=num_classes).to(device)
    best_model.load_state_dict(torch.load(best_weights, map_location=device))

    val_loss, val_acc, val_ap, val_mAP, _, _ = evaluate(
        best_model, val_loader, criterion, device, class_names, num_classes
    )
    test_loss, test_acc, test_ap, test_mAP, test_scores, test_labels = evaluate(
        best_model, test_loader, criterion, device, class_names, num_classes
    )

    print(f"Validation - Loss: {val_loss:.4f}  mAP: {val_mAP:.4f}  MeanAcc: {np.nanmean(list(val_acc.values())):.4f}")
    print(f"Test - Loss: {test_loss:.4f}  mAP: {test_mAP:.4f}  MeanAcc: {np.nanmean(list(test_acc.values())):.4f}")

    plot_per_class(val_acc, val_ap, "Validation", outputs_dir / "Validation_per_class.png")
    plot_per_class(test_acc, test_ap, "Test", outputs_dir / "Test_per_class.png")

    np.save(outputs_dir / "test_softmax_scores.npy", test_scores)
    np.save(outputs_dir / "test_labels.npy", test_labels)

    loaded = np.load(outputs_dir / "test_softmax_scores.npy")
    diff = np.abs(loaded - test_scores).max()
    print(f"Max diff saved vs recomputed: {diff:.2e}")
    print("Match" if diff < 1e-5 else "Mismatch")

    slog("STEP 2e done")

    slog("STEP 2f Transfer learning started")
    pt_model, used_pretrained = build_pretrained_resnet18(num_classes)
    pt_model = pt_model.to(device)


    history_pt, path_pt = train_model(
        pt_model,
        train_loader,
        val_loader,
        test_loader,
        optim.Adam(pt_model.parameters(), lr=1e-4),
        criterion,
        device,
        class_names,
        num_classes,
        args.epochs,
        "run_pretrained",
        model_dir,
    )

    plot_history(history_pt, "Pretrained ResNet-18", outputs_dir / "Pretrained_ResNet-18_history.png")

    pt_best = models.resnet18(pretrained=False)
    pt_best.fc = nn.Linear(pt_best.fc.in_features, num_classes)
    pt_best.load_state_dict(torch.load(path_pt, map_location=device))
    pt_best = pt_best.to(device)

    _, pt_val_acc, pt_val_ap, pt_val_mAP, _, _ = evaluate(
        pt_best, val_loader, criterion, device, class_names, num_classes
    )
    _, pt_tst_acc, pt_tst_ap, pt_tst_mAP, _, _ = evaluate(
        pt_best, test_loader, criterion, device, class_names, num_classes
    )

    print(f"From-scratch  Val mAP: {val_mAP:.4f}  Test mAP: {test_mAP:.4f}")
    print(f"Pretrained    Val mAP: {pt_val_mAP:.4f}  Test mAP: {pt_tst_mAP:.4f}")
    print(f"Improvement: +{pt_tst_mAP - test_mAP:.4f} on test")

    plot_per_class(pt_val_acc, pt_val_ap, "Pretrained Val", outputs_dir / "Pretrained_Val_per_class.png")
    plot_per_class(pt_tst_acc, pt_tst_ap, "Pretrained Test", outputs_dir / "Pretrained_Test_per_class.png")

    slog("STEP 2f done")

    artifacts = {
        "data_root": str(data_root.resolve()),
        "splits_dir": str(splits_dir.resolve()),
        "outputs_dir": str(outputs_dir.resolve()),
        "model_dir": str(model_dir.resolve()),
        "class_names": class_names,
        "from_scratch": {
            "best_run": best_run,
            "best_weights": str(Path(best_weights).resolve()),
            "val_mAP": val_mAP,
            "test_mAP": test_mAP,
        },
        "pretrained": {
            "checkpoint": str(Path(path_pt).resolve()),
            "val_mAP": pt_val_mAP,
            "test_mAP": pt_tst_mAP,
            "used_imagenet_weights_when_trained": used_pretrained,
        },
    }
    with (outputs_dir / "task2_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)
    print(f"Saved artifacts: {outputs_dir / 'task2_artifacts.json'}")


if __name__ == "__main__":
    main()
