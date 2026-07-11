 
import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T


def slog(msg: str):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="IN4310 Task 1: split + disjoint check + dataloader smoke test")
    p.add_argument("--data-root", type=str, default="", help="Dataset root. If empty, auto-detect.")
    p.add_argument("--splits-dir", type=str, default="./outputs", help="Where to save train.csv/val.csv/test.csv")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--test-size", type=int, default=3000)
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


def class_pct(split_df: pd.DataFrame):
    counts = split_df["label_name"].value_counts().sort_index()
    return (counts / counts.sum() * 100).round(2)


def build_manifest(data_root: Path):
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    classes = sorted([d.name for d in data_root.iterdir() if d.is_dir() and not d.name.startswith(".")])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    rows = []
    for cls in classes:
        for p in sorted((data_root / cls).rglob("*")):
            if p.is_file() and (not p.name.startswith(".")) and p.suffix.lower() in valid_exts:
                rows.append(
                    {
                        "relpath": p.relative_to(data_root).as_posix(),
                        "label": class_to_idx[cls],
                        "label_name": cls,
                    }
                )

    if not rows:
        raise RuntimeError(f"No images found under {data_root}")
    return pd.DataFrame(rows), classes, class_to_idx


def main():
    args = parse_args()

    slog("STEP 0 Setup started")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    torch.cuda.manual_seed_all(args.seed)

    data_root = resolve_data_root(args.data_root)
    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    print(f"DATA_ROOT: {data_root}")
    print("Setup complete")
    slog("STEP 0 Setup done")

    slog("STEP 1 Task1 started")
    df, classes, class_to_idx = build_manifest(data_root)
    print("Classes found:", classes)
    print("class -> index:", class_to_idx)
    print(f"\nTotal images: {len(df)}")
    print(df["label_name"].value_counts().sort_index())
    slog("STEP 1 Task1 manifest done")

    slog("STEP 1a Stratified split started")
    labels = df["label"].to_numpy()
    idx = np.arange(len(df))

    if args.val_size + args.test_size >= len(df):
        raise ValueError("val_size + test_size must be smaller than total number of images")

    train_val_idx, test_idx = train_test_split(
        idx,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=labels,
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=labels[train_val_idx],
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    print(f"Train: {len(train_df)}  |  Val: {len(val_df)}  |  Test: {len(test_df)}")

    pct_table = pd.DataFrame(
        {
            "train_%": class_pct(train_df),
            "val_%": class_pct(val_df),
            "test_%": class_pct(test_df),
        }
    )
    print("\nClass % per split :")
    print(pct_table)

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    with (splits_dir / "class_names.json").open("w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    print(f"\nSaved split CSVs to {splits_dir}")
    slog("STEP 1a Stratified split done")

    slog("STEP 1b Disjoint check started")
    train_files = set(train_df["relpath"])
    val_files = set(val_df["relpath"])
    test_files = set(test_df["relpath"])

    tv_overlap = train_files & val_files
    tt_overlap = train_files & test_files
    vt_overlap = val_files & test_files

    print(f"Train & Val  overlap: {len(tv_overlap)} files")
    print(f"Train & Test overlap: {len(tt_overlap)} files")
    print(f"Val   & Test overlap: {len(vt_overlap)} files")

    assert len(tv_overlap) == 0, "ERROR: train/val overlap!"
    assert len(tt_overlap) == 0, "ERROR: train/test overlap!"
    assert len(vt_overlap) == 0, "ERROR: val/test overlap!"

    print("\nAll splits are disjoint")
    slog("STEP 1b Disjoint check done")

    slog("STEP 1c Dataloaders started")
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = T.Compose(
        [
            T.Resize((args.img_size, args.img_size)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    eval_transform = T.Compose(
        [
            T.Resize((args.img_size, args.img_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )

    train_dataset = SceneDataset(train_csv, data_root, train_transform)
    val_dataset = SceneDataset(val_csv, data_root, eval_transform)
    test_dataset = SceneDataset(test_csv, data_root, eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")

    imgs, lbls = next(iter(train_loader))
    print(f"\n ABatch shape: {imgs.shape}  Labels: {lbls}")
    slog("STEP 1c Dataloaders done")


if __name__ == "__main__":
    main()
