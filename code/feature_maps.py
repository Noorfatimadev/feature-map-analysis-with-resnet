 
import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import torchvision.models as models


def slog(msg: str):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="IN4310 Task 3: feature maps + non-positive stats")
    p.add_argument("--data-root", type=str, default="", help="Dataset root. If empty, auto-detect.")
    p.add_argument("--splits-dir", type=str, default="./outputs", help="Directory with val.csv/train.csv")
    p.add_argument("--artifacts", type=str, default="./outputs/task2_artifacts.json", help="Task 2 artifacts JSON")
    p.add_argument("--checkpoint", type=str, default="", help="Optional checkpoint path override")
    p.add_argument("--out-dir", type=str, default="./feature_maps", help="Where to save PNGs/stats")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-images", type=int, default=10)
    p.add_argument("--channels-per-layer", type=int, default=7)
    p.add_argument("--stats-images", type=int, default=200)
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


def load_class_names(splits_dir: Path, artifacts_path: Path):
    if artifacts_path.exists():
        with artifacts_path.open("r", encoding="utf-8") as f:
            art = json.load(f)
        if "class_names" in art and art["class_names"]:
            return art["class_names"]

    train_csv = splits_dir / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Missing {train_csv}")

    mapping = (
        pd.read_csv(train_csv)[["label", "label_name"]]
        .drop_duplicates()
        .sort_values("label")
    )
    return mapping["label_name"].tolist()


def resolve_checkpoint(artifacts_path: Path, explicit_ckpt: str):
    if explicit_ckpt:
        ckpt = Path(explicit_ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f"--checkpoint not found: {ckpt}")
        return ckpt

    if not artifacts_path.exists():
        raise FileNotFoundError(
            f"Artifacts file missing: {artifacts_path}. Run train_and_eval.py first or pass --checkpoint"
        )

    with artifacts_path.open("r", encoding="utf-8") as f:
        art = json.load(f)

    ckpt = Path(art["pretrained"]["checkpoint"])
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint from artifacts not found: {ckpt}")
    return ckpt


def main():
    args = parse_args()

    slog("STEP 0 Setup started")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_root = resolve_data_root(args.data_root)
    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.out_dir)
    artifacts_path = Path(args.artifacts)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_csv = splits_dir / "val.csv"
    if not val_csv.exists():
        raise FileNotFoundError(f"Missing split file: {val_csv}. Run prepare_data.py first.")

    class_names = load_class_names(splits_dir, artifacts_path)
    num_classes = len(class_names)
    ckpt = resolve_checkpoint(artifacts_path, args.checkpoint)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"DATA_ROOT: {data_root}")
    print(f"Checkpoint: {ckpt}")
    print(f"Classes: {class_names}")
    slog("STEP 0 Setup done")

    slog("STEP 3 Feature-map stats started")
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    eval_transform = T.Compose(
        [
            T.Resize((args.img_size, args.img_size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )

    val_dataset = SceneDataset(val_csv, data_root, eval_transform)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    hook_model = models.resnet18(pretrained=False)
    hook_model.fc = nn.Linear(hook_model.fc.in_features, num_classes)
    hook_model.load_state_dict(torch.load(ckpt, map_location=device))
    hook_model = hook_model.to(device)
    hook_model.eval()

    # 3c: feature map images
    layer_names = ["layer1", "layer2", "layer3", "layer4"]
    feature_maps = {}

    def make_hook(name):
        def hook(module, inp, output):
            feature_maps[name] = output.detach().cpu()
        return hook

    handles = []
    mod_dict = dict(hook_model.named_modules())
    for name in layer_names:
        handles.append(mod_dict[name].register_forward_hook(make_hook(name)))

    n_imgs = min(args.num_images, len(val_dataset))
    if n_imgs <= 0:
        raise RuntimeError("Validation set is empty")

    for img_idx in range(n_imgs):
        img, _ = val_dataset[img_idx]
        with torch.no_grad():
            _ = hook_model(img.unsqueeze(0).to(device))

        fig = plt.figure(figsize=(16, len(layer_names) * 2))
        gs = gridspec.GridSpec(len(layer_names), args.channels_per_layer, figure=fig)

        for row, lname in enumerate(layer_names):
            fmap = feature_maps[lname][0]
            for col in range(min(args.channels_per_layer, fmap.shape[0])):
                ax = fig.add_subplot(gs[row, col])
                ax.imshow(fmap[col].numpy(), cmap="viridis")
                ax.axis("off")
                if col == 0:
                    ax.set_ylabel(lname, fontsize=7)

        fig.suptitle(f"Image {img_idx} - Feature Maps", fontsize=9)
        plt.savefig(out_dir / f"image_{img_idx:02d}_feature_maps.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

    for h in handles:
        h.remove()

    print(f"Saved feature-map PNGs to {out_dir}")

    # 3e/3f: non-positive statistics
    selected_modules = [
        "layer1.0.conv1",
        "layer1.1.conv2",
        "layer2.0.conv1",
        "layer3.0.conv1",
        "layer4.0.conv1",
    ]

    running_mean = {n: 0.0 for n in selected_modules}
    running_n = {n: 0 for n in selected_modules}

    def make_stat_hook(name):
        def hook(module, inp, output):
            out_np = output.detach().cpu().numpy()
            nonpos = float((out_np <= 0).mean())
            n_step = out_np.shape[0]
            m_t, n_t = running_mean[name], running_n[name]
            running_mean[name] = (m_t * n_t + nonpos * n_step) / (n_t + n_step)
            running_n[name] += n_step
        return hook

    stat_handles = []
    mod_dict = dict(hook_model.named_modules())
    for name in selected_modules:
        stat_handles.append(mod_dict[name].register_forward_hook(make_stat_hook(name)))

    seen = 0
    with torch.no_grad():
        for imgs, _ in val_loader:
            if seen >= args.stats_images:
                break
            imgs = imgs[: args.stats_images - seen].to(device)
            _ = hook_model(imgs)
            seen += imgs.shape[0]

    for h in stat_handles:
        h.remove()

    print(f"Computed over {seen} images")
    print(f"{'Module':<40}  % Non-Positive")
    print("-" * 55)
    for name in selected_modules:
        print(f"{name:<40}  {running_mean[name] * 100:.1f}%")

    stats_payload = {
        "checkpoint": str(ckpt.resolve()),
        "seen_images": seen,
        "selected_modules": selected_modules,
        "non_positive_fraction": running_mean,
        "non_positive_percent": {k: v * 100.0 for k, v in running_mean.items()},
    }
    with (out_dir / "feature_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats_payload, f, indent=2)

    print(f"Saved stats: {out_dir / 'feature_stats.json'}")
    slog("STEP 3 done")


if __name__ == "__main__":
    main()
