from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

import config as cfg
from model import DeepLabV3
from utils import SegmentationMetric, VOCSegmentation, load_class_names
from utils.visualize import decode_mask, save_prediction_samples


def set_seed(seed: int):
    """固定随机种子，尽量让每次训练结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_num_classes(data_root: Path, cli_num_classes: int | None):
    """确定类别数：命令行参数优先，其次 class_names.txt，最后使用 config 默认值。"""
    if cli_num_classes is not None:
        return cli_num_classes
    class_names = load_class_names(data_root)
    return len(class_names) if class_names else cfg.NUM_CLASSES


def get_model_config(args: argparse.Namespace, checkpoint: dict | None = None):
    """读取 DeepLabV3 结构参数。

    checkpoint 中如果保存过模型结构，就优先使用 checkpoint 的值。这样继续训练或推理时，
    不会因为 output_stride、ASPP 通道数等结构参数不一致导致权重加载失败。
    """
    checkpoint_config = checkpoint.get("model_config", {}) if checkpoint else {}
    return {
        "backbone_base_channels": int(
            checkpoint_config.get(
                "backbone_base_channels",
                getattr(args, "backbone_base_channels", cfg.BACKBONE_BASE_CHANNELS),
            )
        ),
        "output_stride": int(
            checkpoint_config.get(
                "output_stride",
                getattr(args, "output_stride", cfg.OUTPUT_STRIDE),
            )
        ),
        "aspp_out_channels": int(
            checkpoint_config.get(
                "aspp_out_channels",
                getattr(args, "aspp_out_channels", cfg.ASPP_OUT_CHANNELS),
            )
        ),
    }


def create_model(
    num_classes: int,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint: dict | None = None,
):
    """创建 DeepLabV3，并返回模型与实际使用的结构配置。"""
    model_config = get_model_config(args, checkpoint)
    model = DeepLabV3(
        num_classes=int(num_classes),
        backbone_base_channels=model_config["backbone_base_channels"],
        output_stride=model_config["output_stride"],
        aspp_out_channels=model_config["aspp_out_channels"],
    ).to(device)
    return model, model_config


def make_loader(args: argparse.Namespace, split: str, shuffle: bool):
    """构建 VOC 格式语义分割数据集和 DataLoader。"""
    dataset = VOCSegmentation(
        data_root=args.data_root,
        split=split,
        image_size=tuple(args.image_size),
        mean=cfg.MEAN,
        std=cfg.STD,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
):
    """训练一个 epoch，并统计 loss、pixel accuracy、mIoU 等指标。"""
    model.train()
    metric = SegmentationMetric(num_classes, ignore_index)
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        # DeepLabV3 输出 logits: [B, num_classes, H, W]。
        # CrossEntropyLoss 会在内部处理 log-softmax，所以这里直接传 logits。
        logits = model(images)
        loss = criterion(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        metric.update(logits.argmax(dim=1), masks)

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, metric.compute()


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
):
    """在验证集上评估模型。"""
    model.eval()
    metric = SegmentationMetric(num_classes, ignore_index)
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        total_loss += loss.item() * images.size(0)
        metric.update(logits.argmax(dim=1), masks)

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, metric.compute()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    num_classes: int,
    class_names: list[str],
    best_miou: float,
    model_config: dict,
):
    """保存训练权重和状态，方便推理或 --resume 继续训练。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "num_classes": num_classes,
            "class_names": class_names,
            "best_miou": best_miou,
            "model_config": model_config,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device):
    """加载权重文件，兼容完整 checkpoint 和纯 state_dict 两种格式。"""
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint
    return {"model": checkpoint}


def plot_history(history: list[dict[str, float]], out_dir: Path):
    """把训练过程中的 loss 和 mIoU 曲线保存成图片。"""
    if not history:
        return

    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = [item["epoch"] for item in history]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, [item["train_loss"] for item in history], label="train")
    plt.plot(epochs, [item["val_loss"] for item in history], label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, [item["train_miou"] for item in history], label="train")
    plt.plot(epochs, [item["val_miou"] for item in history], label="val")
    plt.xlabel("epoch")
    plt.ylabel("mIoU")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "train_curves.png", dpi=160)
    plt.close()


def run_train(args: argparse.Namespace):
    """训练入口：读取数据、创建 DeepLabV3、训练验证、保存 best/last 权重。"""
    set_seed(args.seed)
    args.data_root = Path(args.data_root)
    args.weights_dir = Path(args.weights_dir)
    args.out_dir = Path(args.out_dir)
    device = torch.device(args.device)

    class_names = load_class_names(args.data_root)
    num_classes = get_num_classes(args.data_root, args.num_classes)

    resume_checkpoint = load_checkpoint(Path(args.resume), device) if args.resume else None
    if resume_checkpoint and "num_classes" in resume_checkpoint:
        num_classes = int(resume_checkpoint["num_classes"])
    if resume_checkpoint and resume_checkpoint.get("class_names"):
        class_names = resume_checkpoint["class_names"]

    train_dataset, train_loader = make_loader(args, "train", shuffle=True)
    val_dataset, val_loader = make_loader(args, "val", shuffle=False)

    model, model_config = create_model(num_classes, args, device, resume_checkpoint)
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 1
    best_miou = -1.0
    if resume_checkpoint:
        model.load_state_dict(resume_checkpoint["model"])
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        best_miou = float(resume_checkpoint.get("best_miou", -1.0))

    print(f"Device: {device}")
    print(f"Dataset: {args.data_root}")
    print(f"Classes: {num_classes} {class_names if class_names else ''}")
    print(f"Model: DeepLabV3 {model_config}")
    print(f"Train/Val: {len(train_dataset)}/{len(val_dataset)}")

    history: list[dict[str, float]] = []
    best_path = args.weights_dir / cfg.BEST_WEIGHT_NAME
    last_path = args.weights_dir / cfg.LAST_WEIGHT_NAME

    for epoch in range(start_epoch, args.epochs + 1):
        tic = time.time()

        train_loss, train_scores = train_one_epoch(
            model, train_loader, criterion, optimizer, device, num_classes, args.ignore_index
        )
        val_loss, val_scores = validate(
            model, val_loader, criterion, device, num_classes, args.ignore_index
        )

        train_miou = float(train_scores["mean_iou"])
        val_miou = float(val_scores["mean_iou"])
        cost = time.time() - tic

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_miou": train_miou,
                "val_miou": val_miou,
            }
        )

        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"train_mIoU={train_miou:.4f} val_mIoU={val_miou:.4f} "
            f"time={cost:.1f}s"
        )

        if val_miou > best_miou:
            best_miou = val_miou
            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                num_classes,
                class_names,
                best_miou,
                model_config,
            )
            print(f"Saved best checkpoint: {best_path}")

        save_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            num_classes,
            class_names,
            best_miou,
            model_config,
        )

    plot_history(history, args.out_dir)
    save_prediction_samples(
        model,
        val_dataset,
        device,
        args.out_dir,
        num_classes,
        cfg.MEAN,
        cfg.STD,
        sample_count=args.sample_count,
    )
    print(f"Done. Weights: {args.weights_dir}")
    print(f"Images: {args.out_dir}")


def build_model_for_inference(
    args: argparse.Namespace,
    device: torch.device,
    require_checkpoint: bool = True,
):
    """创建推理模型，并尽量加载训练好的 DeepLabV3 权重。"""
    checkpoint_path = Path(args.checkpoint or Path(args.weights_dir) / cfg.BEST_WEIGHT_NAME)
    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, device)
        num_classes = args.num_classes or checkpoint.get("num_classes") or get_num_classes(Path(args.data_root), None)

        model, _ = create_model(int(num_classes), args, device, checkpoint)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        return model, int(num_classes), checkpoint_path

    if require_checkpoint:
        raise FileNotFoundError(
            f"Cannot find checkpoint: {checkpoint_path}. "
            "Run training first or pass --checkpoint to an existing .pth file."
        )

    num_classes = args.num_classes or get_num_classes(Path(args.data_root), None)
    model, _ = create_model(int(num_classes), args, device)
    model.eval()
    return model, int(num_classes), None


def run_eval(args: argparse.Namespace):
    """验证入口：加载权重，在验证集上计算 loss 和分割指标。"""
    args.data_root = Path(args.data_root)
    args.out_dir = Path(args.out_dir)
    device = torch.device(args.device)

    dataset, loader = make_loader(args, "val", shuffle=False)
    model, num_classes, checkpoint_path = build_model_for_inference(args, device)
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)

    print(f"Checkpoint: {checkpoint_path}")

    val_loss, val_scores = validate(model, loader, criterion, device, num_classes, args.ignore_index)
    print(f"Val loss: {val_loss:.4f}")
    print(f"Pixel Acc: {float(val_scores['pixel_acc']):.4f}")
    print(f"Mean Pixel Acc: {float(val_scores['mean_pixel_acc']):.4f}")
    print(f"mIoU: {float(val_scores['mean_iou']):.4f}")

    save_prediction_samples(
        model,
        dataset,
        device,
        args.out_dir,
        num_classes,
        cfg.MEAN,
        cfg.STD,
        sample_count=args.sample_count,
    )
    print(f"Images: {args.out_dir}")


@torch.no_grad()
def run_predict(args: argparse.Namespace):
    """单张图片预测入口，输出彩色 mask 和原图叠加图。"""
    if not args.image:
        raise ValueError("Please pass --image for predict mode.")

    args.data_root = Path(args.data_root)
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, num_classes, checkpoint_path = build_model_for_inference(
        args,
        device,
        require_checkpoint=args.checkpoint is not None,
    )
    if checkpoint_path is None:
        print(
            "Warning: no trained checkpoint was found. "
            "Running predict with randomly initialized weights."
        )
    else:
        print(f"Checkpoint: {checkpoint_path}")

    image_path = Path(args.image)
    image = Image.open(image_path).convert("RGB")
    original_size = image.size

    resized = TF.resize(image, tuple(args.image_size), interpolation=InterpolationMode.BILINEAR)
    tensor = TF.to_tensor(resized)
    tensor = TF.normalize(tensor, mean=cfg.MEAN, std=cfg.STD).unsqueeze(0).to(device)

    logits = model(tensor)
    pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    nearest = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST

    mask = decode_mask(pred, num_classes).resize(original_size, nearest)
    overlay = Image.blend(image, mask, alpha=0.45)

    mask_path = args.out_dir / f"{image_path.stem}_mask.png"
    overlay_path = args.out_dir / f"{image_path.stem}_overlay.png"
    mask.save(mask_path)
    overlay.save(overlay_path)
    print(f"Saved: {mask_path}")
    print(f"Saved: {overlay_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="DeepLabV3 semantic segmentation learning code")

    parser.add_argument("--mode", choices=("train", "eval", "predict"), default="train")

    parser.add_argument("--data-root", default=str(cfg.DATA_ROOT))
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, default=list(cfg.IMAGE_SIZE))

    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    parser.add_argument("--lr", type=float, default=cfg.LR)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS)
    parser.add_argument("--ignore-index", type=int, default=cfg.IGNORE_INDEX)
    parser.add_argument("--seed", type=int, default=cfg.SEED)

    parser.add_argument("--weights-dir", default=str(cfg.WEIGHTS_DIR))
    parser.add_argument("--out-dir", default=str(cfg.OUT_DIR))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--image", default=None)
    parser.add_argument("--sample-count", type=int, default=3)

    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backbone-base-channels", type=int, default=cfg.BACKBONE_BASE_CHANNELS)
    parser.add_argument("--output-stride", type=int, choices=(8, 16), default=cfg.OUTPUT_STRIDE)
    parser.add_argument("--aspp-out-channels", type=int, default=cfg.ASPP_OUT_CHANNELS)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "train":
        run_train(args)
    elif args.mode == "eval":
        run_eval(args)
    else:
        run_predict(args)


if __name__ == "__main__":
    main()
