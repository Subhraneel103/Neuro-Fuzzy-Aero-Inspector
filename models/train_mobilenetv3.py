"""
models/train_mobilenetv3.py
MobileNetV3-Small fine-tuning on aerospace surface defect dataset.

Strategy:
  Phase 1: Freeze backbone, train classifier head only (fast, avoids overfitting)
  Phase 2: Unfreeze last 2 blocks, fine-tune with lower LR (if time/data permit)

Output:
  models/checkpoints/mobilenetv3_aero.pt    ← PyTorch weights
  models/checkpoints/mobilenetv3_aero.onnx  ← ONNX export for edge/Lambda

Dataset expected structure:
  data/
    train/
      0_benign/
      1_defect/
    val/
      0_benign/
      1_defect/
    test/
      labels.json  (or 0_benign/ + 1_defect/ subdirs)

Or use the Roboflow download directly.
"""

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

CHECKPOINT_DIR = Path("models/checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Transforms                                                                  #
# --------------------------------------------------------------------------- #

def get_transforms(phase: str) -> T.Compose:
    if phase == "train":
        return T.Compose([
            T.RandomResizedCrop(224, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
            T.RandomRotation(15),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        return T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])


# --------------------------------------------------------------------------- #
# Model                                                                       #
# --------------------------------------------------------------------------- #

def build_model(num_classes: int = 2, freeze_backbone: bool = True) -> nn.Module:
    """MobileNetV3-Small with custom classifier head."""
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
        log.info("Backbone frozen — training classifier head only")

    # Replace classifier to output raw logits (NOT softmax — FIS needs these)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    log.info(f"Classifier head: {in_features} → {num_classes} classes")
    return model


def unfreeze_last_n_blocks(model: nn.Module, n: int = 2):
    """Unfreeze the last N feature blocks for fine-tuning Phase 2."""
    features = list(model.features.children())
    for block in features[-n:]:
        for param in block.parameters():
            param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Unfroze last {n} blocks. Trainable params: {trainable:,}")


# --------------------------------------------------------------------------- #
# Training                                                                    #
# --------------------------------------------------------------------------- #

def make_balanced_sampler(dataset: ImageFolder) -> WeightedRandomSampler:
    """Class-balanced sampler to handle defect/benign imbalance."""
    class_counts = [0] * len(dataset.classes)
    for _, label in dataset.samples:
        class_counts[label] += 1
    weights_per_class = [1.0 / c for c in class_counts]
    sample_weights = [weights_per_class[label] for _, label in dataset.samples]
    return WeightedRandomSampler(sample_weights, len(sample_weights))


def train_epoch(model, loader, optimizer, criterion, device) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Datasets
    train_ds = ImageFolder(args.train_dir, transform=get_transforms("train"))
    val_ds = ImageFolder(args.val_dir, transform=get_transforms("val"))
    num_classes = len(train_ds.classes)
    log.info(f"Classes: {train_ds.classes} ({num_classes} total)")
    log.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    sampler = make_balanced_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Model + loss + optimizer
    model = build_model(num_classes=num_classes, freeze_backbone=True).to(device)
    if args.init_weights and Path(args.init_weights).exists():
        log.info(f"Loading initial weights from {args.init_weights}...")
        model.load_state_dict(torch.load(args.init_weights, map_location=device))

    # Focal loss via weighted CE — handle class imbalance
    class_counts = [sum(1 for _, l in train_ds.samples if l == i) for i in range(num_classes)]
    class_weights = torch.tensor([len(train_ds) / (num_classes * c) for c in class_counts]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        # Phase 2 unfreeze after halfway
        if epoch == args.epochs // 2 + 1 and not args.head_only:
            unfreeze_last_n_blocks(model, n=2)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr / 10, weight_decay=1e-4
            )

        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        log.info(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_ckpt = CHECKPOINT_DIR / f"{args.checkpoint_name}_best.pt"
            torch.save(model.state_dict(), best_ckpt)
            log.info(f"  ✓ Best model saved (val_acc={val_acc:.3f})")

    # Save final checkpoint
    final_ckpt = CHECKPOINT_DIR / f"{args.checkpoint_name}.pt"
    torch.save(model.state_dict(), final_ckpt)
    log.info(f"\n✅ Training complete. Best val accuracy: {best_val_acc:.3f}")
    log.info(f"   Checkpoint: {final_ckpt}")

    # Export to ONNX
    log.info("Exporting to ONNX...")
    best_ckpt = CHECKPOINT_DIR / f"{args.checkpoint_name}_best.pt"
    if best_ckpt.exists():
        log.info(f"Loading best weights from {best_ckpt} for ONNX export...")
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()
    dummy = torch.randn(1, 3, 224, 224).to(device)
    onnx_path = Path(args.export_onnx)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
        dynamo=False,
    )
    model_size_mb = round(onnx_path.stat().st_size / 1e6, 2)
    log.info(f"   ONNX exported: {onnx_path} ({model_size_mb} MB)")


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNetV3 on aerospace defect dataset")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--head-only", action="store_true", help="Only train head, never unfreeze backbone")
    parser.add_argument("--train-dir", default="data/train", help="Path to training directory")
    parser.add_argument("--val-dir", default="data/val", help="Path to validation directory")
    parser.add_argument("--checkpoint-name", default="mobilenetv3_aero", help="Checkpoint name prefix")
    parser.add_argument("--export-onnx", default="models/checkpoints/mobilenetv3_aero.onnx", help="Path to export ONNX")
    parser.add_argument("--init-weights", default="", help="Path to weights to initialize from")
    args = parser.parse_args()
    train(args)

