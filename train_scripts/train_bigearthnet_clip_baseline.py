# train_scripts/train_bigearthnet_clip_baseline.py

import argparse
from pathlib import Path
import sys
import random


import torch
from torch import nn
from torch.utils.data import DataLoader
# -------------------------------------------------------------------------
# Ensure the repo root is on sys.path so `fusion_lora` is importable
# -------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent        # .../fusion-lora-skysense/train_scripts
ROOT_DIR = THIS_DIR.parent                        # .../fusion-lora-skysense
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fusion_lora.bigearthnet_dataset import BigEarthNetSpectralDataset
from fusion_lora.skysense_clip_classifier_baseline import SkySenseClipClassifierBaseline


def parse_args():
    p = argparse.ArgumentParser(description="SkySense-CLIP baseline on BigEarthNet-S2")

    p.add_argument("--data-root", type=str, default="datasets/bigearthnet_s2")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--exp-name", type=str, default="benet_skysense_clip_baseline")

    # If True: linear-probe style baseline (only classifier trainable)
    # If False: fine-tune full CLIP backbone + classifier
    p.add_argument(
        "--freeze-clip",
        action="store_true",
        help="Freeze SkySense-CLIP backbone and train only classifier head.",
    )

    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(args.data_root)

    print("=======================================")
    print("  SkySense-CLIP Baseline Training")
    print("=======================================")
    print(f"Data root   : {root}")
    print(f"Batch size  : {args.batch_size}")
    print(f"Epochs      : {args.epochs}")
    print(f"LR          : {args.lr}")
    print(f"Freeze CLIP : {args.freeze_clip}")
    print(f"Exp name    : {args.exp_name}")
    print("Device      :", device)
    print("=======================================")

    # === Datasets & loaders ===
    train_set = BigEarthNetSpectralDataset(root, split="train")
    val_set = BigEarthNetSpectralDataset(root, split="val")

    num_classes = train_set.num_classes
    print(f"Train samples: {len(train_set)}")
    print(f"Val samples  : {len(val_set)}")
    print(f"Num classes  : {num_classes}")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # === Model ===
    model = SkySenseClipClassifierBaseline(
        num_classes=num_classes,
        freeze_clip=args.freeze_clip,
    ).to(device)

    # Multi-label loss
    criterion = nn.BCEWithLogitsLoss()

    # Only optimize trainable parameters (if freeze_clip=True, this is just classifier)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
    )

    # Checkpoint dir
    ckpt_dir = Path("checkpoints") / args.exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # ---- Train ----
        model.train()
        total_loss = 0.0

        # for i, batch in enumerate(train_loader, start=1):
        #     batch = {k: v.to(device) for k, v in batch.items()}
        #     labels = batch["labels"].float()  # NOTE: plural 'labels' like LoRA script :contentReference[oaicite:12]{index=12}

        #     out = model(batch)
        #     logits = out["logits"]

        #     loss = criterion(logits, labels)

        #     optimizer.zero_grad()
        #     loss.backward()
        #     optimizer.step()
        for i, batch in enumerate(train_loader, start=1):
            # Move only tensors we need to device
            images = batch["image"].to(device)          # [B, 6, H, W]
            labels = batch["labels"].float().to(device) # [B, C]

            # Our baseline model only needs the image; it does not use labels inside forward
            out = model({"image": images})
            logits = out["logits"]

            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


            total_loss += loss.item()

            if i % 50 == 0:
                print(f"[epoch {epoch}][iter {i}/{len(train_loader)}] loss={loss.item():.4f}")

        avg_train_loss = total_loss / max(1, len(train_loader))
        print(f"[epoch {epoch}] train loss: {avg_train_loss:.4f}")

        # ---- Val ----
        model.eval()
        val_loss_sum = 0.0
        total_bits = 0
        total_correct_bits = 0

        # with torch.no_grad():
        #     for batch in val_loader:
        #         batch = {k: v.to(device) for k, v in batch.items()}
        #         labels = batch["labels"].float()

        #         out = model(batch)
        #         logits = out["logits"]

        #         loss = criterion(logits, labels)
        #         val_loss_sum += loss.item()

        #         # bit accuracy
        #         preds = (logits.sigmoid() > 0.5).long()
        #         total_bits += labels.numel()
        #         total_correct_bits += (preds == labels.long()).sum().item()

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["labels"].float().to(device)

                out = model({"image": images})
                logits = out["logits"]

                loss = criterion(logits, labels)
                val_loss_sum += loss.item()

                preds = (logits.sigmoid() > 0.5).long()
                total_bits += labels.numel()
                total_correct_bits += (preds == labels.long()).sum().item()


        avg_val_loss = val_loss_sum / max(1, len(val_loader))
        bit_acc = total_correct_bits / max(1, total_bits)

        print(f"[epoch {epoch}] val loss: {avg_val_loss:.4f}, bit-accuracy: {bit_acc:.4f}")

        # ---- Save checkpoints ----
        last_ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(last_ckpt, ckpt_dir / "last.pth")
        print(f"  → Saved last checkpoint to {ckpt_dir / 'last.pth'}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = ckpt_dir / f"best_epoch_{epoch}.pth"
            torch.save(last_ckpt, best_path)
            print(f"  → Saved new BEST checkpoint to {best_path}")

    print("Training finished.")


if __name__ == "__main__":
    main()
