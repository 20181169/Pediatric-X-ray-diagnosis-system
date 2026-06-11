"""
Multi-Label 분류기 학습.
- 실제 데이터 + PGGAN 합성 데이터를 함께 사용
- 평가: 클래스별 AUROC, mean AUROC
"""

import _bootstrap  # noqa: F401

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from src.data import DISEASE_LABELS, PediatricXrayDataset
from src.classifier import MultiLabelXrayClassifier, compute_pos_weight


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x).cpu()
            all_logits.append(logits)
            all_targets.append(y)
    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    probs = 1 / (1 + np.exp(-logits))

    aurocs = {}
    for i, name in enumerate(DISEASE_LABELS):
        if targets[:, i].sum() == 0 or targets[:, i].sum() == len(targets):
            continue
        aurocs[name] = roc_auc_score(targets[:, i], probs[:, i])
    aurocs["mean"] = float(np.mean(list(aurocs.values())))
    return aurocs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--val_csv", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--synth_csv", type=str, default=None,
                        help="PGGAN 합성 이미지 + pseudo-label CSV (선택)")
    parser.add_argument("--synth_image_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="./outputs/classifier")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = PediatricXrayDataset(args.train_csv, args.image_dir, args.image_size, train=True)
    val_ds = PediatricXrayDataset(args.val_csv, args.image_dir, args.image_size, train=False)

    if args.synth_csv and args.synth_image_dir:
        synth_ds = PediatricXrayDataset(
            args.synth_csv, args.synth_image_dir, args.image_size, train=True,
        )
        train_ds = ConcatDataset([train_ds, synth_ds])
        print(f"[증강] 실제 + 합성 = {len(train_ds)} 샘플")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=4, pin_memory=True)

    # 클래스 불균형 보정
    base_df = train_ds.datasets[0].df if isinstance(train_ds, ConcatDataset) else train_ds.df
    counts = [int(base_df[name].sum()) for name in DISEASE_LABELS]
    pos_weight = compute_pos_weight(counts, len(base_df)).to(device)

    model = MultiLabelXrayClassifier(num_labels=len(DISEASE_LABELS)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_mean = 0.0
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs}")
        running = 0.0
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running = 0.9 * running + 0.1 * loss.item()
            pbar.set_postfix(loss=f"{running:.4f}")
        scheduler.step()

        aurocs = evaluate(model, val_loader, device)
        print(f"[val] mean AUROC = {aurocs['mean']:.4f}")
        for name, v in aurocs.items():
            if name != "mean":
                print(f"  - {name}: {v:.4f}")

        if aurocs["mean"] > best_mean:
            best_mean = aurocs["mean"]
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
            print(f"[저장] best.pt (mean AUROC={best_mean:.4f})")


if __name__ == "__main__":
    main()
