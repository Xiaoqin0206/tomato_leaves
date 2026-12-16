# -*- coding: utf-8 -*-
"""
train.py — 通用训练循环（三种 CNN 共用）

用法（CMD，项目根目录）：
    python src/train.py                        # 训练 config.yaml 里所有 enabled 的模型
    python src/train.py --model resnet18       # 只训一个
    python src/train.py --epochs 5             # 临时覆盖 epoch 数

每个模型输出到 runs/<模型名>_<时间戳>/：
    config_snapshot.yaml  本次运行的配置快照
    history.csv           逐 epoch 的 loss/acc（train 和 val）
    best_model.pt         val accuracy 最高的权重（含类别列表，供 evaluate.py 用）
    done.txt              结束标记 + 最优 val acc
"""
import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.dataset import build_dataloaders
from src.models import get_model, count_params

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def freeze_backbone(model: nn.Module, name: str) -> None:
    """冻结预训练主干，只训分类头（吸收自 notebook 的 DenseNet 冻结方案，CPU 提速关键）"""
    if name == "resnet18":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
    elif name == "mobilenet_v3_small":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier[-1].parameters():
            p.requires_grad = True
    # simple_cnn 无预训练主干，不冻结


def run_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return loss_sum / n, correct / n


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return loss_sum / n, correct / n


def train_model(name: str, cfg: dict, loaders, classes, device) -> Path:
    mcfg = cfg["models"][name]
    set_seed(cfg["seed"])

    model = get_model(name, num_classes=len(classes)).to(device)
    if mcfg.get("freeze", False):
        freeze_backbone(model, name)

    params_total = sum(p.numel() for p in model.parameters()) / 1e6
    params_train = count_params(model) / 1e6

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=mcfg["lr"])

    run_dir = ROOT / cfg["training"]["runs_dir"] / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    hist_path = run_dir / "history.csv"
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"])

    mode = "冻结主干只训头" if mcfg.get("freeze") else "全量训练"
    print(f"\n=== {name}（{mode}，总参数 {params_total:.2f}M / 可训练 {params_train:.2f}M，"
          f"epochs={mcfg['epochs']}）===")

    best_val_acc = -1.0
    for epoch in range(1, mcfg["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_one_epoch(model, loaders["train"], criterion, optimizer, device)
        va_loss, va_acc = eval_epoch(model, loaders["val"], criterion, device)
        secs = time.time() - t0
        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, f"{tr_loss:.4f}", f"{tr_acc:.4f}",
                 f"{va_loss:.4f}", f"{va_acc:.4f}", f"{secs:.0f}"])
        print(f"epoch {epoch:2d}/{mcfg['epochs']}  train_acc {tr_acc:.3f}  "
              f"val_acc {va_acc:.3f}  ({secs:.0f}s)")
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                "model_name": name,
                "state_dict": model.state_dict(),
                "classes": classes,
                "epoch": epoch,
                "val_acc": va_acc,
            }, run_dir / "best_model.pt")

    (run_dir / "done.txt").write_text(
        f"best val acc = {best_val_acc:.4f}\n", encoding="utf-8")
    print(f"完成 -> {run_dir}  (best val acc {best_val_acc:.3f})")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["simple_cnn", "resnet18", "mobilenet_v3_small"])
    ap.add_argument("--epochs", type=int, help="临时覆盖所有模型的 epoch 数")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if args.epochs:
        for m in cfg["models"].values():
            m["epochs"] = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    loaders, classes = build_dataloaders(cfg)
    print(f"数据：train {len(loaders['train'].dataset)} / val {len(loaders['val'].dataset)}"
          f" / test {len(loaders['test'].dataset)}，{len(classes)} 类")

    names = [args.model] if args.model else \
        [n for n, m in cfg["models"].items() if m.get("enabled")]
    for name in names:
        train_model(name, cfg, loaders, classes, device)


if __name__ == "__main__":
    main()
