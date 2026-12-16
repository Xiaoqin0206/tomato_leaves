# -*- coding: utf-8 -*-
"""
benchmark.py — 实测 CPU 上各模型的训练速度，外推整轮训练耗时（不保存模型）

用法（CMD，项目根目录）：
    python src/benchmark.py
"""
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.dataset import build_dataloaders
from src.models import get_model
from src.train import freeze_backbone

ROOT = Path(__file__).resolve().parents[1]


def bench(name: str, cfg: dict, loaders, classes, n_batches: int = 6) -> None:
    mcfg = cfg["models"][name]
    model = get_model(name, num_classes=len(classes))
    if mcfg.get("freeze", False):
        freeze_backbone(model, name)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=mcfg["lr"])

    it = iter(loaders["train"])
    model.train()
    # 预热 1 个 batch（首次卷积有初始化开销，不计入）
    x, y = next(it)
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    t0 = time.time()
    for _ in range(n_batches):
        x, y = next(it)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    per_batch = (time.time() - t0) / n_batches

    n_train = len(loaders["train"])          # 8500/32 ≈ 266
    n_val = len(loaders["val"])              # 1000/32  ≈ 32，前向约为训练一半开销
    est_epoch = per_batch * (n_train + 0.5 * n_val)
    est_total = est_epoch * mcfg["epochs"]
    mode = "freeze" if mcfg.get("freeze") else "full"
    print(f"{name:20s} [{mode:6s}] 每 batch {per_batch:5.2f}s | "
          f"每 epoch ≈ {est_epoch / 60:5.1f} 分钟 | {mcfg['epochs']} epochs ≈ {est_total / 60:5.1f} 分钟")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    loaders, classes = build_dataloaders(cfg)
    print(f"实测中（train {len(loaders['train'].dataset)} 张，batch "
          f"{cfg['training']['batch_size']}，CPU）...\n")
    for name in ["simple_cnn", "resnet18", "mobilenet_v3_small"]:
        bench(name, cfg, loaders, classes)


if __name__ == "__main__":
    main()
