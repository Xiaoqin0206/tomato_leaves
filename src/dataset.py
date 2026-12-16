# -*- coding: utf-8 -*-
"""
dataset.py — 数据加载：Dataset + 预处理/增强 + DataLoader

增强策略参考旧版 cnn_train.py（horizontal_flip）并补充小角度旋转；
评估集不做增强，保证结果可复现。归一化统一用 ImageNet 均值方差
（预训练模型的要求，SimpleCNN 用同一套也不影响）。
"""
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[1]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TomatoLeafDataset(Dataset):
    """从 <root>/<类别名>/xxx.JPG 目录结构读取图片，标签 = 类别在 classes 中的索引"""

    def __init__(self, root: Path, classes: List[str], transform) -> None:
        self.root = Path(root)
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        for cls in classes:
            cls_dir = self.root / cls
            for p in sorted(cls_dir.iterdir()):
                if p.is_file():
                    self.samples.append((p, self.class_to_idx[cls]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def discover_classes(train_dir: Path) -> List[str]:
    """类别 = train 目录下的子文件夹名，按名称排序保证顺序固定"""
    return sorted(p.name for p in Path(train_dir).iterdir() if p.is_dir())


def build_dataloaders(cfg: Dict) -> Tuple[Dict[str, DataLoader], List[str]]:
    """按 config 构建 train/val/test 三个 DataLoader，返回 (loaders, 类别列表)"""
    size = tuple(cfg["image"]["size"])
    bs = cfg["training"]["batch_size"]
    nw = cfg["training"]["num_workers"]  # Windows 固定 0

    train_dir = ROOT / cfg["paths"]["train_dir"]
    val_dir = ROOT / cfg["paths"]["val_dir"]
    test_dir = ROOT / cfg["paths"]["test_dir"]
    classes = discover_classes(train_dir)

    train_tf = T.Compose([
        T.Resize(size),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = T.Compose([
        T.Resize(size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    g = torch.Generator().manual_seed(cfg["seed"])  # shuffle 顺序可复现
    loaders = {
        "train": DataLoader(
            TomatoLeafDataset(train_dir, classes, train_tf),
            batch_size=bs, shuffle=True, num_workers=nw, generator=g),
        "val": DataLoader(
            TomatoLeafDataset(val_dir, classes, eval_tf),
            batch_size=bs, shuffle=False, num_workers=nw),
        "test": DataLoader(
            TomatoLeafDataset(test_dir, classes, eval_tf),
            batch_size=bs, shuffle=False, num_workers=nw),
    }
    return loaders, classes
