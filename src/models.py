# -*- coding: utf-8 -*-
"""
models.py — 三种 CNN 模型定义，统一接口：forward 输入 (B,3,H,W)，输出 (B,num_classes)

设计参考：notebookc839600028.ipynb（队友的 Kaggle 笔记，冻结 DenseNet121 + 小分类头，
val accuracy 94%）。我们吸收其分类头设计（BN + Dropout + 两层 FC）与学习率取值
（预训练模型 lr=1e-4），但按 claude.md 要求实现三个指定模型。
"""
from typing import Dict, Callable

import torch
import torch.nn as nn
from torchvision import models as tv_models


# ---------------------------------------------------------------------------
# 1. SimpleCNN —— 约 0.27M 参数
#    baseline：对标旧版 cnn_train.py 的 3 卷积块结构（32-16-8）+ Flatten 全连接头，
#    小参数量保证 CPU 可快速训练，用于衡量「从零训练一个小网络」的下限。
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 128x128x32
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                            # 64x64x32
            nn.Conv2d(32, 16, kernel_size=3, padding=1),  # 64x64x16
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                            # 32x32x16
            nn.Conv2d(16, 8, kernel_size=3, padding=1),   # 32x32x8
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                            # 16x16x8
        )
        self.classifier = nn.Sequential(
            # 输入 128x128 经 3 次池化 -> 16x16x8，Flatten 得 2048（与旧版 cnn_train.py 一致）
            nn.Flatten(),
            nn.Linear(8 * 16 * 16, 128),
            nn.BatchNorm1d(128),                           # 参考 notebook 的 BN 头设计
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 2. ResNet18 —— 约 11.2M 参数
#    ImageNet 预训练微调（替换最后的 fc 层），预训练特征 + 中等参数量，
#    对比维度：与 SimpleCNN 相比验证「迁移学习」带来的精度增益。
# ---------------------------------------------------------------------------
def build_resnet18(num_classes: int = 10) -> nn.Module:
    model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ---------------------------------------------------------------------------
# 3. MobileNetV3-Small —— 约 1.55M 参数
#    ImageNet 预训练轻量模型（替换 classifier 最后一层），对比维度：
#    精度换体积——参数量约为 ResNet18 的 1/7，看能否以更小代价接近其精度。
# ---------------------------------------------------------------------------
def build_mobilenet_v3_small(num_classes: int = 10) -> nn.Module:
    model = tv_models.mobilenet_v3_small(
        weights=tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    )
    # classifier 结构: Sequential(Linear(576,1024), Hardswish, Dropout, Linear(1024,1000))
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, num_classes)
    return model


# ---------------------------------------------------------------------------
# 统一工厂：get_model(name, num_classes) -> nn.Module
# 名字同时是 runs/<模型名>_<时间戳>/ 目录名和 config.yaml models 小节的 key。
# ---------------------------------------------------------------------------
MODEL_BUILDERS: Dict[str, Callable[[int], nn.Module]] = {
    "simple_cnn": SimpleCNN,
    "resnet18": build_resnet18,
    "mobilenet_v3_small": build_mobilenet_v3_small,
}


def get_model(name: str, num_classes: int = 10) -> nn.Module:
    if name not in MODEL_BUILDERS:
        raise KeyError(
            f"未知模型 {name!r}，可选：{sorted(MODEL_BUILDERS)}"
        )
    return MODEL_BUILDERS[name](num_classes)


def count_params(model: nn.Module) -> int:
    """可训练参数总数"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
