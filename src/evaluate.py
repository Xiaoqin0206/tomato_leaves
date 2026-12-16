# -*- coding: utf-8 -*-
"""
evaluate.py — 在 test 集上评估训练好的 best_model.pt

用法（CMD，项目根目录）：
    python src/evaluate.py --run runs/resnet18_20261215_120000

输出到同一 run 目录：
    metrics.json          accuracy / macro precision / recall / F1 / 每类指标
    confusion_matrix.csv  10x10 混淆矩阵（行=真实，列=预测，含表头）

指标全部用 numpy 从混淆矩阵手算，不依赖 sklearn。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.dataset import build_dataloaders
from src.models import get_model

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def predict(model, loader) -> tuple:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        out = model(x)
        ps.append(out.argmax(1))
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def metrics_from_confusion(cm: np.ndarray) -> tuple:
    """cm[i, j] = 真实类别 i 被预测为类别 j 的次数"""
    n = cm.shape[0]
    per_class = {}
    precs, recs, f1s = [], [], []
    for i in range(n):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = float(tp / (tp + fp)) if tp + fp else 0.0
        rec = float(tp / (tp + fn)) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[i] = {"precision": prec, "recall": rec, "f1": f1,
                        "support": int(cm[i].sum())}
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
    return per_class, sum(precs) / n, sum(recs) / n, sum(f1s) / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run 目录名，如 runs/resnet18_20261215_120000")
    args = ap.parse_args()
    run_dir = ROOT / args.run

    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    model = get_model(ckpt["model_name"], num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    loaders, _ = build_dataloaders(cfg)

    y_true, y_pred = predict(model, loaders["test"])
    acc = float((y_true == y_pred).mean())

    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class, macro_p, macro_r, macro_f1 = metrics_from_confusion(cm)

    result = {
        "run": run_dir.name,
        "model": ckpt["model_name"],
        "best_epoch": ckpt["epoch"],
        "test_accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "per_class": {classes[i]: per_class[i] for i in range(len(classes))},
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    header = ",".join(["true\\pred"] + classes)
    lines = [header] + [
        ",".join([classes[i]] + [str(v) for v in cm[i]]) for i in range(len(classes))
    ]
    (run_dir / "confusion_matrix.csv").write_text(
        "\n".join(lines), encoding="utf-8")

    print(f"模型 {ckpt['model_name']}（epoch {ckpt['epoch']}，best val acc {ckpt['val_acc']:.3f}）")
    print(f"test accuracy = {acc:.4f}")
    print(f"macro P/R/F1  = {macro_p:.4f} / {macro_r:.4f} / {macro_f1:.4f}")
    print(f"输出：{run_dir / 'metrics.json'} 和 {run_dir / 'confusion_matrix.csv'}")


if __name__ == "__main__":
    main()
