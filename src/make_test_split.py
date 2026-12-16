# -*- coding: utf-8 -*-
"""
make_test_split.py — 从 data/train 分层抽样生成 data/test

用法（在项目根目录运行）：
    python src/make_test_split.py

功能：
1. 读取 config.yaml 的 seed / test_ratio / 路径
2. 每个类别内按固定 seed 随机抽取 test_ratio 比例的图片，移动到 data/test/<类别>/
3. 全部 10000 张图的去向写入 splits/split.json，保证划分可复现

防呆：data/test 已存在时直接退出，不会二次抽取。
"""
import json
import random
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # 项目根目录


def main() -> None:
    # 1. 读配置
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    seed = cfg["seed"]
    test_ratio = cfg["split"]["test_ratio"]
    train_dir = ROOT / cfg["paths"]["train_dir"]
    test_dir = ROOT / cfg["paths"]["test_dir"]
    split_file = ROOT / cfg["split"]["save_to"]

    # 2. 防呆检查
    if test_dir.exists():
        sys.exit(f"[中止] {test_dir} 已存在，疑似已划分过。如需重做，请先手动删除该目录。")
    if not train_dir.exists():
        sys.exit(f"[中止] 找不到 {train_dir}，请确认数据已移入 data/。")

    # 3. 分层抽样（类别按名称排序，文件按名称排序，保证顺序确定）
    rng = random.Random(seed)
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    records = []  # 每张图一条记录：{file, class, split}
    stats = {}

    for cls in classes:
        cls_dir = train_dir / cls
        files = sorted(p.name for p in cls_dir.iterdir() if p.is_file())
        n_test = round(len(files) * test_ratio)
        picked = set(rng.sample(files, n_test))  # 固定 seed 的随机抽样

        # 移动到 test/<类名>/
        (test_dir / cls).mkdir(parents=True)
        for name in picked:
            shutil.move(str(cls_dir / name), str(test_dir / cls / name))
            records.append({"file": f"{cls}/{name}", "class": cls, "split": "test"})
        for name in files:
            if name not in picked:
                records.append({"file": f"{cls}/{name}", "class": cls, "split": "train"})

        stats[cls] = {"train": len(files) - n_test, "test": n_test}
        print(f"{cls}: train {len(files) - n_test} / test {n_test}")

    # 4. 写 split.json
    split_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "test_ratio": test_ratio,
        "num_classes": len(classes),
        "classes": classes,
        "stats": stats,
        "records": records,
    }
    split_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total = len(records)
    n_test_total = sum(s["test"] for s in stats.values())
    print(f"\n完成：共 {total} 条记录，test 共 {n_test_total} 张，划分已写入 {split_file}")


if __name__ == "__main__":
    main()
