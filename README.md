# 番茄叶病害图像分类 —— 数据处理与三种 CNN 对比训练

> 团队项目交付文档（数据处理 + 模型搭建部分）
> 运行环境：Windows 11 + Python 3.14 + PyTorch 2.15（CPU）
> 更新日期：2026-12-15

---

## 一、项目概述

任务：给定番茄叶片图像，分类到 10 个类别（9 种病害 + 健康）。

本仓库覆盖分工中的两部分：

1. **数据集处理**：train/val/test 划分（可复现）、数据加载与增强
2. **三种 CNN 的训练与对比**：SimpleCNN（基线）/ ResNet18 / MobileNetV3-Small

框架为 PyTorch + torchvision。评估指标（accuracy / precision / recall / F1 /
混淆矩阵）由本项目一并产出，供负责报告的同学直接引用。

## 二、目录结构

```
番茄/
├── config.yaml               # 所有超参数、路径、随机种子（唯一配置入口）
├── requirements.txt          # 依赖清单
├── data/
│   ├── train/                # 8500 张（10 类 × 850），训练集
│   ├── val/                  # 1000 张（10 类 × 100），验证集（原 Kaggle val，未改动）
│   └── test/                 # 1500 张（10 类 × 150），测试集（脚本生成的独立集合）
├── splits/
│   └── split.json            # 10000 张图各自归属的完整记录（保证划分可复现）
├── src/
│   ├── make_test_split.py    # 生成 data/test 的划分脚本（一次性，已执行）
│   ├── dataset.py            # Dataset + 预处理/增强 + DataLoader
│   ├── models.py             # 三种 CNN 定义（统一接口）
│   ├── train.py              # 通用训练循环
│   ├── evaluate.py           # test 集评估（numpy 手算指标，无需 sklearn）
│   └── benchmark.py          # CPU 训练速度实测
├── runs/                     # 每次训练一个子目录，见下文
├── cnn_train.py              # （参考）旧版 Keras 1.x 基线代码，未使用
├── notebookc839600028.ipynb  # （参考）Kaggle 笔记：冻结 DenseNet121，val acc 94%
├── 报告模版.docx / 报告（模拟数据）.docx / 番茄.pptx
└── README.md                 # 本文件
```

## 三、数据说明

- 来源：Kaggle Tomato Leaf Disease 数据集（PlantVillage），共 10 类：

| 索引 | 类别 | train | val | test |
|---|---|---|---|---|
| 0 | Tomato___Bacterial_spot | 850 | 100 | 150 |
| 1 | Tomato___Early_blight | 850 | 100 | 150 |
| 2 | Tomato___Late_blight | 850 | 100 | 150 |
| 3 | Tomato___Leaf_Mold | 850 | 100 | 150 |
| 4 | Tomato___Septoria_leaf_spot | 850 | 100 | 150 |
| 5 | Tomato___Spider_mites Two-spotted_spider_mite | 850 | 100 | 150 |
| 6 | Tomato___Target_Spot | 850 | 100 | 150 |
| 7 | Tomato___Tomato_Yellow_Leaf_Curl_Virus | 850 | 100 | 150 |
| 8 | Tomato___Tomato_mosaic_virus | 850 | 100 | 150 |
| 9 | Tomato___healthy | 850 | 100 | 150 |

- **划分规则**：Kaggle 原始 train（10000 张）中，每类按 `seed=42` 随机抽 15%
  移入 test；原始 val（1000 张）原样保留作验证集。划分明细在
  `splits/split.json`，任何人重放可得到完全相同的 test 集合。
- **预处理**：统一 Resize 到 128×128；ImageNet 均值/方差归一化。
- **增强（仅训练集）**：随机水平翻转、±15° 随机旋转。验证/测试集不增强。

## 四、三种模型

| 模型 | 参数量 | 说明 |
|---|---|---|
| SimpleCNN | 0.27M | 从零训练的基线：3 个卷积块（32→16→8）+ Flatten + 128 全连接（结构对标旧版 `cnn_train.py`） |
| ResNet18 | 11.18M | ImageNet 预训练；第一轮冻结主干只训最后的 fc 层 |
| MobileNetV3-Small | 1.53M | ImageNet 预训练，轻量对比项；第一轮冻结主干只训 classifier 末层 |

统一接口：`forward` 输入 `(B, 3, H, W)`，输出 `(B, 10)`。
冻结策略参考了 Kaggle 笔记（notebookc839600028.ipynb）中 DenseNet121 冻结
+ 小分类头的做法——这在 CPU 训练条件下是关键的提速手段。

## 五、如何复现

以下命令均在项目根目录执行（CMD）。

```cmd
:: 1. 环境（首次）
pip install -r requirements.txt

:: 2. 训练三个模型（按 config.yaml 中 enabled 的模型）
python -X utf8 -m src.train
:: 只训一个：  python -X utf8 -m src.train --model resnet18
:: 临时改轮数：python -X utf8 -m src.train --epochs 3

:: 3. 评估某个训练结果（在 test 集上）
python -X utf8 -m src.evaluate --run runs/<目录名>

:: 4. （可选）实测训练速度
python -X utf8 -m src.benchmark
```

> 注意：`-X utf8` 是 Windows 控制台中文输出所需的开关；
> 所有超参在 `config.yaml` 修改，代码里没有硬编码数值。
> `data/test` 已由 `make_test_split.py` 生成（防呆：重复运行会自动退出），
> 复现划分不需要也不应该再次运行它。

## 六、训练产物（runs/ 目录）

每次训练生成 `runs/<模型名>_<时间戳>/`：

| 文件 | 内容 |
|---|---|
| `config_snapshot.yaml` | 本次训练的完整配置快照 |
| `history.csv` | 逐 epoch 的 train/val loss、acc、耗时（画训练曲线用） |
| `best_model.pt` | val accuracy 最高的权重（内含类别顺序，可直接评估） |
| `metrics.json` | evaluate.py 产出的 test 指标 |
| `confusion_matrix.csv` | 10×10 混淆矩阵（行=真实类别，列=预测类别） |
| `done.txt` | 结束标记与最优 val acc |

## 七、第一轮结果

训练配置：见各 run 目录 `config_snapshot.yaml`（seed=42，batch 32，输入 128×128）。
评估集：test（1500 张，10 类 × 150，与训练/验证集无重叠）。

| 模型 | 设定 | 参数量 | test acc | macro P | macro R | macro F1 | 训练耗时 |
|---|---|---|---|---|---|---|---|
| SimpleCNN | 从零训练 10 epoch | 0.27M | **0.8753** | **0.8795** | **0.8753** | **0.8718** | ~6 min |
| ResNet18 | 冻结主干 5 epoch | 11.18M（可训 0.01M） | 0.6887 | 0.6947 | 0.6887 | 0.6890 | ~4.5 min |
| MobileNetV3-Small | 冻结主干 5 epoch | 1.53M（可训 0.01M） | 0.7353 | 0.7374 | 0.7353 | 0.7332 | ~2 min |

run 目录：`runs/simple_cnn_20261215_224211` / `runs/resnet18_20261215_224916` /
`runs/mobilenet_v3_small_20261215_225340`（第二轮见七A/七B 节）

**结论与说明**：

- 第一轮最佳为 SimpleCNN（87.5%），但这**不能**解读为「小网络更好」：
  两个预训练模型冻结主干后可训练参数仅 0.01M，且 5 个 epoch 时
  val acc 仍在单调上升（ResNet18：0.37→0.49→0.56→0.59→0.64），
  处于明显欠训练状态，增加 epoch 数仍会继续提升。
- 每类详细指标见各 run 的 `metrics.json`，易混淆类别对见 `confusion_matrix.csv`。

## 七A、第二轮训练（进行中，如实记录）

**动机**：第一轮两个冻结预训练模型在 5 epoch 时 val acc 仍在单调上升，处于
欠训练状态，不足以与 SimpleCNN 公平比较。第二轮仅重训这两个模型
（SimpleCNN 结果沿用第一轮），epoch 数 5→15，其余设定不变（seed=42、
冻结主干、lr=1e-4）。

**命令**：

```cmd
python -X utf8 -m src.train --model resnet18
python -X utf8 -m src.train --model mobilenet_v3_small
```

> 注：本轮分两次命令执行。第一次尝试把两个模型写在同一条命令里
> （`--model resnet18 --model mobilenet_v3_small`），但该参数只接受单个值，
> 后者覆盖了前者，实际只训练了 MobileNetV3；发现后单独补跑 ResNet18。
> 如实记录在此，避免复现时踩同样的坑。

**MobileNetV3-Small 训练过程（15 epoch，冻结，run: mobilenet_v3_small_20261215_225855）**：

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val acc | .562 | .645 | .674 | .700 | .712 | .729 | .736 | .746 | .758 | .767 | .768 | .771 | .775 | .778 | .780 |

验证集准确率 15 个 epoch 单调上升后趋平，best val acc 0.780（epoch 15）。
test 集：accuracy **0.7967**，macro F1 **0.7963**（第一轮 5 epoch 时为
0.7353 / 0.7332，提升 +6.1pp）。

**ResNet18 训练过程（15 epoch，冻结，run: resnet18_20261215_230457）**：

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val acc | .375 | .504 | .561 | .615 | .623 | .634 | .648 | .680 | .673 | .669 | .678 | .700 | .693 | .694 | .718 |

验证集准确率持续上升但波动较大（.680→.673→.669 的回落），best val acc
0.718（epoch 15），尚未完全收敛。test 集：accuracy **0.7673**，macro F1
**0.7672**（第一轮 5 epoch 时为 0.6887 / 0.6890，提升 +7.9pp）。

## 七B、两轮总对比（最终交付数据）

| 模型 | 设定 | 轮次 | test acc | macro F1 | 最佳轮 |
|---|---|---|---|---|---|
| SimpleCNN | 从零训练 10 epoch | 1 | **0.8753** | **0.8718** | 第 1 轮（未重训） |
| MobileNetV3-Small | 冻结 15 epoch | 2 | 0.7967 | 0.7963 | 第 2 轮 |
| ResNet18 | 冻结 15 epoch | 2 | 0.7673 | 0.7672 | 第 2 轮 |

各轮明细：第一轮（5 epoch 冻结）ResNet18 0.6887 / MobileNetV3 0.7353；
第二轮 15 epoch 后两者分别提升 +7.9pp / +6.1pp，但仍未追上 SimpleCNN。

**结论**：在本项目设定（128×128 输入、CPU 训练、冻结主干）下，
SimpleCNN 以 0.27M 参数取得最优 test accuracy 0.8753。两个预训练模型
在冻结模式下仅 0.01M 可训练参数，15 epoch 后仍在爬升但增速放缓，
如需进一步提升可尝试：① 继续增加 epoch；② 解冻主干全量微调
（`freeze: false`，CPU 上约 3 倍时间）；③ 输入升到 224×224。
这些属于后续可选实验，不改变本轮交付结论。

## 八、写给报告组的要点

1. 三个模型在同一 test 集（1500 张）上评估，口径一致，结果直接可比。
2. 阅读顺序建议：先看 metrics.json 的 accuracy 和 macro F1，再看
   confusion_matrix.csv 找易混淆的类别对，最后用 history.csv 画收敛曲线。
3. 划分可复现：`splits/split.json` + `config.yaml`（seed=42）。
4. 第一轮 ResNet18 / MobileNetV3 均为「冻结主干」设定；若报告需要，
   可用 `freeze: false` 全量微调做第二轮（CPU 上约 3 倍时间）。
5. 性能参照：Kaggle 笔记（DenseNet121 冻结，数据划分不同）val acc 94%。
