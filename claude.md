# 项目：图像分类 —— 数据集处理 + 三种 CNN 对比训练

## 我的角色
负责「数据集处理」和「三种 CNN 模型的训练与对比」。我不需要你帮我做部署、前端或论文写作。

## 你必须遵守的工作原则
1. 先计划，后动手。任何涉及新建/修改文件的改动，先用自然语言写出：
   - 要改哪些文件
   - 每个文件做什么
   - 为什么这样做
   等我确认「可以」再执行。
2. 一次只做一件事。不要一口气生成十几个文件。按 Task 列表逐个推进。
3. 不许编造。不清楚数据集结构、类别数、图像尺寸时，先让我补充或先用脚本探测（如 `python -c` 打印目录树），不要假设。
4. 所有数据路径、超参数、随机种子都放在一个 `config.py` / `config.yaml` 里，不许散落在各个脚本中。
5. 每次修改后告诉我：改了什么、怎么验证、预期输出是什么。
6. 代码要能在我这台笔记本（Windows 11 + Python）上直接跑，路径用 `pathlib`，不要写死 `/home/xxx`。

## 技术约束
- Python 3.10+，PyTorch + torchvision 为主框架
- 数据加载：`Dataset` + `DataLoader`，`num_workers` 在 Windows 默认设 0
- 三种 CNN 候选（默认方案，可讨论调整）：
  1. 自建小型 CNN（SimpleCNN，作为 baseline）
  2. ResNet18（`torchvision.models.resnet18`，用预训练权重）
  3. MobileNetV3-Small（轻量对比）
- 固定随机种子，记录到 config
- 训练/验证/测试集划分要可复现，划分结果保存成 json
- 输出：每个模型的 accuracy / precision / recall / F1 / 混淆矩阵 + 训练曲线
- 结果统一存到 `runs/<模型名>_<时间戳>/`

## 目录约定
project/
├── config.yaml          # 所有超参和路径
├── data/                # 原始数据（只读，不修改）
├── splits/              # 划分后的 train/val/test 索引
├── src/
│   ├── dataset.py       # Dataset + 预处理 + 增强
│   ├── models.py        # 三种 CNN 定义
│   ├── train.py         # 通用训练循环
│   └── evaluate.py      # 指标与混淆矩阵
├── runs/                # 训练输出
└── requirements.txt

## 回答格式要求
- 给命令时用代码块标明是 CMD 还是 PowerShell
- 涉及可能覆盖/删除文件的操作用 ⚠️ 标注
- 结束时用一个简短的「下一步」提示，不要长篇总结