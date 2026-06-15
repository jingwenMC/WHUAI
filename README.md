# WHUAI — CIFAR-10 Image Classification Experiments

武汉大学人工智能课程实验：CIFAR-10 图像分类 — kNN / MLP / CNN 模型对比、超参数网格搜索、过拟合缓解。

## 项目结构

```
WHUAI/
├── requirements.txt                 # Python 依赖
├── run_cifar10_experiments.py       # 主实验：控制变量法对比 kNN / MLP / CNN
├── run_comprehensive_grid.py        # 全网格搜索：kNN / MLP / CNN 超参数穷举
├── run_full_dataset.py              # 全量数据实验：50000 训练样本 + 200 epochs
├── run_overfit_mitigation.py        # 过拟合缓解：早停 / 数据增强 / 标签平滑 / Dropout
└── save_best_confusions.py          # 导出混淆矩阵 & 各类别 Recall CSV
```

## 实验

### 1. Baseline (`run_cifar10_experiments.py`)

在 12,000 张子集上进行控制变量实验，对比三种模型：

| 模型 | 方法 | 搜索的超参数 |
|------|------|-------------|
| **kNN** | StandardScaler → PCA(128) → kNN | k ∈ {1,3,5,9,15}, metric ∈ {euclidean, manhattan, cosine}, weights ∈ {uniform, distance} |
| **MLP** | 3 层全连接 + ReLU + Dropout + AdamW + CosineAnnealing | lr, hidden layers, dropout, batch_size |
| **CNN** | 3 层卷积 + BatchNorm + ReLU + MaxPool + AdaptiveAvgPool | lr, channels, dropout, batch_size |

输出训练曲线、混淆矩阵、超参数灵敏度图。

```bash
python run_cifar10_experiments.py --subset 12000 --epochs 100 --seed 42
python run_cifar10_experiments.py --subset 12000 --epochs 100 --only knn   # 仅跑 kNN
```

### 2. 网格搜索实验 (`run_comprehensive_grid.py`)

对三种模型进行全网格穷举搜索：

- **kNN**: `k` × `metric` × `weights` × `pca_dim` = 8 × 3 × 2 × 3 = 144 组
- **MLP / CNN**: `lr` × `structure` × `dropout` × `weight_decay` 全组合

```bash
python run_comprehensive_grid.py --subset 12000 --epochs 100
```

### 3. 完整数据集实验 (`run_full_dataset.py`)

使用全部 50,000 张训练样本，200 epochs，评估最优配置在完整数据集上的表现。

```bash
python run_full_dataset.py
```

### 4. 过拟合缓解实验 (`run_overfit_mitigation.py`)

在小样本（12K）场景下对比四种过拟合缓解策略：

- **Early Stopping** — patience=10, 验证集连续不提升则停止
- **Data Augmentation** — 随机裁剪 (random crop) + 水平翻转 (horizontal flip)
- **Label Smoothing** — 软化 one-hot 标签
- **Stronger Regularization** — 增大 Dropout(0.5) + Weight Decay(1e-3)

```bash
python run_overfit_mitigation.py
```

### 5. 导出混淆矩阵 (`save_best_confusions.py`)

导出最优配置下的混淆矩阵和各类别 Recall 到 CSV。

```bash
python save_best_confusions.py
```

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.12
- NumPy ≥ 2.4
- scikit-learn ≥ 1.9
- matplotlib ≥ 3.10
- tqdm ≥ 4.67

```bash
pip install -r requirements.txt
```

### 硬件

实验开发环境为**Apple Silicon (MPS)**。

## 数据

将 [CIFAR-10 Python version](https://www.cs.toronto.edu/~kriz/cifar.html) 下载并解压到 `data/cifar-10-batches-py/` 目录。预期文件结构：

```
data/cifar-10-batches-py/
├── data_batch_1
├── data_batch_2
├── data_batch_3
├── data_batch_4
├── data_batch_5
├── test_batch
└── batches.meta
```

## 核心技术

| 技术 | 用途 |
|------|------|
| PCA 降维 | 将 768D 手工特征压缩到 64/128/256D，加速 kNN |
| 2×2 average downsampling | 32×32→16×16，生成 768D 手工特征 |
| AdamW + CosineAnnealingLR | 神经网络优化，解耦权重衰减 + 余弦退火 |
| Stratified split | 按类别分层划分 train/val/test (60/20/20) |
| Early stopping | 基于验证集 accuracy 的耐心早停 |
| Data augmentation | 随机裁剪 + 水平翻转（仅 CNN 训练时）|
| Label smoothing | 防止过拟合，平滑交叉熵标签 |
| Random seed (42) | 全局固定随机种子，确保可复现 |

## 输出

所有输出写入 `report/` 和 `experiments/outputs/`：

- **figures/**: 训练 loss/accuracy 曲线、混淆矩阵热力图、超参数灵敏度折线图、过拟合 gap 柱状图
- **tables/**: CSV 结果表 + LaTeX 模型对比表 (`model_comparison.tex`)
- **outputs/**: JSON 训练历史 + 实验汇总 (`summary.json`)
