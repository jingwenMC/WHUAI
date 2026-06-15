import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))

from run_cifar10_experiments import (
    CifarDataset,
    FIG_DIR,
    MLP,
    OUT_DIR,
    SmallCNN,
    TABLE_DIR,
    evaluate,
    load_cifar10,
    plot_history,
    set_seed,
    split_data,
    stratified_subset,
)

class AugmentedCifarDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, mean: np.ndarray, std: np.ndarray, train: bool):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.int64)
        self.mean = mean.reshape(3, 1, 1).astype(np.float32)  # 将均值reshape为[3,1,1]以广播到[3,H,W]
        self.std = std.reshape(3, 1, 1).astype(np.float32)  # 同mean，用于标准化
        self.train = train  # True时执行数据增强，False时仅标准化

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = self.x[idx]
        if self.train:
            padded = np.pad(x, ((0, 0), (4, 4), (4, 4)), mode="reflect")  # 四周反射填充 4 像素，得到 40×40
            top = random.randint(0, 8)  # 随机裁剪起点
            left = random.randint(0, 8)  # 随机裁剪左边界起点 [0,8]
            x = padded[:, top : top + 32, left : left + 32]  # 裁回 32×32，实现平移增强
            if random.random() < 0.5:  # 50% 概率水平翻转
                x = x[:, :, ::-1].copy()  # 水平镜像
        x = ((x - self.mean) / self.std).astype(np.float32)  # 通道级 Z-score 标准化
        return torch.from_numpy(x), torch.tensor(self.y[idx])

@dataclass
class EarlyStopResult:
    best_val_accuracy: float
    best_val_macro_f1: float
    test_accuracy: float
    test_macro_f1: float
    best_epoch: int
    stopped_epoch: int
    history: list[dict]

def train_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    patience: int,
    label_smoothing: float,
) -> EarlyStopResult:
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)  # 标签平滑防过拟合
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)  # AdamW 解耦权重衰减
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)  # 余弦退火至 0
    best_state = None  # 最优模型参数
    best_val = -math.inf  # 初始化为负无穷
    best_f1 = -math.inf
    best_epoch = 0
    stale_epochs = 0  # 未提升的连续epoch计数
    history = []
    stopped_epoch = epochs
    for epoch in tqdm(range(1, epochs + 1), desc=model.__class__.__name__, leave=False):
        model.train()
        train_y, train_pred = [], []
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)  # 数据移至MPS/CPU
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            logits = model(xb)
            loss = criterion(logits, yb)  # 计算损失
            loss.backward()  # 反向传播
            optimizer.step()  # 参数更新
            total_loss += float(loss.item()) * len(yb)  # 加权累计
            train_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())  # 取每行最大值的索引作为预测
            train_y.extend(yb.detach().cpu().numpy().tolist())
        scheduler.step()  # 每epoch更新学习率
        val_metrics = evaluate(model, val_loader, device)
        train_acc = accuracy_score(train_y, train_pred)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_y),
                "train_accuracy": train_acc,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "lr": scheduler.get_last_lr()[0],
            }
        )
        if val_metrics["accuracy"] > best_val:  # 验证集 accuracy 提升，重置耐心计数器
            best_val = val_metrics["accuracy"]  # 更新最优值
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch  # 记录最优epoch
            stale_epochs = 0  # 重置耐心计数
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # 保存最优参数
        else:  # 验证集未提升
            stale_epochs += 1  # 耐心计数+1
            if stale_epochs >= patience:  # 连续 patience 轮未提升则早停
                stopped_epoch = epoch  # 记录停止epoch
                break  # 退出训练循环
    model.load_state_dict(best_state)  # 恢复最优验证参数
    test_metrics = evaluate(model, test_loader, device)
    return EarlyStopResult(
        best_val,
        best_f1,
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        best_epoch,
        stopped_epoch,
        history,
    )

def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def train_val_gap(history: list[dict], epoch: int) -> float:
    item = history[epoch - 1]
    return float(item["train_accuracy"]) - float(item["val_accuracy"])  # 量化过拟合程度

def main() -> None:
    seed = 42
    set_seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    x, y = load_cifar10()
    x, y = stratified_subset(x, y, 12000, seed)
    train, val, test = split_data(x, y, seed)
    x_train, y_train = train
    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    histories = {}

    mlp_train = CifarDataset(train[0], train[1], mean, std, True)
    mlp_val = CifarDataset(val[0], val[1], mean, std, True)
    mlp_test = CifarDataset(test[0], test[1], mean, std, True)
    mlp_configs = [
        {
            "name": "MLP early stop",
            "model": MLP((256, 128, 64), 0.3),
            "train_ds": mlp_train,
            "val_ds": mlp_val,
            "test_ds": mlp_test,
            "batch_size": 64,
            "lr": 0.001,
            "weight_decay": 1e-4,
            "patience": 10,
            "label_smoothing": 0.0,
        },
        {
            "name": "MLP stronger regularization",
            "model": MLP((256, 128, 64), 0.5),
            "train_ds": mlp_train,
            "val_ds": mlp_val,
            "test_ds": mlp_test,
            "batch_size": 64,
            "lr": 0.001,
            "weight_decay": 1e-3,
            "patience": 12,
            "label_smoothing": 0.05,
        },
    ]

    cnn_train_aug = AugmentedCifarDataset(train[0], train[1], mean, std, True)
    cnn_train_plain = AugmentedCifarDataset(train[0], train[1], mean, std, False)
    cnn_val = AugmentedCifarDataset(val[0], val[1], mean, std, False)
    cnn_test = AugmentedCifarDataset(test[0], test[1], mean, std, False)
    cnn_configs = [
        {
            "name": "CNN early stop",
            "model": SmallCNN((64, 128), 0.3),
            "train_ds": cnn_train_plain,
            "val_ds": cnn_val,
            "test_ds": cnn_test,
            "batch_size": 64,
            "lr": 0.001,
            "weight_decay": 1e-4,
            "patience": 10,
            "label_smoothing": 0.0,
        },
        {
            "name": "CNN augmentation + regularization",
            "model": SmallCNN((64, 128), 0.4),
            "train_ds": cnn_train_aug,
            "val_ds": cnn_val,
            "test_ds": cnn_test,
            "batch_size": 64,
            "lr": 0.001,
            "weight_decay": 5e-4,
            "patience": 15,
            "label_smoothing": 0.05,
        },
    ]

    for cfg in mlp_configs + cnn_configs:
        set_seed(seed)
        train_loader = DataLoader(cfg["train_ds"], batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
        val_loader = DataLoader(cfg["val_ds"], batch_size=256, shuffle=False, num_workers=0)
        test_loader = DataLoader(cfg["test_ds"], batch_size=256, shuffle=False, num_workers=0)
        result = train_with_early_stopping(
            cfg["model"],
            train_loader,
            val_loader,
            test_loader,
            100,
            cfg["lr"],
            cfg["weight_decay"],
            device,
            cfg["patience"],
            cfg["label_smoothing"],
        )
        key = cfg["name"].lower().replace(" ", "_").replace("+", "plus")
        histories[key] = result.history
        with (OUT_DIR / f"{key}_history.json").open("w", encoding="utf-8") as f:
            json.dump(result.history, f, ensure_ascii=False, indent=2)
        plot_history(FIG_DIR / f"{key}_curve.png", result.history, cfg["name"])
        rows.append(
            {
                "experiment": cfg["name"],
                "lr": cfg["lr"],
                "weight_decay": cfg["weight_decay"],
                "dropout_or_model": cfg["model"].__class__.__name__,
                "patience": cfg["patience"],
                "label_smoothing": cfg["label_smoothing"],
                "best_epoch": result.best_epoch,
                "stopped_epoch": result.stopped_epoch,
                "best_val_accuracy": result.best_val_accuracy,
                "test_accuracy": result.test_accuracy,
                "test_macro_f1": result.test_macro_f1,
                "gap_at_best": train_val_gap(result.history, result.best_epoch),
                "gap_at_stop": train_val_gap(result.history, len(result.history)),
            }
        )

    write_csv(TABLE_DIR / "overfit_mitigation_results.csv", rows)
    plt.figure(figsize=(8, 4.5))
    labels = [r["experiment"] for r in rows]
    x_pos = np.arange(len(labels))
    plt.bar(x_pos - 0.18, [float(r["gap_at_best"]) for r in rows], width=0.36, label="best epoch gap")
    plt.bar(x_pos + 0.18, [float(r["gap_at_stop"]) for r in rows], width=0.36, label="stop epoch gap")
    plt.xticks(x_pos, labels, rotation=20, ha="right")
    plt.ylabel("train accuracy - val accuracy")
    plt.title("Overfitting gap after mitigation")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "overfit_gap_comparison.png", dpi=200)
    plt.close()
    print(json.dumps(rows, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
