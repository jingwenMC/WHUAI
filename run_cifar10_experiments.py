import argparse
import csv
import json
import math
import os
import pickle
import platform
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 非交互后端，不弹窗
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cifar-10-batches-py"
OUT_DIR = ROOT / "experiments" / "outputs"
FIG_DIR = ROOT / "report" / "figures"
TABLE_DIR = ROOT / "report" / "tables"

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)  # Apple Silicon GPU 确定性

def load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")  # CIFAR-10 batch 为旧版 pickle 格式
    x = obj["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0  # [N,3,32,32] 归一化到 [0,1]
    y = np.asarray(obj["labels"], dtype=np.int64)
    return x, y

def load_cifar10() -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(1, 6):
        x, y = load_batch(DATA_DIR / f"data_batch_{i}")
        xs.append(x)
        ys.append(y)
    x, y = load_batch(DATA_DIR / "test_batch")
    xs.append(x)
    ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)  # 训练集 50000 + 测试集 10000 = 60000

def stratified_subset(x: np.ndarray, y: np.ndarray, total: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if total >= len(y):
        return x, y
    idx = np.arange(len(y))
    subset_idx, _ = train_test_split(idx, train_size=total, stratify=y, random_state=seed)  # 按类别分层抽样
    return x[subset_idx], y[subset_idx]

def split_data(x: np.ndarray, y: np.ndarray, seed: int):
    idx = np.arange(len(y))
    train_idx, temp_idx = train_test_split(idx, train_size=0.6, stratify=y, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, train_size=0.5, stratify=y[temp_idx], random_state=seed)  # 剩余40%再均分
    return (x[train_idx], y[train_idx]), (x[val_idx], y[val_idx]), (x[test_idx], y[test_idx])  # 60/20/20 划分

def downsample_16(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], 3, 16, 2, 16, 2).mean(axis=(3, 5))  # 2x2 区域平均，降维到 16x16

def flat_features(x: np.ndarray) -> np.ndarray:
    return downsample_16(x).reshape(x.shape[0], -1)  # 降采样后展平为 768 维

def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))  # 自动从首行推断列名
        writer.writeheader()
        writer.writerows(rows)

def plot_sensitivity(path: Path, rows: list[dict], x_key: str, y_key: str, title: str, xlabel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.2))
    labels = [str(r[x_key]) for r in rows]
    values = [float(r[y_key]) for r in rows]
    plt.plot(labels, values, marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(y_key)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def run_knn(train, val, test, seed: int) -> dict:
    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test
    x_train_f = flat_features(x_train)
    x_val_f = flat_features(x_val)
    x_test_f = flat_features(x_test)
    configs = []
    for k in [1, 3, 5, 9, 15]:
        configs.append({"n_neighbors": k, "weights": "uniform", "metric": "euclidean"})
    for metric in ["manhattan", "cosine"]:
        configs.append({"n_neighbors": 5, "weights": "uniform", "metric": metric})
    configs.append({"n_neighbors": 5, "weights": "distance", "metric": "euclidean"})

    rows = []
    best_pipe = None
    best_row = None
    for cfg in tqdm(configs, desc="kNN"):
        pipe = Pipeline([  # StandardScaler → PCA(128) → KNN
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=128, random_state=seed)),
            ("knn", KNeighborsClassifier(**cfg)),  # 解包配置字典
        ])
        pipe.fit(x_train_f, y_train)  # 在训练集上拟合整个pipeline
        val_pred = pipe.predict(x_val_f)
        test_pred = pipe.predict(x_test_f)
        row = {
            "model": "kNN",
            **cfg,
            "val_accuracy": accuracy_score(y_val, val_pred),
            "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
            "test_accuracy": accuracy_score(y_test, test_pred),
            "test_macro_f1": f1_score(y_test, test_pred, average="macro"),
        }
        rows.append(row)
        if best_row is None or row["val_accuracy"] > best_row["val_accuracy"]:  # 按验证集Accuracy选取最优
            best_row = row
            best_pipe = pipe
    write_csv(TABLE_DIR / "knn_results.csv", rows)
    k_rows = [r for r in rows if r["weights"] == "uniform" and r["metric"] == "euclidean"]
    plot_sensitivity(FIG_DIR / "knn_k_sensitivity.png", k_rows, "n_neighbors", "val_accuracy", "kNN k sensitivity", "k")
    metric_rows = [r for r in rows if r["n_neighbors"] == 5 and r["weights"] == "uniform"]
    plot_sensitivity(FIG_DIR / "knn_metric_sensitivity.png", metric_rows, "metric", "val_accuracy", "kNN metric sensitivity", "metric")
    test_pred = best_pipe.predict(x_test_f)
    cm = confusion_matrix(y_test, test_pred)
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, xticks_rotation=45, colorbar=False)  # 绘制混淆矩阵热力图
    ax.set_title("kNN best configuration confusion matrix")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "knn_confusion_matrix.png", dpi=200)
    plt.close()
    return {"rows": rows, "best": best_row}

class CifarDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, mean: np.ndarray, std: np.ndarray, flatten: bool):
        self.x = ((x - mean) / std).astype(np.float32)  # 通道级Z-score标准化
        self.y = y.astype(np.int64)
        self.flatten = flatten  # True=MLP展平, False=CNN保留空间

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = self.x[idx]
        if self.flatten:
            x = x.reshape(-1)
        return torch.from_numpy(x), torch.tensor(self.y[idx])

class MLP(nn.Module):
    def __init__(self, hidden: tuple[int, ...], dropout: float):
        super().__init__()
        layers = []
        in_dim = 3 * 32 * 32  # 3072维输入
        for h in hidden:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])  # 全连接→激活→丢弃
            in_dim = h
        layers.append(nn.Linear(in_dim, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class SmallCNN(nn.Module):
    def __init__(self, channels: tuple[int, int], dropout: float):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c2, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c2, 10))  # 全局池化后展平分类

    def forward(self, x):
        return self.classifier(self.features(x))

@dataclass
class TrainResult:
    best_val_accuracy: float
    best_val_macro_f1: float
    test_accuracy: float
    test_macro_f1: float
    history: list[dict]
    y_pred: list[int]

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()  # 切换到评估模式，关闭Dropout和BN训练行为
    ys, preds = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():  # 推理阶段不计算梯度，节省显存
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)  # 按batch加权累加loss
            preds.extend(logits.argmax(1).cpu().numpy().tolist())
            ys.extend(yb.cpu().numpy().tolist())
    return {
        "loss": total_loss / len(ys),
        "accuracy": accuracy_score(ys, preds),
        "macro_f1": f1_score(ys, preds, average="macro"),  # 十类F1的算术平均
        "y_true": ys,
        "y_pred": preds,
    }

def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader,
                epochs: int, lr: float, weight_decay: float, device: torch.device) -> TrainResult:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)  # AdamW解耦权重衰减
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)  # 余弦退火至接近0
    history = []
    best_state = None
    best_val = -math.inf
    best_f1 = -math.inf
    for epoch in tqdm(range(1, epochs + 1), desc=model.__class__.__name__, leave=False):
        model.train()
        total_loss = 0.0
        train_y, train_pred = [], []
        for xb, yb in train_loader:  # 遍历mini-batch
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)  # 清空梯度（set_to_none比zero更高效）
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 按AdamW规则更新参数
            total_loss += float(loss.item()) * len(yb)  # 按batch加权累加loss
            train_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())
            train_y.extend(yb.detach().cpu().numpy().tolist())
        scheduler.step()  # 每epoch更新一次学习率
        val_metrics = evaluate(model, val_loader, device)
        train_acc = accuracy_score(train_y, train_pred)
        item = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_y),
            "train_accuracy": train_acc,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(item)
        if val_metrics["accuracy"] > best_val:  # 验证集提升则保存最优参数
            best_val = val_metrics["accuracy"]
            best_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # 深拷贝模型权重
    model.load_state_dict(best_state)  # 恢复验证集最优参数
    test_metrics = evaluate(model, test_loader, device)
    return TrainResult(best_val, best_f1, test_metrics["accuracy"], test_metrics["macro_f1"], history, test_metrics["y_pred"])

def plot_history(path: Path, history: list[dict], title: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="Train")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def plot_cm(path: Path, y_true: np.ndarray, y_pred: list[int], title: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, xticks_rotation=45, colorbar=False)  # 绘制混淆矩阵热力图
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def run_neural(name: str, train, val, test, epochs: int, seed: int, device: torch.device) -> dict:
    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test
    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)  # 按通道计算均值，keepdims保持广播形状
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-6  # +1e-6防止除零
    flatten = name == "MLP"  # MLP需要展平，CNN保留空间结构
    configs = []
    if name == "MLP":
        for lr in [0.01, 0.001, 0.0001]:
            configs.append({"lr": lr, "hidden": (128, 64), "dropout": 0.3, "batch_size": 64, "weight_decay": 1e-4})
        for hidden in [(64,), (128, 64), (256, 128, 64)]:
            configs.append({"lr": 0.001, "hidden": hidden, "dropout": 0.3, "batch_size": 64, "weight_decay": 1e-4})
        for dropout in [0.1, 0.3, 0.5]:
            configs.append({"lr": 0.001, "hidden": (128, 64), "dropout": dropout, "batch_size": 64, "weight_decay": 1e-4})
        for batch in [32, 64, 128]:
            configs.append({"lr": 0.001, "hidden": (128, 64), "dropout": 0.3, "batch_size": batch, "weight_decay": 1e-4})
    else:
        for lr in [0.01, 0.001, 0.0001]:
            configs.append({"lr": lr, "channels": (32, 64), "dropout": 0.3, "batch_size": 64, "weight_decay": 1e-4})
        for channels in [(16, 32), (32, 64), (64, 128)]:
            configs.append({"lr": 0.001, "channels": channels, "dropout": 0.3, "batch_size": 64, "weight_decay": 1e-4})
        for dropout in [0.1, 0.3, 0.5]:
            configs.append({"lr": 0.001, "channels": (32, 64), "dropout": dropout, "batch_size": 64, "weight_decay": 1e-4})
        for batch in [32, 64, 128]:
            configs.append({"lr": 0.001, "channels": (32, 64), "dropout": 0.3, "batch_size": batch, "weight_decay": 1e-4})

    seen = set()
    unique_configs = []
    for cfg in configs:
        key = json.dumps({k: str(v) for k, v in cfg.items()}, sort_keys=True)
        if key not in seen:  # 去重：多个控制变量循环会产生同名配置
            seen.add(key)
            unique_configs.append(cfg)
    configs = unique_configs

    rows = []
    best = None
    best_result = None
    best_cfg = None
    train_ds = CifarDataset(x_train, y_train, mean, std, flatten)
    val_ds = CifarDataset(x_val, y_val, mean, std, flatten)
    test_ds = CifarDataset(x_test, y_test, mean, std, flatten)
    for cfg in tqdm(configs, desc=name):
        set_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
        if name == "MLP":
            model = MLP(cfg["hidden"], cfg["dropout"])
        else:
            model = SmallCNN(cfg["channels"], cfg["dropout"])
        result = train_model(model, train_loader, val_loader, test_loader, epochs, cfg["lr"], cfg["weight_decay"], device)
        row = {
            "model": name,
            "lr": cfg["lr"],
            "structure": str(cfg.get("hidden", cfg.get("channels"))),
            "dropout": cfg["dropout"],
            "batch_size": cfg["batch_size"],
            "weight_decay": cfg["weight_decay"],
            "best_val_accuracy": result.best_val_accuracy,
            "best_val_macro_f1": result.best_val_macro_f1,
            "test_accuracy": result.test_accuracy,
            "test_macro_f1": result.test_macro_f1,
            "epochs": epochs,
        }
        rows.append(row)
        if best is None or row["best_val_accuracy"] > best["best_val_accuracy"]:
            best = row
            best_result = result
            best_cfg = cfg
    write_csv(TABLE_DIR / f"{name.lower()}_results.csv", rows)
    with (OUT_DIR / f"{name.lower()}_best_history.json").open("w", encoding="utf-8") as f:
        json.dump(best_result.history, f, ensure_ascii=False, indent=2)
    plot_history(FIG_DIR / f"{name.lower()}_training_curve.png", best_result.history, f"{name} best configuration training curves")
    plot_cm(FIG_DIR / f"{name.lower()}_confusion_matrix.png", y_test, best_result.y_pred, f"{name} best configuration confusion matrix")
    lr_rows = [r for r in rows if r["structure"] == str((128, 64) if name == "MLP" else (32, 64)) and r["dropout"] == 0.3 and r["batch_size"] == 64]
    plot_sensitivity(FIG_DIR / f"{name.lower()}_lr_sensitivity.png", lr_rows, "lr", "best_val_accuracy", f"{name} learning-rate sensitivity", "learning rate")
    dropout_rows = [r for r in rows if r["lr"] == 0.001 and r["structure"] == str((128, 64) if name == "MLP" else (32, 64)) and r["batch_size"] == 64]
    plot_sensitivity(FIG_DIR / f"{name.lower()}_dropout_sensitivity.png", dropout_rows, "dropout", "best_val_accuracy", f"{name} dropout sensitivity", "dropout")
    return {"rows": rows, "best": best, "best_config": {k: str(v) for k, v in best_cfg.items()}}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", choices=["all", "knn", "mlp", "cnn"], default="all")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    x, y = load_cifar10()
    full_size = len(y)
    x, y = stratified_subset(x, y, args.subset, args.seed)
    train, val, test = split_data(x, y, args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")  # Apple Silicon > NVIDIA > CPU
    summary = {
        "full_dataset_size": full_size,
        "used_subset_size": len(y),
        "split": {"train": len(train[1]), "val": len(val[1]), "test": len(test[1])},
        "seed": args.seed,
        "epochs": args.epochs,
        "device": str(device),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
    }
    if args.only in ["all", "knn"]:
        summary["knn"] = run_knn(train, val, test, args.seed)
    if args.only in ["all", "mlp"]:
        summary["mlp"] = run_neural("MLP", train, val, test, args.epochs, args.seed, device)
    if args.only in ["all", "cnn"]:
        summary["cnn"] = run_neural("CNN", train, val, test, args.epochs, args.seed, device)
    with (OUT_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:4000])

if __name__ == "__main__":
    main()
