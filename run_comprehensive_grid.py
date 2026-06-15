import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 非交互后端
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

FIG_DIR = ROOT.parent / "report" / "figures"
TABLE_DIR = ROOT.parent / "report" / "tables"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

def load_cifar10(data_dir: str = None) -> tuple[np.ndarray, np.ndarray]:
    if data_dir is None:
        data_dir = ROOT.parent / "data" / "cifar-10-batches-py"

    def unpickle(file):
        import pickle
        with open(file, "rb") as fo:
            return pickle.load(fo, encoding="bytes")

    xs, ys = [], []
    data_dir = Path(data_dir)
    for i in range(1, 6):
        batch = unpickle(data_dir / f"data_batch_{i}")
        xs.append(batch[b"data"])  # 旧版 pickle 用 bytes key
        ys.extend(batch[b"labels"])
    test_batch = unpickle(data_dir / "test_batch")
    xs.append(test_batch[b"data"])
    ys.extend(test_batch[b"labels"])
    x = np.concatenate(xs, axis=0).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0  # 拼接 60000 张，归一化
    return x, np.array(ys, dtype=np.int64)

def stratified_subset(x: np.ndarray, y: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    if n == len(y):  # 全量数据，不需子集
        return x, y
    indices = np.arange(len(y))
    selected, _ = train_test_split(
        indices, train_size=n, stratify=y, random_state=seed
    )
    return x[selected], y[selected]  # 按类别分层抽样子集

def split_data(x: np.ndarray, y: np.ndarray, seed: int):
    from sklearn.model_selection import train_test_split

    tr, val_idx = train_test_split(
        np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed
    )
    val, test_idx = train_test_split(
        val_idx, test_size=0.5, stratify=y[val_idx], random_state=seed
    )
    return (
        (x[tr], y[tr]),
        (x[val], y[val]),
        (x[test_idx], y[test_idx]),
    )

def set_seed(seed: int) -> None:
    random = __import__("random")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def flat_features(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    out = np.zeros((n, c, h // 2, w // 2), dtype=np.float32)  # 分配2x2平均降采样结果空间
    for i in range(h // 2):
        for j in range(w // 2):
            out[:, :, i, j] = x[:, :, 2 * i : 2 * i + 2, 2 * j : 2 * j + 2].mean(axis=(2, 3))
    return out.reshape(n, -1)  # 展平为768维特征向量

class SmallCNN(nn.Module):
    def __init__(self, channels: tuple[int, int], dropout: float):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c2, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c2, 10))  # 全局池化后展平+丢弃+全连接分类

    def forward(self, x):
        return self.classifier(self.features(x))

class MLPModel(nn.Module):
    def __init__(self, hidden: tuple[int, ...], dropout: float):
        super().__init__()
        layers = []
        in_dim = 3 * 32 * 32
        for h in hidden:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = h
        layers.append(nn.Linear(in_dim, 10))
        self.net = nn.Sequential(*layers)  # 拼接[Linear,ReLU,Dropout]序列

    def forward(self, x):
        return self.net(x)

class CifarDataset(Dataset):
    def __init__(self, x_arr: np.ndarray, y_arr: np.ndarray, mean: np.ndarray, std: np.ndarray, flatten: bool):
        self.x = ((x_arr - mean) / std).astype(np.float32)
        self.y = y_arr.astype(np.int64)
        self.flatten = flatten  # MLP展平输入，CNN保留空间

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx]
        if self.flatten:
            x = x.reshape(-1)
        return torch.from_numpy(x), torch.tensor(self.y[idx])

@dataclass
class TrainResult:
    best_val_accuracy: float
    best_val_macro_f1: float
    test_accuracy: float
    test_macro_f1: float
    history: list[dict]
    y_pred: list[int]

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()  # 评估模式
    ys, preds = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():  # 不计算梯度
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)  # 按batch加权累计loss
            preds.extend(logits.argmax(1).cpu().numpy().tolist())
            ys.extend(yb.cpu().numpy().tolist())
    return {
        "loss": total_loss / len(ys),
        "accuracy": accuracy_score(ys, preds),
        "macro_f1": f1_score(ys, preds, average="macro"),
        "y_true": ys,
        "y_pred": preds,
    }

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> TrainResult:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)  # AdamW解耦权重衰减
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)  # 余弦退火学习率
    history = []
    best_state = None
    best_val = -math.inf
    best_f1 = -math.inf
    for _ in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        train_y, train_pred = [], []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()  # 反向传播
            optimizer.step()  # 参数更新
            total_loss += float(loss.item()) * len(yb)  # 按batch加权累计loss
            train_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())
            train_y.extend(yb.detach().cpu().numpy().tolist())
        scheduler.step()  # 学习率步进
        val_metrics = evaluate(model, val_loader, device)
        train_acc = accuracy_score(train_y, train_pred)
        item = {
            "epoch": len(history) + 1,
            "train_loss": total_loss / len(train_y),
            "train_accuracy": train_acc,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(item)
        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            best_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # 保存最优参数
    model.load_state_dict(best_state)  # 恢复最优参数后测试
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
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def plot_sensitivity(path: Path, rows: list[dict], x_key: str, y_key: str, title: str, xlabel: str) -> None:
    if not rows:
        return
    xs = [r[x_key] for r in rows]
    ys = [r[y_key] for r in rows]
    sorted_pairs = sorted(zip(xs, ys), key=lambda p: str(p[0]))
    xs, ys = zip(*sorted_pairs)
    plt.figure(figsize=(5, 3.5))
    plt.plot([str(x) for x in xs], ys, "o-", markersize=6)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(y_key.replace("_", " ").title())
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def run_knn_grid(
    x_train_f: np.ndarray, y_train,
    x_val_f: np.ndarray, y_val,
    x_test_f: np.ndarray, y_test,
    seed: int,
):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    k_values = [1, 3, 5, 7, 9, 11, 13, 15]
    metrics = ["euclidean", "manhattan", "cosine"]
    weights = ["uniform", "distance"]
    pca_dims = [64, 128, 256]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_f)
    x_val_scaled = scaler.transform(x_val_f)
    x_test_scaled = scaler.transform(x_test_f)

    best_row = None
    best_pipe = None
    best_pca = None
    best_x_test_pca = None
    rows = []

    total = len(k_values) * len(metrics) * len(weights) * len(pca_dims)
    pbar = tqdm(total=total, desc="kNN full grid")

    for pca_dim in pca_dims:  # 遍历PCA维度 [64,128,256]
        pca = PCA(n_components=pca_dim, random_state=seed)
        x_train_pca = pca.fit_transform(x_train_scaled)
        x_val_pca = pca.transform(x_val_scaled)
        x_test_pca = pca.transform(x_test_scaled)

        for k, metric, weight in product(k_values, metrics, weights):  # 笛卡尔积，全网格遍历
            knn = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weight)
            knn.fit(x_train_pca, y_train)
            val_pred = knn.predict(x_val_pca)
            test_pred = knn.predict(x_test_pca)
            row = {
                "model": "kNN",
                "pca_dim": pca_dim,
                "n_neighbors": k,
                "metric": metric,
                "weights": weight,
                "val_accuracy": accuracy_score(y_val, val_pred),
                "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
                "test_accuracy": accuracy_score(y_test, test_pred),
                "test_macro_f1": f1_score(y_test, test_pred, average="macro"),
            }
            rows.append(row)
            if best_row is None or row["val_accuracy"] > best_row["val_accuracy"]:
                best_row = row
                best_pipe = knn
                best_pca = pca  # 保存最优PCA模型供后续预测
                best_x_test_pca = x_test_pca  # 保存最优PCA对应的测试集投影
            pbar.update(1)
    pbar.close()

    write_csv(TABLE_DIR / "knn_grid_results.csv", rows)

    best_pca = best_row["pca_dim"]
    pca_rows = [r for r in rows if r["pca_dim"] == best_pca]

    k_rows = [r for r in pca_rows if r["weights"] == "uniform" and r["metric"] == "euclidean"]
    plot_sensitivity(FIG_DIR / "knn_k_sensitivity.png", k_rows, "n_neighbors", "val_accuracy",
                     "kNN $k$ sensitivity (PCA={})".format(best_pca), "$k$")

    metric_rows = [r for r in pca_rows if r["n_neighbors"] == best_row["n_neighbors"] and r["weights"] == "uniform"]
    plot_sensitivity(FIG_DIR / "knn_metric_sensitivity.png", metric_rows, "metric", "val_accuracy",
                     "kNN metric sensitivity", "metric")

    if best_pipe is not None and best_x_test_pca is not None:
        test_pred = best_pipe.predict(best_x_test_pca)
        cm_fig = confusion_matrix(y_test, test_pred)
        fig, ax = plt.subplots(figsize=(7, 7))
        ConfusionMatrixDisplay(cm_fig, display_labels=CLASS_NAMES).plot(ax=ax, xticks_rotation=45, colorbar=False)
        ax.set_title("kNN best configuration confusion matrix")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "knn_confusion_matrix.png", dpi=200)
        plt.close()

    return rows, best_row

def run_neural_grid(
    name: str,
    train, val, test,
    epochs: int,
    seed: int,
    device: torch.device,
):
    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test
    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    flatten = name == "MLP"

    if name == "MLP":
        lr_values = [0.01, 0.001, 0.0001]
        hidden_values = [(128, 64), (256, 128), (256, 128, 64)]
        dropout_values = [0.1, 0.3, 0.5]
        bs_values = [64]
        wd_values = [1e-4, 1e-3]
        param_keys = ["hidden", "dropout", "batch_size"]
        param_values = list(product(hidden_values, dropout_values, bs_values))
    else:
        lr_values = [0.01, 0.001, 0.0001]
        channel_values = [(16, 32), (32, 64), (64, 128)]
        dropout_values = [0.1, 0.3, 0.5]
        bs_values = [64]
        wd_values = [1e-4, 1e-3]
        param_keys = ["channels", "dropout", "batch_size"]
        param_values = list(product(channel_values, dropout_values, bs_values))

    total = len(lr_values) * len(param_values) * len(wd_values)
    rows = []
    best_row = None
    best_result = None
    pbar = tqdm(total=total, desc=f"{name} full grid")

    train_ds = CifarDataset(x_train, y_train, mean, std, flatten)
    val_ds = CifarDataset(x_val, y_val, mean, std, flatten)
    test_ds = CifarDataset(x_test, y_test, mean, std, flatten)

    for lr, (p1, p2, bs), wd in product(lr_values, param_values, wd_values):  # 全网格遍历
        set_seed(seed)

        if name == "MLP":
            cfg = {"lr": lr, "hidden": p1, "dropout": p2, "batch_size": bs, "weight_decay": wd}
            model = MLPModel(p1, p2)
        else:
            cfg = {"lr": lr, "channels": p1, "dropout": p2, "batch_size": bs, "weight_decay": wd}
            model = SmallCNN(p1, p2)

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

        result = train_model(model, train_loader, val_loader, test_loader, epochs, lr, wd, device)

        row = {
            "model": name,
            "lr": lr,
            "structure": str(p1),
            "dropout": p2,
            "batch_size": bs,
            "weight_decay": wd,
            "best_val_accuracy": result.best_val_accuracy,
            "best_val_macro_f1": result.best_val_macro_f1,
            "test_accuracy": result.test_accuracy,
            "test_macro_f1": result.test_macro_f1,
            "epochs": epochs,
        }
        rows.append(row)
        if best_row is None or row["best_val_accuracy"] > best_row["best_val_accuracy"]:
            best_row = row
            best_result = result

        pbar.update(1)
        if device.type == "mps":  # Apple Silicon GPU
            torch.mps.empty_cache()  # 释放MPS内存，防止累积降速
    pbar.close()

    write_csv(TABLE_DIR / f"{name.lower()}_grid_results.csv", rows)

    if best_result and best_row:
        with (OUT_DIR / f"{name.lower()}_best_grid_history.json").open("w", encoding="utf-8") as f:
            json.dump(best_result.history, f, ensure_ascii=False, indent=2)
        plot_history(FIG_DIR / f"{name.lower()}_training_curve.png", best_result.history,
                     f"{name} best training curves ({epochs} epochs)")
        plot_cm(FIG_DIR / f"{name.lower()}_confusion_matrix.png", y_test, best_result.y_pred,
                f"{name} best confusion matrix")

        lr_rows = [r for r in rows if r["structure"] == str(best_row["structure"]) and
                    r["dropout"] == best_row["dropout"] and
                    r["batch_size"] == best_row["batch_size"] and
                    r["weight_decay"] == best_row["weight_decay"]]
        plot_sensitivity(FIG_DIR / f"{name.lower()}_lr_sensitivity.png", lr_rows, "lr",
                         "best_val_accuracy", f"{name} lr sensitivity", "learning rate")

        str_rows = [r for r in rows if r["lr"] == best_row["lr"] and
                    r["dropout"] == best_row["dropout"] and
                    r["batch_size"] == best_row["batch_size"] and
                    r["weight_decay"] == best_row["weight_decay"]]
        plot_sensitivity(FIG_DIR / f"{name.lower()}_structure_sensitivity.png", str_rows, "structure",
                         "best_val_accuracy", f"{name} structure sensitivity", "structure")

        do_rows = [r for r in rows if r["lr"] == best_row["lr"] and
                    r["structure"] == str(best_row["structure"]) and
                    r["batch_size"] == best_row["batch_size"] and
                    r["weight_decay"] == best_row["weight_decay"]]
        plot_sensitivity(FIG_DIR / f"{name.lower()}_dropout_sensitivity.png", do_rows, "dropout",
                         "best_val_accuracy", f"{name} dropout sensitivity", "dropout")

        bs_rows = [r for r in rows if r["lr"] == best_row["lr"] and
                    r["structure"] == str(best_row["structure"]) and
                    r["dropout"] == best_row["dropout"] and
                    r["weight_decay"] == best_row["weight_decay"]]
        plot_sensitivity(FIG_DIR / f"{name.lower()}_batch_sensitivity.png", bs_rows, "batch_size",
                         "best_val_accuracy", f"{name} batch_size sensitivity", "batch size")

        wd_rows = [r for r in rows if r["lr"] == best_row["lr"] and
                    r["structure"] == str(best_row["structure"]) and
                    r["dropout"] == best_row["dropout"] and
                    r["batch_size"] == best_row["batch_size"]]
        plot_sensitivity(FIG_DIR / f"{name.lower()}_wd_sensitivity.png", wd_rows, "weight_decay",
                         "best_val_accuracy", f"{name} weight_decay sensitivity", "weight decay")

    return rows, best_row

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", choices=["all", "knn", "mlp", "cnn"], default="all")
    args = parser.parse_args()

    set_seed(args.seed)

    x, y = load_cifar10()
    x, y = stratified_subset(x, y, args.subset, args.seed)
    train, val, test = split_data(x, y, args.seed)
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    summary = {
        "seed": args.seed,
        "subset_size": args.subset,
        "train_size": len(train[1]),
        "val_size": len(val[1]),
        "test_size": len(test[1]),
        "epochs": args.epochs,
        "device": str(device),
    }

    if args.only in ("all", "knn"):
        print("\n=== kNN Full Grid Search ===")
        x_tr_f = flat_features(train[0])
        x_va_f = flat_features(val[0])
        x_te_f = flat_features(test[0])
        knn_rows, knn_best = run_knn_grid(
            x_tr_f, train[1], x_va_f, val[1], x_te_f, test[1], args.seed
        )
        summary["knn_best"] = knn_best

    if args.only in ("all", "mlp"):
        print("\n=== MLP Full Grid Search ===")
        mlp_rows, mlp_best = run_neural_grid(
            "MLP", train, val, test, args.epochs, args.seed, device
        )
        summary["mlp_best"] = mlp_best

    if args.only in ("all", "cnn"):
        print("\n=== CNN Full Grid Search ===")
        cnn_rows, cnn_best = run_neural_grid(
            "CNN", train, val, test, args.epochs, args.seed, device
        )
        summary["cnn_best"] = cnn_best

    with (OUT_DIR / "grid_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print("\n=== Best Configurations ===")
    for model_key in ["knn_best", "mlp_best", "cnn_best"]:
        if model_key in summary:
            b = summary[model_key]
            print(f"{model_key}: {json.dumps(b, ensure_ascii=False, default=str)}")

if __name__ == "__main__":
    main()
