import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

FIG_DIR = ROOT.parent / "report" / "figures"
TABLE_DIR = ROOT.parent / "report" / "tables"
OUT_DIR = ROOT / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_full_cifar10():
    data_dir = ROOT.parent / "data" / "cifar-10-batches-py"
    import pickle
    xs, ys = [], []
    for i in range(1, 6):
        with open(data_dir / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="latin1")
        xs.append(d["data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
        ys.extend(d["labels"])  # 累积5个训练batch共50000张
    x = np.concatenate(xs, 0)  # 沿样本轴拼接
    return x, np.array(ys, dtype=np.int64)

def split_data(x, y, seed):
    from sklearn.model_selection import train_test_split
    tr, tmp = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed)  # 先分出60%训练集
    y_tmp = y[tmp]
    val_idx, tst_idx = train_test_split(tmp, test_size=0.5, stratify=y_tmp, random_state=seed)  # 剩余40%再均分
    return (x[tr], y[tr]), (x[val_idx], y[val_idx]), (x[tst_idx], y[tst_idx])

class CifarDataset(Dataset):
    def __init__(self, x_arr, y_arr, mean, std, flatten):
        self.x = ((x_arr - mean) / std).astype(np.float32)
        self.y = y_arr.astype(np.int64)
        self.flatten = flatten  # MLP需展平
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        v = self.x[i]
        if self.flatten:
            v = v.reshape(-1)
        return torch.from_numpy(v), torch.tensor(self.y[i])

class MLPModel(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        layers, d_in = [], 3072
        for h in hidden:
            layers.extend([nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout)])
            d_in = h
        layers.append(nn.Linear(d_in, 10))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class SmallCNN(nn.Module):
    def __init__(self, channels, dropout):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c2, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c2, 10))
    def forward(self, x): return self.classifier(self.features(x))

def evaluate(model, loader, device):
    model.eval()
    ys, preds, loss_sum = [], [], 0.0
    crit = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss_sum += crit(logits, yb).item() * len(yb)
            preds.extend(logits.argmax(1).cpu().tolist())
            ys.extend(yb.cpu().tolist())
    return {"loss": loss_sum / len(ys), "accuracy": accuracy_score(ys, preds),
            "macro_f1": f1_score(ys, preds, average="macro"), "y_true": ys, "y_pred": preds}

@dataclass
class TrainResult:
    best_val_accuracy: float
    best_val_macro_f1: float
    test_accuracy: float
    test_macro_f1: float
    history: list
    y_pred: list

def train_model(model, train_ldr, val_ldr, test_ldr, epochs, lr, wd, device):
    model.to(device)  # 将模型移至MPS/CPU
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_f1 = -math.inf, -math.inf
    best_state = None
    history = []
    for _ in range(1, epochs + 1):
        model.train()
        train_y, train_pred, total_loss = [], [], 0.0
        for xb, yb in train_ldr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)  # 清空梯度
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()  # 反向传播
            opt.step()  # 参数更新
            total_loss += loss.item() * len(yb)
            train_pred.extend(logits.argmax(1).detach().cpu().tolist())
            train_y.extend(yb.cpu().tolist())
        sched.step()  # 学习率更新
        vm = evaluate(model, val_ldr, device)
        history.append({"epoch": len(history) + 1, "train_loss": total_loss / len(train_y),
                         "train_accuracy": accuracy_score(train_y, train_pred),
                         "val_loss": vm["loss"], "val_accuracy": vm["accuracy"],
                         "val_macro_f1": vm["macro_f1"], "lr": sched.get_last_lr()[0]})
        if vm["accuracy"] > best_val:
            best_val, best_f1 = vm["accuracy"], vm["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}  # 保存最优参数
    model.load_state_dict(best_state)  # 恢复最优参数
    tm = evaluate(model, test_ldr, device)
    return TrainResult(best_val, best_f1, tm["accuracy"], tm["macro_f1"], history, tm["y_pred"])

def flat_features(x):
    n, c, h, w = x.shape
    out = np.zeros((n, c, h // 2, w // 2), dtype=np.float32)
    for i in range(h // 2):
        for j in range(w // 2):
            out[:, :, i, j] = x[:, :, 2 * i:2 * i + 2, 2 * j:2 * j + 2].mean(axis=(2, 3))
    return out.reshape(n, -1)

def run_knn_full(train, val, test, seed):
    x_tr, y_tr = train
    x_va, y_va = val
    x_te, y_te = test
    x_tr_f = flat_features(x_tr)
    x_va_f = flat_features(x_va)
    x_te_f = flat_features(x_te)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr_f)
    x_va_s = scaler.transform(x_va_f)
    x_te_s = scaler.transform(x_te_f)

    pca = PCA(n_components=64, random_state=seed)  # 网格搜索最优PCA维数
    x_tr_p = pca.fit_transform(x_tr_s)
    x_va_p = pca.transform(x_va_s)
    x_te_p = pca.transform(x_te_s)

    knn = KNeighborsClassifier(n_neighbors=15, metric="cosine", weights="distance")  # 网格搜索最优kNN配置
    knn.fit(x_tr_p, y_tr)
    val_pred = knn.predict(x_va_p)
    test_pred = knn.predict(x_te_p)

    row = {"model": "kNN (full)", "val_accuracy": accuracy_score(y_va, val_pred),
           "val_macro_f1": f1_score(y_va, val_pred, average="macro"),
           "test_accuracy": accuracy_score(y_te, test_pred),
           "test_macro_f1": f1_score(y_te, test_pred, average="macro"),
           "config": "k=15, cosine, distance, PCA=64"}
    return row

def plot_history(path, history, title):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="Train")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="Val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].grid(alpha=0.3); axes[1].legend()
    fig.suptitle(title)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

def plot_cm(path, y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(title); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

def main():
    seed = 42
    set_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")  # MPS优先
    epochs = 200

    x, y = load_full_cifar10()
    train, val, test = split_data(x, y, seed)
    x_train, y_train = train
    print(f"Full dataset: train={len(y_train)} val={len(val[1])} test={len(test[1])}")

    print("\n=== kNN (full dataset) ===")
    knn_row = run_knn_full(train, val, test, seed)
    plot_cm(FIG_DIR / "knn_confusion_matrix.png", test[1],
            KNeighborsClassifier(15, metric="cosine", weights="distance").fit(
                PCA(64, random_state=seed).fit_transform(
                    StandardScaler().fit_transform(flat_features(train[0]))), train[1]
            ).predict(PCA(64, random_state=seed).fit_transform(
                StandardScaler().fit_transform(flat_features(test[0])))), "kNN (full) confusion matrix")

    print("\n=== MLP (full dataset, 200 epochs) ===")
    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)  # 训练集通道均值
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-6  # 训练集通道标准差

    mlp_configs = [
        ((256, 128), 0.3, 0.001, 1e-3, "MLP"),
        ((128, 64), 0.3, 0.001, 1e-4, "MLP_small"),
    ]
    mlp_rows = []
    for hidden, do, lr, wd, name in mlp_configs:
        set_seed(seed)
        train_ds = CifarDataset(train[0], train[1], mean, std, True)
        val_ds = CifarDataset(val[0], val[1], mean, std, True)
        test_ds = CifarDataset(test[0], test[1], mean, std, True)
        train_ldr = DataLoader(train_ds, 64, shuffle=True, num_workers=0)
        val_ldr = DataLoader(val_ds, 256, shuffle=False, num_workers=0)
        test_ldr = DataLoader(test_ds, 256, shuffle=False, num_workers=0)
        model = MLPModel(hidden, do)
        result = train_model(model, train_ldr, val_ldr, test_ldr, epochs, lr, wd, device)
        row = {"model": name, "lr": lr, "hidden": str(hidden), "dropout": do, "wd": wd,
               "best_val_accuracy": result.best_val_accuracy, "test_accuracy": result.test_accuracy,
               "test_macro_f1": result.test_macro_f1}
        mlp_rows.append(row)
        plot_history(FIG_DIR / "mlp_training_curve.png", result.history, f"{name} training curves ({epochs} epochs)")
        plot_cm(FIG_DIR / "mlp_confusion_matrix.png", test[1], result.y_pred, f"{name} confusion matrix")
        with (OUT_DIR / "mlp_full_history.json").open("w") as f:
            json.dump(result.history, f, ensure_ascii=False, indent=2)

    print("\n=== CNN (full dataset, 200 epochs) ===")
    cnn_configs = [
        ((64, 128), 0.1, 0.01, 1e-4, "CNN"),
        ((32, 64), 0.3, 0.001, 1e-4, "CNN_baseline"),
    ]
    cnn_rows = []
    for ch, do, lr, wd, name in cnn_configs:
        set_seed(seed)
        train_ds = CifarDataset(train[0], train[1], mean, std, False)
        val_ds = CifarDataset(val[0], val[1], mean, std, False)
        test_ds = CifarDataset(test[0], test[1], mean, std, False)
        train_ldr = DataLoader(train_ds, 64, shuffle=True, num_workers=0)
        val_ldr = DataLoader(val_ds, 256, shuffle=False, num_workers=0)
        test_ldr = DataLoader(test_ds, 256, shuffle=False, num_workers=0)
        model = SmallCNN(ch, do)
        result = train_model(model, train_ldr, val_ldr, test_ldr, epochs, lr, wd, device)
        row = {"model": name, "lr": lr, "channels": str(ch), "dropout": do, "wd": wd,
               "best_val_accuracy": result.best_val_accuracy, "test_accuracy": result.test_accuracy,
               "test_macro_f1": result.test_macro_f1}
        cnn_rows.append(row)
        plot_history(FIG_DIR / "cnn_training_curve.png", result.history, f"{name} training curves ({epochs} epochs)")
        plot_cm(FIG_DIR / "cnn_confusion_matrix.png", test[1], result.y_pred, f"{name} confusion matrix")
        with (OUT_DIR / "cnn_full_history.json").open("w") as f:
            json.dump(result.history, f, ensure_ascii=False, indent=2)

    all_rows = [knn_row] + mlp_rows + cnn_rows

    print("\n=== Full Dataset Results ===")
    for r in all_rows:
        print(json.dumps({k: v for k, v in r.items() if k != 'config'}, ensure_ascii=False, default=str))

    table_path = TABLE_DIR / "model_comparison.tex"
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
             "模型 & 验证Acc(\\%) & 测试Acc(\\%) & 测试Macro-F1(\\%) & 配置 \\\\", "\\midrule"]
    for r in all_rows:
        va = r.get("best_val_accuracy", r.get("val_accuracy", 0))
        cfg_raw = r.get("config", str(r.get("hidden", str(r.get("channels", "")))))
        lines.append(f"{r['model']} & {va*100:.2f} & {r['test_accuracy']*100:.2f} & {r['test_macro_f1']*100:.2f} & {cfg_raw} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (OUT_DIR / "full_dataset_summary.json").open("w") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2, default=str)

if __name__ == "__main__":
    main()
