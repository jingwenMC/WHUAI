import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from run_cifar10_experiments import (
    CifarDataset,
    CLASS_NAMES,
    DATA_DIR,
    MLP,
    OUT_DIR,
    SmallCNN,
    flat_features,
    load_cifar10,
    set_seed,
    split_data,
    stratified_subset,
    train_model,
)

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "report" / "tables"

def save_recall(path: Path, matrix: np.ndarray) -> None:
    recalls = matrix.diagonal() / matrix.sum(axis=1)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "recall"])
        for name, recall in zip(CLASS_NAMES, recalls):
            writer.writerow([name, f"{recall:.4f}"])

def save_matrix(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", *CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([name, *row.tolist()])

def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed = 42
    set_seed(seed)
    x, y = load_cifar10()
    x, y = stratified_subset(x, y, 12000, seed)
    train, val, test = split_data(x, y, seed)
    x_train, y_train = train
    x_test, y_test = test

    knn = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=128, random_state=seed)),
            ("knn", KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="cosine")),
        ]
    )
    knn.fit(flat_features(x_train), y_train)
    knn_pred = knn.predict(flat_features(x_test))
    knn_cm = confusion_matrix(y_test, knn_pred)
    save_matrix(TABLE_DIR / "knn_confusion_matrix.csv", knn_cm)
    save_recall(TABLE_DIR / "knn_recall.csv", knn_cm)

    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    for name, model, flatten, batch_size, lr in [
        ("mlp", MLP((256, 128, 64), 0.3), True, 64, 0.001),
        ("cnn", SmallCNN((64, 128), 0.3), False, 64, 0.001),
    ]:
        set_seed(seed)
        train_ds = CifarDataset(train[0], train[1], mean, std, flatten)
        val_ds = CifarDataset(val[0], val[1], mean, std, flatten)
        test_ds = CifarDataset(test[0], test[1], mean, std, flatten)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
        result = train_model(model, train_loader, val_loader, test_loader, 100, lr, 1e-4, device)
        cm = confusion_matrix(y_test, result.y_pred)
        save_matrix(TABLE_DIR / f"{name}_confusion_matrix.csv", cm)
        save_recall(TABLE_DIR / f"{name}_recall.csv", cm)

if __name__ == "__main__":
    main()
