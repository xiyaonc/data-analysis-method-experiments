"""评测 chenyaofo/pytorch-cifar-models 的 CIFAR-10 预训练模型。

注意：这些模型是在 CIFAR-10 训练集上训练的。使用前必须检查课堂数据
是否与 CIFAR-10 训练集存在精确或近似重复。
"""
from __future__ import annotations

import json
import os
import ssl
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torchvision import datasets, transforms

from data import FIG, OUTPUT, ROOT, load_train
from visualize import plot_confusion_matrix


MODELS = ["cifar10_resnet56", "cifar10_resnet32", "cifar10_repvgg_a0"]
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
CIFAR_MODELS_DIR = Path(
    os.environ.get("CIFAR_MODELS_DIR", ROOT / "data" / "pretrained" / "cifar_models")
)
CIFAR10_DATA_DIR = Path(
    os.environ.get("CIFAR10_DATA_DIR", ROOT / "data" / "cifar10")
)


def load_model(name: str):
    ssl._create_default_https_context = ssl._create_unverified_context
    if CIFAR_MODELS_DIR.is_dir() and any(CIFAR_MODELS_DIR.iterdir()):
        model = torch.hub.load(
            str(CIFAR_MODELS_DIR), name, source="local",
            pretrained=True, trust_repo=True,
        )
    else:
        model = torch.hub.load(
            "chenyaofo/pytorch-cifar-models", name,
            pretrained=True, trust_repo=True,
        )
    model.eval()
    return model


@torch.no_grad()
def predict(model, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    preds = []
    for start in range(0, len(X), batch_size):
        batch = torch.stack([tf(img) for img in X[start:start + batch_size]])
        preds.append(model(batch).argmax(dim=1).numpy())
    return np.concatenate(preds, axis=0)


def average_hash(img: np.ndarray, size: int = 8) -> np.ndarray:
    gray = Image.fromarray(img).convert("L").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    return (arr > arr.mean()).flatten()


def near_duplicate_check(X_ours: np.ndarray, max_cifar: int = 10000) -> dict:
    """用 8x8 平均哈希检查精确/近似重复（不是严格证明，只作风险检查）。"""
    ds = datasets.CIFAR10(str(CIFAR10_DATA_DIR), train=True, download=True, transform=None)
    n = min(max_cifar, len(ds))
    cifar_hashes = []
    for i in range(n):
        img, _ = ds[i]
        cifar_hashes.append(average_hash(np.array(img, dtype=np.uint8)))
    cifar_hashes = np.stack(cifar_hashes)
    ours_hashes = np.stack([average_hash(img) for img in X_ours])
    # Hamming distance
    d = np.sum(ours_hashes[:, None, :] != cifar_hashes[None, :, :], axis=2)
    min_hamming = d.min(axis=1)
    return {
        "checked_cifar_train_images": int(n),
        "min_avg_hash_hamming_mean": float(min_hamming.mean()),
        "min_avg_hash_hamming_min": int(min_hamming.min()),
        "exact_avg_hash_matches": int((min_hamming == 0).sum()),
        "note": "平均哈希相同不等于像素完全相同；需结合精确哈希和模型表现判断。",
    }


def main() -> None:
    _, X, y = load_train()

    # 精确像素重复检查
    import hashlib
    ours_exact = {hashlib.md5(img.tobytes()).hexdigest() for img in X}
    ds_train = datasets.CIFAR10(str(CIFAR10_DATA_DIR), train=True, download=True, transform=None)
    exact_overlap = 0
    for i in range(len(ds_train)):
        img, _ = ds_train[i]
        h = hashlib.md5(np.array(img, dtype=np.uint8).tobytes()).hexdigest()
        if h in ours_exact:
            exact_overlap += 1
    near = near_duplicate_check(X)
    leak = {
        "exact_pixel_overlap_with_cifar10_train": int(exact_overlap),
        "near_duplicate_check": near,
    }
    (OUTPUT / "pretrained_leakage_check.json").write_text(
        json.dumps(leak, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Leakage check:", json.dumps(leak, ensure_ascii=False), flush=True)

    results = {}
    for name in MODELS:
        print(f"\n== {name} ==", flush=True)
        model = load_model(name)
        preds = predict(model, X)
        acc = float(accuracy_score(y, preds))
        macro = float(f1_score(y, preds, average="macro", zero_division=0))
        per_class = {
            CLASS_NAMES[c]: float(f1_score(y == c, preds == c, zero_division=0))
            for c in range(10)
        }
        report = classification_report(
            y, preds, labels=list(range(10)),
            target_names=CLASS_NAMES, output_dict=True, zero_division=0,
        )
        results[name] = {
            "accuracy": acc,
            "macro_f1": macro,
            "per_class_f1": per_class,
            "classification_report": report,
        }
        plot_confusion_matrix(y, preds, name, f"{name} confusion matrix (our 378 train)")
        print(f"Accuracy {acc:.4f}  Macro-F1 {macro:.4f}", flush=True)
        print("per-class F1:", {k: round(v, 3) for k, v in per_class.items()}, flush=True)

    (OUTPUT / "pretrained_cifar_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Summary ===")
    for name, r in results.items():
        print(f"{name}: acc {r['accuracy']:.4f}, macro-F1 {r['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
