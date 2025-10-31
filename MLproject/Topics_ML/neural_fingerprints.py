import argparse
import os
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
from PIL import Image

# Lazy imports guarded by functions to keep import time low if not needed


def _ensure_torch():
    import importlib
    for m in ["torch", "torchvision", "tqdm"]:
        if importlib.util.find_spec(m) is None:
            raise RuntimeError(
                f"Missing dependency '{m}'. Please install requirements first."
            )


def _ensure_sklearn():
    import importlib
    for m in ["sklearn"]:
        if importlib.util.find_spec(m) is None:
            raise RuntimeError(
                f"Missing dependency '{m}'. Please install requirements first."
            )


def _ensure_faiss():
    import importlib
    # Try faiss-cpu first, then faiss
    if importlib.util.find_spec("faiss") is None and importlib.util.find_spec("faiss_cpu") is None:
        raise RuntimeError(
            "Missing dependency 'faiss' (or 'faiss-cpu'). Please install requirements first."
        )


@dataclass
class Config:
    data_root: str
    train_dir: str
    val_dir: str
    test_dir: str
    img_size: int = 224
    batch_size: int = 64
    num_workers: int = 4
    seed: int = 42
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    embedding_dim: int = 128
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 50
    triplet_margin: float = 0.2
    save_dir: str = "./artifacts"
    limit_per_class: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def detect_device(pref: str) -> str:
    if pref == "cpu":
        return "cpu"
    try:
        import torch
        if pref == "cuda" and torch.cuda.is_available():
            return "cuda"
        if pref == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
    return "cpu"


def build_transforms(img_size: int, aug: bool):
    _ensure_torch()
    from torchvision import transforms

    mean = [0.5]
    std = [0.5]

    if aug:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(int(img_size * 1.15)),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


def build_datasets_and_loaders(cfg: Config, aug_train: bool = True):
    _ensure_torch()
    from torchvision import datasets
    from torch.utils.data import DataLoader, Subset

    train_tf = build_transforms(cfg.img_size, aug=aug_train)
    eval_tf = build_transforms(cfg.img_size, aug=False)

    train_ds = datasets.ImageFolder(cfg.train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(cfg.val_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(cfg.test_dir, transform=eval_tf)

    class_names = train_ds.classes

    # Optional per-class limiting for quick experiments
    def limit_dataset(ds):
        if cfg.limit_per_class and cfg.limit_per_class > 0:
            targets = [y for _, y in ds.samples]
            by_class = {c: [] for c in range(len(ds.classes))}
            for idx, (_, y) in enumerate(ds.samples):
                if len(by_class[y]) < cfg.limit_per_class:
                    by_class[y].append(idx)
            keep = []
            for c in by_class:
                keep.extend(by_class[c])
            return Subset(ds, keep)
        return ds

    train_ds = limit_dataset(train_ds)
    val_ds = limit_dataset(val_ds)
    test_ds = limit_dataset(test_ds)

    # Use pinned memory only when using CUDA to avoid warnings on CPU/MPS
    pin = detect_device(cfg.device) == "cuda"
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=cfg.num_workers, pin_memory=pin)

    return (train_ds, val_ds, test_ds), (train_loader, val_loader, test_loader), class_names


def build_robust_transform(img_size: int, kind: str, strength: float):
    _ensure_torch()
    from torchvision import transforms
    import torch

    base = [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
    ]

    if kind == "noise":
        class AddGaussianNoise(torch.nn.Module):
            def __init__(self, std: float):
                super().__init__()
                self.std = std
            def forward(self, x):
                return (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)
        base.append(AddGaussianNoise(strength))
    elif kind == "erase":
        # strength as erase probability
        base.insert(2, transforms.RandomErasing(p=min(0.9, max(0.0, strength)), scale=(0.02, 0.2), ratio=(0.3, 3.3)))
    elif kind == "rotate":
        base.insert(1, transforms.RandomRotation(int(strength)))
    elif kind == "crop":
        # strength as min scale for RandomResizedCrop
        scale_min = max(0.3, min(1.0, 1.0 - strength))
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize(int(img_size * 1.15)),
            transforms.RandomResizedCrop(img_size, scale=(scale_min, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

    base.append(transforms.Normalize(mean=[0.5], std=[0.5]))
    return transforms.Compose(base)


# Optional: lightweight Weights & Biases helper gated by env var
def _maybe_wandb():
    if os.environ.get("WANDB", "0") != "1":
        return None
    try:
        import wandb  # type: ignore
        return wandb
    except Exception:
        return None


def run_svm_baseline(cfg: Config) -> None:
    _ensure_sklearn()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score, classification_report

    # Load images directly from disk (grayscale) and flatten
    def load_flattened(root_dir: str, img_size: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        X = []
        y = []
        class_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        class_to_idx = {c: i for i, c in enumerate(class_names)}
        for c in class_names:
            cdir = os.path.join(root_dir, c)
            for fname in os.listdir(cdir):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                fpath = os.path.join(cdir, fname)
                try:
                    img = Image.open(fpath).convert("L").resize((img_size, img_size))
                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    X.append(arr.flatten())
                    y.append(class_to_idx[c])
                except Exception:
                    continue
        X = np.stack(X) if len(X) > 0 else np.zeros((0, img_size * img_size), dtype=np.float32)
        y = np.array(y, dtype=np.int64)
        return X, y, class_names

    X_train, y_train, classes = load_flattened(cfg.train_dir, cfg.img_size)
    X_val, y_val, _ = load_flattened(cfg.val_dir, cfg.img_size)
    X_test, y_test, _ = load_flattened(cfg.test_dir, cfg.img_size)

    if X_train.shape[0] == 0:
        print("No training data found for SVM baseline. Skipping.")
        return

    print(f"SVM baseline: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")

    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    pca = PCA(n_components=min(256, X_train_s.shape[1]))
    X_train_p = pca.fit_transform(X_train_s)
    X_val_p = pca.transform(X_val_s)
    X_test_p = pca.transform(X_test_s)

    svm = SVC(kernel="rbf", C=10.0, gamma="scale")
    svm.fit(X_train_p, y_train)

    for split_name, X_split, y_split in [("Val", X_val_p, y_val), ("Test", X_test_p, y_test)]:
        if X_split.shape[0] == 0:
            print(f"No {split_name} data for SVM eval. Skipping.")
            continue
        y_pred = svm.predict(X_split)
        acc = accuracy_score(y_split, y_pred)
        print(f"SVM {split_name} accuracy: {acc:.4f}")
        print(classification_report(y_split, y_pred, target_names=classes))


def build_resnet18_encoder(embedding_dim: int):
    _ensure_torch()
    import torch
    import torch.nn as nn
    from torchvision import models

    backbone = models.resnet18(weights=None)
    # Adapt first conv to 1-channel
    if backbone.conv1.in_channels != 1:
        weight = backbone.conv1.weight
        backbone.conv1 = nn.Conv2d(1, backbone.conv1.out_channels, kernel_size=backbone.conv1.kernel_size,
                                   stride=backbone.conv1.stride, padding=backbone.conv1.padding, bias=False)
        with torch.no_grad():
            backbone.conv1.weight.copy_(weight.mean(dim=1, keepdim=True))

    feat_dim = backbone.fc.in_features
    backbone.fc = nn.Identity()

    projector = nn.Sequential(
        nn.Linear(feat_dim, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, embedding_dim),
    )

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.projector = projector

        def forward(self, x):
            feats = self.backbone(x)
            z = self.projector(feats)
            z = nn.functional.normalize(z, p=2, dim=1)
            return z

    return Encoder()


def train_classifier(cfg: Config) -> None:
    _ensure_torch()
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm
    from torchvision import models

    (train_ds, val_ds, test_ds), (train_loader, val_loader, test_loader), class_names = build_datasets_and_loaders(cfg, aug_train=True)

    device = detect_device(cfg.device)
    torch_device = torch.device(device)
    print(f"Using device: {device}")

    model = models.resnet18(weights=None)
    # 1-channel conv
    if model.conv1.in_channels != 1:
        weight = model.conv1.weight
        model.conv1 = nn.Conv2d(1, model.conv1.out_channels, kernel_size=model.conv1.kernel_size,
                                stride=model.conv1.stride, padding=model.conv1.padding, bias=False)
        with torch.no_grad():
            model.conv1.weight.copy_(weight.mean(dim=1, keepdim=True))

    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.to(torch_device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(10, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda") if torch_device.type == "cuda" else None

    best_val_acc = 0.0
    os.makedirs(cfg.save_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.save_dir, "classifier_resnet18.pt")

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}"):
            imgs = imgs.to(torch_device)
            labels = labels.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(torch_device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        # Val
        model.eval()
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(torch_device)
                labels = labels.to(torch_device)
                logits = model(imgs)
                preds = logits.argmax(dim=1)
                v_correct += (preds == labels).sum().item()
                v_total += labels.size(0)
        val_acc = v_correct / max(1, v_total)
        scheduler.step()
        wb = _maybe_wandb()
        if wb:
            wb.init(project="neural-fingerprints", reinit=True)
            wb.log({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc})
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model": model.state_dict(),
                "classes": class_names,
                "class_to_idx": {c: i for i, c in enumerate(class_names)},
            }, ckpt_path)
            print(f"Saved best classifier to {ckpt_path}")


def pairwise_distance_matrix(x):
    # x: (B, D) L2-normalized
    # returns distances (B, B)
    # Using cosine to euclidean equivalence for normalized vectors: d^2 = 2(1 - cos)
    import torch
    sim = x @ x.t()
    sim = sim.clamp(-1, 1)
    dist_sq = 2.0 * (1.0 - sim)
    dist = torch.sqrt(dist_sq.clamp_min(1e-12))
    return dist


def batch_hard_triplet_loss(embeddings, labels, margin: float):
    import torch
    dists = pairwise_distance_matrix(embeddings)
    labels = labels.unsqueeze(1)
    label_equal = labels.eq(labels.t())
    # For each anchor, hardest positive (max distance among same-class except self)
    mask_pos = label_equal & ~torch.eye(label_equal.size(0), dtype=torch.bool, device=label_equal.device)
    hardest_pos = (dists * mask_pos.float()).max(dim=1)[0]
    # For each anchor, hardest negative (min distance among different class)
    mask_neg = ~label_equal
    # Replace zeros on masked negatives with large number for min
    dists_neg = dists + 1e6 * label_equal.float()
    hardest_neg = dists_neg.min(dim=1)[0]
    loss = torch.relu(hardest_pos - hardest_neg + margin)
    return loss.mean()


def train_triplet(cfg: Config) -> None:
    _ensure_torch()
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm

    (train_ds, val_ds, test_ds), (train_loader, val_loader, test_loader), class_names = build_datasets_and_loaders(cfg, aug_train=True)

    device = detect_device(cfg.device)
    torch_device = torch.device(device)
    print(f"Using device: {device}")

    encoder = build_resnet18_encoder(cfg.embedding_dim).to(torch_device)
    optimizer = AdamW(encoder.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(10, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda") if torch_device.type == "cuda" else None

    os.makedirs(cfg.save_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.save_dir, "triplet_encoder.pt")

    best_val_recall = 0.0

    for epoch in range(cfg.epochs):
        encoder.train()
        running_loss = 0.0
        total_samples = 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}"):
            imgs = imgs.to(torch_device)
            labels = labels.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=(torch_device.type == "cuda")):
                z = encoder(imgs)
                loss = batch_hard_triplet_loss(z, labels, margin=cfg.triplet_margin)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            total_samples += imgs.size(0)
        train_loss = running_loss / max(1, total_samples)

        # Simple val retrieval (top-1 on batch-wise embeddings)
        encoder.eval()
        all_emb = []
        all_lab = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(torch_device)
                z = encoder(imgs)
                all_emb.append(z.cpu().numpy())
                all_lab.append(labels.numpy())
        if len(all_emb) > 0:
            E = np.concatenate(all_emb, axis=0)
            L = np.concatenate(all_lab, axis=0)
            # cosine sim
            S = E @ E.T
            np.fill_diagonal(S, -np.inf)
            nn_idx = S.argmax(axis=1)
            preds = L[nn_idx]
            recall1 = (preds == L).mean()
        else:
            recall1 = 0.0

        scheduler.step()
        wb = _maybe_wandb()
        if wb:
            wb.init(project="neural-fingerprints", reinit=True)
            wb.log({"epoch": epoch + 1, "train_loss": train_loss, "val_retrieval@1": recall1})
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} val_retrieval@1={recall1:.4f}")

        if recall1 > best_val_recall:
            best_val_recall = recall1
            torch.save({
                "encoder": encoder.state_dict(),
                "classes": class_names,
                "class_to_idx": {c: i for i, c in enumerate(class_names)},
                "embedding_dim": cfg.embedding_dim,
            }, ckpt_path)
            print(f"Saved best triplet encoder to {ckpt_path}")


def extract_embeddings(cfg: Config, split: str, ckpt_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    _ensure_torch()
    import torch
    from torch.utils.data import DataLoader

    (train_ds, val_ds, test_ds), (train_loader, val_loader, test_loader), class_names = build_datasets_and_loaders(cfg, aug_train=False)

    ds = {"train": train_ds, "val": val_ds, "test": test_ds}[split]
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    device = detect_device(cfg.device)
    torch_device = torch.device(device)

    import torch.nn as nn
    state = torch.load(ckpt_path, map_location=torch_device)
    embedding_dim = state.get("embedding_dim", cfg.embedding_dim)
    encoder = build_resnet18_encoder(embedding_dim).to(torch_device)
    encoder.load_state_dict(state["encoder"])  # type: ignore
    encoder.eval()

    embs = []
    labels = []
    with torch.no_grad():
        for imgs, labs in loader:
            imgs = imgs.to(torch_device)
            z = encoder(imgs).cpu().numpy()
            embs.append(z)
            labels.append(labs.numpy())
    E = np.concatenate(embs, axis=0) if len(embs) else np.zeros((0, embedding_dim), dtype=np.float32)
    L = np.concatenate(labels, axis=0) if len(labels) else np.zeros((0,), dtype=np.int64)
    return E, L, class_names


def evaluate_embeddings(embeddings: np.ndarray, labels: np.ndarray, n_classes: int) -> Dict[str, float]:
    _ensure_sklearn()
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    if embeddings.shape[0] < 2:
        return {"purity": 0.0, "silhouette": 0.0, "sep_ratio": 0.0, "top1": 0.0}

    # Intra/inter distances
    # cosine similarity matrix
    E = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    S = E @ E.T
    # Convert to distances
    D = np.sqrt(2.0 * np.clip(1.0 - S, 0.0, 2.0))

    intra_d = []
    inter_d = []
    for c in range(n_classes):
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            sub = D[np.ix_(idx, idx)]
            intra_d.append(sub[np.triu_indices_from(sub, k=1)].mean())
        other = np.where(labels != c)[0]
        if len(idx) > 0 and len(other) > 0:
            inter_d.append(D[np.ix_(idx, other)].mean())
    intra_mean = float(np.mean(intra_d)) if intra_d else 0.0
    inter_mean = float(np.mean(inter_d)) if inter_d else 0.0
    sep_ratio = (inter_mean / intra_mean) if intra_mean > 0 else 0.0

    # Purity via KMeans
    kmeans = KMeans(n_clusters=n_classes, n_init=10, random_state=42)
    k = kmeans.fit_predict(E)
    purity = 0.0
    for j in range(n_classes):
        members = np.where(k == j)[0]
        if len(members) == 0:
            continue
        majority = np.bincount(labels[members]).argmax()
        purity += (labels[members] == majority).sum()
    purity /= max(1, len(labels))

    sil = 0.0
    try:
        sil = float(silhouette_score(E, labels, metric="cosine"))
    except Exception:
        sil = 0.0

    # Retrieval Top-1 within the set
    np.fill_diagonal(S, -np.inf)
    nn_idx = S.argmax(axis=1)
    top1 = float((labels[nn_idx] == labels).mean()) if len(labels) > 0 else 0.0

    return {
        "purity": float(purity),
        "silhouette": sil,
        "intra_mean": intra_mean,
        "inter_mean": inter_mean,
        "sep_ratio": float(sep_ratio),
        "top1": top1,
    }


def build_faiss_index(embeddings: np.ndarray):
    _ensure_faiss()
    import numpy as np
    try:
        import faiss  # type: ignore
    except Exception:
        import faiss_cpu as faiss  # type: ignore
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    # Ensure L2-normalized
    X = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    index.add(X.astype(np.float32))
    return index


def faiss_search(index, query_vec: np.ndarray, k: int = 10):
    import numpy as np
    q = query_vec / (np.linalg.norm(query_vec, keepdims=True) + 1e-12)
    sims, idxs = index.search(q[np.newaxis, :].astype(np.float32), k)
    return idxs[0], sims[0]


def run_cli_retrieval(cfg: Config, ckpt_path: str, image_path: str, k: int = 10, gallery_split: str = "test") -> None:
    _ensure_torch()
    import torch
    from torchvision import datasets
    from PIL import Image

    # Build gallery embeddings and FAISS index
    E, L, class_names = extract_embeddings(cfg, split=gallery_split, ckpt_path=ckpt_path)
    if E.shape[0] == 0:
        print("No embeddings found. Train the encoder first.")
        return
    index = build_faiss_index(E)

    # Map ids back to file paths using dataset order
    root = {"train": cfg.train_dir, "val": cfg.val_dir, "test": cfg.test_dir}[gallery_split]
    ds_paths = [p for (p, _) in datasets.ImageFolder(root).samples]

    # Encode query image
    device = detect_device(cfg.device)
    torch_device = torch.device(device)
    tf = build_transforms(cfg.img_size, aug=False)
    img = Image.open(image_path).convert("L").resize((cfg.img_size, cfg.img_size))
    x = tf(img).unsqueeze(0).to(torch_device)

    state = torch.load(ckpt_path, map_location=torch_device)
    embedding_dim = state.get("embedding_dim", cfg.embedding_dim)
    encoder = build_resnet18_encoder(embedding_dim).to(torch_device)
    encoder.load_state_dict(state["encoder"])  # type: ignore
    encoder.eval()
    with torch.no_grad():
        z = encoder(x).cpu().numpy()[0]

    ids, sims = faiss_search(index, z, k=max(1, k))
    print(f"Top-{k} neighbors for {image_path} (gallery={gallery_split}):")
    for rid, sim in zip(ids, sims):
        cls = class_names[L[int(rid)]] if len(class_names) > 0 else str(L[int(rid)])
        path = ds_paths[int(rid)] if int(rid) < len(ds_paths) else "<unknown>"
        print(f"- {cls}\t sim={float(sim):.4f}\t path={path}")

def run_streamlit_ui(cfg: Config, ckpt_path: str, gallery_split: str = "test") -> None:
    # Streamlit must be run as: streamlit run neural_fingerprints.py -- --ui ...
    import streamlit as st
    import numpy as np
    from PIL import Image
    _ensure_torch()
    import torch
    from torchvision import datasets

    st.title("Neural Fingerprints — Malware Attribution")
    st.write("Upload a malware image to retrieve nearest neighbors.")

    # Load encoder and gallery embeddings
    E, L, class_names = extract_embeddings(cfg, split=gallery_split, ckpt_path=ckpt_path)
    if E.shape[0] == 0:
        st.error("No embeddings found. Make sure the encoder is trained and the dataset is available.")
        return

    # Build dataset paths aligned with embedding order (DataLoader uses dataset order with shuffle=False)
    root = {"train": cfg.train_dir, "val": cfg.val_dir, "test": cfg.test_dir}[gallery_split]
    ds_paths = [p for (p, _) in datasets.ImageFolder(root).samples]

    idx = build_faiss_index(E)

    uploaded = st.file_uploader("Upload malware image (png/jpg)", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        img = Image.open(uploaded).convert("L").resize((cfg.img_size, cfg.img_size))
        st.image(img, caption="Query image", width=224)

        # Encode
        device = detect_device(cfg.device)
        torch_device = torch.device(device)
        tf = build_transforms(cfg.img_size, aug=False)
        x = tf(img).unsqueeze(0).to(torch_device)

        state = torch.load(ckpt_path, map_location=torch_device)
        embedding_dim = state.get("embedding_dim", cfg.embedding_dim)
        encoder = build_resnet18_encoder(embedding_dim).to(torch_device)
        encoder.load_state_dict(state["encoder"])  # type: ignore
        encoder.eval()
        with torch.no_grad():
            z = encoder(x).cpu().numpy()[0]

        k = st.slider("Top-K", min_value=1, max_value=20, value=10, step=1)
        ids, sims = faiss_search(idx, z, k=k)
        st.subheader("Nearest neighbors")
        cols = st.columns(min(5, k))
        for i, (rid, sim) in enumerate(zip(ids, sims)):
            col = cols[i % len(cols)]
            with col:
                try:
                    nimg = Image.open(ds_paths[int(rid)]).convert("L").resize((224, 224))
                    st.image(nimg, caption=f"{class_names[L[int(rid)]]} — sim {float(sim):.3f}")
                except Exception:
                    st.write(f"{class_names[L[int(rid)]]} — sim {float(sim):.3f} (id {int(rid)})")


def evaluate_robustness(cfg: Config, ckpt_path: str, gallery_split: str, probe_split: str,
                        kind: str, strength: float, k: int = 1) -> None:
    _ensure_torch()
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets
    from tqdm import tqdm
    import numpy as np

    # Build clean gallery embeddings and FAISS index
    E_g, L_g, class_names = extract_embeddings(cfg, split=gallery_split, ckpt_path=ckpt_path)
    if E_g.shape[0] == 0:
        print("No gallery embeddings found. Train the encoder first.")
        return
    index = build_faiss_index(E_g)

    # Load encoder
    device = detect_device(cfg.device)
    torch_device = torch.device(device)
    state = torch.load(ckpt_path, map_location=torch_device)
    embedding_dim = state.get("embedding_dim", cfg.embedding_dim)
    encoder = build_resnet18_encoder(embedding_dim).to(torch_device)
    encoder.load_state_dict(state["encoder"])  # type: ignore
    encoder.eval()

    # Build perturbed probe dataset
    root = {"train": cfg.train_dir, "val": cfg.val_dir, "test": cfg.test_dir}[probe_split]
    tf = build_robust_transform(cfg.img_size, kind=kind, strength=strength)
    ds = datasets.ImageFolder(root, transform=tf)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    total = 0
    correct_at_1 = 0
    correct_at_k = 0
    with torch.no_grad():
        for imgs, labs in tqdm(loader, desc=f"Robustness {kind}@{strength}"):
            imgs = imgs.to(torch_device)
            z = encoder(imgs).cpu().numpy()
            for i in range(z.shape[0]):
                ids, sims = faiss_search(index, z[i], k=max(1, k))
                total += 1
                topk_labels = [L_g[j] for j in ids]
                if topk_labels[0] == labs[i].item():
                    correct_at_1 += 1
                if labs[i].item() in topk_labels:
                    correct_at_k += 1

    top1 = correct_at_1 / max(1, total)
    topk = correct_at_k / max(1, total)
    print(f"Robustness ({kind}, strength={strength:.3f}) on {probe_split}: Top-1={top1:.4f}, Top-{k}={topk:.4f}, N={total}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Neural Fingerprints: baselines, triplet training, eval, and UI")
    parser.add_argument("--data_root", type=str, default="/Users/manasadeshagouni/Desktop/untitled folder/Topics_ML/malimg_dataset",
                        help="Root directory containing train/val/test subfolders")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--triplet_margin", type=float, default=0.2)
    parser.add_argument("--save_dir", type=str, default="./artifacts")
    parser.add_argument("--limit_per_class", type=int, default=0, help="Limit samples per class for quick runs (0 disables)")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")

    # Actions
    parser.add_argument("--svm", action="store_true", help="Run SVM baseline")
    parser.add_argument("--train_classifier", action="store_true", help="Train supervised ResNet18 classifier")
    parser.add_argument("--train_triplet", action="store_true", help="Train triplet encoder")
    parser.add_argument("--eval_triplet", action="store_true", help="Evaluate embeddings for a trained encoder")
    parser.add_argument("--ckpt", type=str, default="./artifacts/triplet_encoder.pt", help="Path to encoder checkpoint")
    parser.add_argument("--eval_split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--ui", action="store_true", help="Launch Streamlit UI (use: streamlit run neural_fingerprints.py -- --ui)")
    # CLI retrieval
    parser.add_argument("--retrieve_image", type=str, default=None, help="Path to a query image for CLI retrieval")
    parser.add_argument("--k", type=int, default=10, help="Top-k neighbors to print for CLI retrieval")
    parser.add_argument("--gallery_split", type=str, default="test", choices=["train", "val", "test"], help="Split to build gallery index from for CLI retrieval")

    # Robustness
    parser.add_argument("--robustness_eval", action="store_true", help="Evaluate robustness with perturbations against a clean gallery")
    parser.add_argument("--rob_kind", type=str, default="noise", choices=["noise", "erase", "rotate", "crop"], help="Perturbation type")
    parser.add_argument("--rob_strength", type=float, default=0.1, help="Perturbation strength (meaning depends on kind)")
    parser.add_argument("--rob_gallery_split", type=str, default="test", choices=["train", "val", "test"], help="Split to build gallery index from")
    parser.add_argument("--rob_probe_split", type=str, default="test", choices=["train", "val", "test"], help="Split to perturb and query")
    parser.add_argument("--rob_k", type=int, default=5, help="Top-k for robustness retrieval")

    # Pair similarity quick check
    parser.add_argument("--pair_sims", action="store_true", help="Print example cosine similarities for same/different-class pairs on eval_split")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(42)

    data_root = args.data_root
    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")
    test_dir = os.path.join(data_root, "test")

    cfg = Config(
        data_root=data_root,
        train_dir=train_dir,
        val_dir=val_dir,
        test_dir=test_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=args.device,
        embedding_dim=args.embedding_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        triplet_margin=args.triplet_margin,
        save_dir=args.save_dir,
        limit_per_class=args.limit_per_class,
        num_workers=args.num_workers,
    )

    # Validate dataset location
    for p in [train_dir, val_dir, test_dir]:
        if not os.path.isdir(p):
            raise FileNotFoundError(f"Dataset split not found: {p}")

    if args.svm:
        run_svm_baseline(cfg)

    if args.train_classifier:
        train_classifier(cfg)

    if args.train_triplet:
        train_triplet(cfg)

    if args.eval_triplet:
        E, L, classes = extract_embeddings(cfg, split=args.eval_split, ckpt_path=args.ckpt)
        metrics = evaluate_embeddings(E, L, n_classes=len(classes))
        print("Embedding metrics:")
        for k, v in metrics.items():
            print(f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}")

    if args.ui:
        # Note: run via: streamlit run neural_fingerprints.py -- --ui --ckpt ./artifacts/triplet_encoder.pt
        run_streamlit_ui(cfg, ckpt_path=args.ckpt, gallery_split=args.eval_split)

    if args.robustness_eval:
        evaluate_robustness(
            cfg,
            ckpt_path=args.ckpt,
            gallery_split=args.rob_gallery_split,
            probe_split=args.rob_probe_split,
            kind=args.rob_kind,
            strength=args.rob_strength,
            k=max(1, args.rob_k),
        )

    if args.pair_sims:
        # Compute example pair similarities on eval_split
        E, L, classes = extract_embeddings(cfg, split=args.eval_split, ckpt_path=args.ckpt)
        if E.shape[0] == 0:
            print("No embeddings available for pair similarity.")
            return
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        by_c: Dict[int, List[int]] = {}
        for i, y in enumerate(L):
            by_c.setdefault(int(y), []).append(i)
        same_sim = None
        for c, idxs in by_c.items():
            if len(idxs) >= 2:
                a, b = idxs[0], idxs[1]
                same_sim = float(E[a] @ E[b])
                print(f"same_class_pair idx=({a},{b}) cosine_sim={same_sim:.4f}")
                break
        # different class
        keys = sorted(by_c.keys())
        if len(keys) >= 2:
            a = by_c[keys[0]][0]
            b = by_c[keys[1]][0]
            diff_sim = float(E[a] @ E[b])
            print(f"diff_class_pair idx=({a},{b}) cosine_sim={diff_sim:.4f}")

    if args.retrieve_image:
        run_cli_retrieval(
            cfg,
            ckpt_path=args.ckpt,
            image_path=args.retrieve_image,
            k=max(1, args.k),
            gallery_split=args.gallery_split,
        )


if __name__ == "__main__":
    main()


