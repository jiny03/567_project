import os
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler, Subset
from torchvision import datasets, transforms

DATASETS = {
    "cifar10": {
        "image_size": 32,
        "default_patch_size": 4,
        "num_classes": 10,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "default_n_val": 5000,
        "default_n_train_eval": 5000,
    },
    "tiny_imagenet": {
        "image_size": 64,
        "default_patch_size": 8,
        "num_classes": 200,
        "mean": (0.4802, 0.4481, 0.3975),
        "std": (0.2302, 0.2265, 0.2262),
        "default_n_val": 10000,
        "default_n_train_eval": 5000,
    },
}
TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


class EpochSampler(Sampler):
    """Shuffles indices deterministically from (seed, epoch) so resume keeps the exact order."""

    def __init__(self, n, seed=0):
        self.n = n
        self.seed = seed
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g).tolist())

    def __len__(self):
        return self.n


def _seed_worker(worker_id):
    # Align Python/NumPy worker RNGs with PyTorch's per-worker seed.
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)


def default_data_dir():
    if "DATA_DIR" in os.environ:
        return os.environ["DATA_DIR"]
    return "/workspace/data" if os.path.isdir("/workspace") else os.path.expanduser("~/data")


def build_transform(augment, dataset="cifar10"):
    meta = DATASETS[dataset]
    to_tensor = [transforms.ToTensor(), transforms.Normalize(meta["mean"], meta["std"])]
    if not augment:
        return transforms.Compose(to_tensor)
    # Paper App. A.4 names these four; affine and jitter strengths are our choice.
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        *to_tensor,
    ])


def ensure_tiny_imagenet(data_dir):
    root = Path(data_dir) / "tiny-imagenet-200"
    if (root / "train").is_dir() and (root / "val" / "val_annotations.txt").is_file():
        return root
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    zip_path = Path(data_dir) / "tiny-imagenet-200.zip"
    tmp_path = zip_path.with_suffix(".zip.tmp")
    if not zip_path.exists():
        print(f"Downloading Tiny ImageNet to {zip_path}...")
        urllib.request.urlretrieve(TINY_IMAGENET_URL, tmp_path)
        os.replace(tmp_path, zip_path)
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    zip_path.unlink(missing_ok=True)
    return root


class TinyImageNetVal(Dataset):
    """Official Tiny ImageNet val/ split (10k labeled images); used as held-out test set."""

    def __init__(self, root, class_to_idx, transform=None):
        val_dir = Path(root) / "val"
        img_dir = val_dir / "images"
        self.samples = []
        with open(val_dir / "val_annotations.txt") as f:
            for line in f:
                fname, wnid = line.strip().split("\t")[:2]
                self.samples.append((img_dir / fname, class_to_idx[wnid]))
        self.targets = [y for _, y in self.samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        # Convert to RGB because a small fraction of Tiny ImageNet JPEGs are grayscale.
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def split_indices(n_total, n_val, split_seed=0):
    # Independent of the training seed so every run is scored on the same val images.
    perm = np.random.default_rng(split_seed).permutation(n_total)
    return perm[n_val:], perm[:n_val]


def _load_raw_datasets(dataset, data_dir, augment):
    if dataset == "cifar10":
        train_aug = datasets.CIFAR10(data_dir, train=True, download=True,
                                     transform=build_transform(augment, dataset))
        train_plain = datasets.CIFAR10(data_dir, train=True, download=False,
                                       transform=build_transform(False, dataset))
        test = datasets.CIFAR10(data_dir, train=False, download=True,
                                transform=build_transform(False, dataset))
        return train_aug, train_plain, test
    if dataset == "tiny_imagenet":
        root = ensure_tiny_imagenet(data_dir)
        train_dir = root / "train"
        train_aug = datasets.ImageFolder(train_dir, transform=build_transform(augment, dataset))
        train_plain = datasets.ImageFolder(train_dir, transform=build_transform(False, dataset))
        # Official Tiny ImageNet test/ has no labels, so official val/ serves as final test set.
        test = TinyImageNetVal(root, train_aug.class_to_idx, transform=build_transform(False, dataset))
        return train_aug, train_plain, test
    raise ValueError(f"unknown dataset: {dataset}")


def get_loaders(dataset="cifar10", data_dir=None, batch_size=64, n_val=None, n_train_eval=None, seed=0,
                augment=True, train_subset=None, num_workers=4, eval_batch_size=512):
    meta = DATASETS[dataset]
    data_dir = data_dir or default_data_dir()
    n_val = meta["default_n_val"] if n_val is None else n_val
    n_train_eval = meta["default_n_train_eval"] if n_train_eval is None else n_train_eval

    # Two views of the same training images, so val/train_eval never see augmentation.
    train_aug, train_plain, test = _load_raw_datasets(dataset, data_dir, augment)

    train_idx, val_idx = split_indices(len(train_aug), n_val)
    if train_subset is not None:
        train_idx = train_idx[:train_subset]
    train_eval_idx = train_idx[:n_train_eval]

    pin = torch.cuda.is_available()
    workers = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0)
    if num_workers > 0:
        workers["worker_init_fn"] = _seed_worker
    eval_kw = dict(batch_size=eval_batch_size, shuffle=False, **workers)
    train_ds = Subset(train_aug, train_idx)
    return {
        # drop_last avoids a tiny final batch with a much noisier gradient.
        "train": DataLoader(train_ds, batch_size=batch_size, sampler=EpochSampler(len(train_ds), seed),
                            drop_last=True, **workers),
        "train_eval": DataLoader(Subset(train_plain, train_eval_idx), **eval_kw),
        "val": DataLoader(Subset(train_plain, val_idx), **eval_kw),
        "test": DataLoader(test, **eval_kw),
    }


def _self_test(dataset, num_workers):
    meta = DATASETS[dataset]
    loaders = get_loaders(dataset=dataset, num_workers=num_workers)
    for name, dl in loaders.items():
        print(f"{name:10s} {len(dl.dataset):6d} images  {len(dl):4d} batches")

    n_total = len(loaders["train"].dataset) + len(loaders["val"].dataset)
    n_val = meta["default_n_val"]
    train_idx, val_idx = split_indices(n_total, n_val)
    assert len(np.intersect1d(train_idx, val_idx)) == 0, "train/val overlap"
    assert (split_indices(n_total, n_val)[1] == val_idx).all(), "split not reproducible"

    x1, y1 = next(iter(loaders["val"]))
    x2, _ = next(iter(get_loaders(dataset=dataset, num_workers=0, seed=123)["val"]))
    assert torch.equal(x1, x2), "val images differ between loads (augmented?)"
    print("val batch:", tuple(x1.shape), "per-channel mean", x1.mean((0, 2, 3)).numpy().round(2),
          "std", x1.std((0, 2, 3)).numpy().round(2))

    xb, yb = next(iter(loaders["train"]))
    sz = meta["image_size"]
    assert xb.shape == (64, 3, sz, sz) and 0 <= yb.min() and yb.max() < meta["num_classes"]
    print("train batch:", tuple(xb.shape), "labels", yb[:10].tolist())

    s1, s2 = EpochSampler(100, seed=7), EpochSampler(100, seed=7)
    s1.set_epoch(5)
    s2.set_epoch(5)
    assert list(s1) == list(s2), "EpochSampler not reproducible for same (seed, epoch)"
    s2.set_epoch(6)
    assert list(s1) != list(s2), "EpochSampler did not change between epochs"

    t0 = time.time()
    for _ in loaders["train"]:
        pass
    print(f"one augmented pass over train: {time.time() - t0:.1f}s with {num_workers} workers")
    print(f"data OK ({dataset})")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), default="cifar10")
    p.add_argument("--num-workers", type=int, default=4)
    a = p.parse_args()
    _self_test(a.dataset, a.num_workers)
