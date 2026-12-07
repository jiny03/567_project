import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, Subset
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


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


def build_transform(augment):
    to_tensor = [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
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


def split_indices(n_total, n_val, split_seed=0):
    # Independent of the training seed so every run is scored on the same val images.
    perm = np.random.default_rng(split_seed).permutation(n_total)
    return perm[n_val:], perm[:n_val]


def get_loaders(data_dir=None, batch_size=64, n_val=5000, n_train_eval=5000, seed=0,
                augment=True, train_subset=None, num_workers=4, eval_batch_size=512):
    data_dir = data_dir or default_data_dir()
    # Two views of the same 50k images, so val/train_eval never see augmentation.
    train_aug = datasets.CIFAR10(data_dir, train=True, download=True, transform=build_transform(augment))
    train_plain = datasets.CIFAR10(data_dir, train=True, download=False, transform=build_transform(False))
    test = datasets.CIFAR10(data_dir, train=False, download=True, transform=build_transform(False))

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


def _self_test(num_workers):
    loaders = get_loaders(num_workers=num_workers)
    for name, dl in loaders.items():
        print(f"{name:10s} {len(dl.dataset):6d} images  {len(dl):4d} batches")

    train_idx, val_idx = split_indices(50000, 5000)
    assert len(np.intersect1d(train_idx, val_idx)) == 0, "train/val overlap"
    assert (split_indices(50000, 5000)[1] == val_idx).all(), "split not reproducible"

    x1, y1 = next(iter(loaders["val"]))
    x2, _ = next(iter(get_loaders(num_workers=0, seed=123)["val"]))
    assert torch.equal(x1, x2), "val images differ between loads (augmented?)"
    print("val batch:", tuple(x1.shape), "per-channel mean", x1.mean((0, 2, 3)).numpy().round(2),
          "std", x1.std((0, 2, 3)).numpy().round(2))
    counts = np.bincount(np.array(datasets.CIFAR10(default_data_dir(), train=True).targets)[val_idx], minlength=10)
    print("val images per class:", counts.tolist())

    xb, yb = next(iter(loaders["train"]))
    assert xb.shape == (64, 3, 32, 32) and 0 <= yb.min() and yb.max() <= 9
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
    print("data OK")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--num-workers", type=int, default=4)
    _self_test(p.parse_args().num_workers)
