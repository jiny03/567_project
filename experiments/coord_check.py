import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from mup import set_base_shapes
from mup.coord_check import get_coord_data, plot_coord_data

from data import DATASETS, get_loaders
from model import ViT, build_model

WIDTHS = (64, 128, 256, 512, 1024)


def model_factories(depth, use_mup, **model_kw):
    def make(width):
        def f():
            if use_mup:
                return build_model(depth, width, **model_kw)
            m = ViT(depth, width, **model_kw)
            set_base_shapes(m, None)  # base = the model itself: no width scaling, plain Adam
            return m
        return f
    return {w: make(w) for w in WIDTHS}


def summarize(df):
    # Per step: slope of log(activation size) against log(width), per layer; near 0 = width-independent.
    # Layers that are exactly 0 (queries at step 1) or non-finite (diverged) cannot be fit.
    rows = []
    for t, dt in df.groupby("t"):
        slopes, n_nonfinite = [], 0
        for _, g in dt.groupby("module"):
            g = g.groupby("width")["l1"].mean()
            if not np.isfinite(g.values).all():
                n_nonfinite += 1
            elif (g.values > 0).all():
                slopes.append(np.polyfit(np.log2(g.index), np.log2(g.values), 1)[0])
        s = np.abs(slopes)
        rows.append((t, np.median(s) if len(s) else np.nan, s.max() if len(s) else np.nan, n_nonfinite))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), default="cifar10")
    p.add_argument("--patch-size", type=int, default=None)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "coord_check"))
    a = p.parse_args()
    meta = DATASETS[a.dataset]
    patch_size = meta["default_patch_size"] if a.patch_size is None else a.patch_size
    model_kw = dict(image_size=meta["image_size"], patch_size=patch_size, num_classes=meta["num_classes"])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # mup reuses the first batch for every step, so all widths see identical data.
    loader = get_loaders(dataset=a.dataset, batch_size=64, num_workers=0)["train"]
    for name, use_mup in (("mup", True), ("sp", False)):
        df = get_coord_data(model_factories(a.depth, use_mup, **model_kw), loader, optimizer="adam", lr=a.lr,
                            mup=use_mup, nsteps=a.steps, nseeds=a.seeds, cuda=torch.cuda.is_available())
        df.to_csv(out / f"coord_check_{name}.csv", index=False)
        plot_coord_data(df, legend=False, save_to=str(out / f"coord_check_{name}.png"),
                        suptitle=f"{name.upper()} ({a.dataset}): ViT depth {a.depth}, Adam lr {a.lr}, widths {WIDTHS}")

        print(f"\n{name.upper()}: |slope| of log2(activation size) vs log2(width), over layers")
        print(f"   {'step':>4} {'median':>7} {'max':>7} {'layers NaN/inf':>15}")
        for t, med, mx, n_bad in summarize(df):
            print(f"   {t:4d} {med:7.2f} {mx:7.2f} {n_bad:15d}")


if __name__ == "__main__":
    main()
