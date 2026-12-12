import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# One hue, light -> dark = shallow -> deep (ordinal ramps, checked for 4 and 5 depths).
RAMPS = {1: ["#1b64be"], 2: ["#84b9f3", "#1b64be"], 3: ["#84b9f3", "#257de0", "#0e3d7e"],
         4: ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
         5: ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]}
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

METRICS = {  # key: (title, higher is better)
    "train_loss": ("Train loss (running, aug)", False),
    "train_eval_loss": ("Train loss (clean 5k)", False),
    "val_loss": ("Val loss", False),
    "train_acc": ("Train acc (running, aug)", True),
    "train_eval_acc": ("Train acc (clean 5k)", True),
    "val_acc": ("Val acc", True),
}

GAP_METRICS = {
    "gen_gap_loss": ("Generalization gap: val - train_eval loss", False),
    "gen_gap_acc": ("Generalization gap: train_eval - val acc", False),
}


def metric_val(m, key):
    if m is None:
        return np.nan
    if key == "gen_gap_loss":
        return m["val_loss"] - m["train_eval_loss"]
    if key == "gen_gap_acc":
        return m["train_eval_acc"] - m["val_acc"]
    return m[key]


def load(results_dir, epoch, best_val_metric=None):
    """(depth, lr) -> {seed: metrics or None if diverged before epoch}."""
    runs, setups = defaultdict(dict), set()
    for path in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(path.read_text())
        if "config" not in r:
            continue
        c = r["config"]
        ep = epoch or c["epochs"]
        if len(r["epochs"]) >= ep:
            if best_val_metric:
                window = r["epochs"][:ep]
                choose = max if best_val_metric == "val_acc" else min
                m = choose(window, key=lambda row: row[best_val_metric])
            else:
                m = r["epochs"][ep - 1]
        elif r["diverged"]:
            m = None
        else:
            continue  # still running
        setup = (c.get("dataset", "cifar10"), c["width"], c.get("n_heads", 4), c.get("patch_size", 4),
                 c["residual_scale"], c["use_layernorm"], c["precision"],
                 c.get("batch_size", 64), c.get("warmup_steps", 1000), c.get("train_subset"))
        setups.add(setup)
        key = (c["depth"], c["lr"])
        seed = c["seed"]
        if seed in runs[key]:
            raise SystemExit(f"duplicate (depth={key[0]}, lr={key[1]}, seed={seed}) in {results_dir}")
        runs[key][seed] = m
    if len(setups) > 1:
        raise SystemExit(f"{results_dir} mixes setups {setups}; put each setup in its own folder")
    return runs, setups.pop() if setups else None


def grid(runs, key):
    depths = sorted({d for d, _ in runs})
    lrs = sorted({lr for _, lr in runs})
    seeds = sorted({s for by_seed in runs.values() for s in by_seed})
    # vals[depth][lr][seed] = float (NaN if diverged), missing seed omitted from dict
    vals = {
        d: {lr: {s: metric_val(m, key) for s, m in runs.get((d, lr), {}).items()} for lr in lrs}
        for d in depths
    }
    return depths, lrs, seeds, vals


def best_lr(lrs, means, higher_better):
    ok = [(lr, v) for lr, v in zip(lrs, means) if np.isfinite(v)]
    if not ok:
        return np.nan, np.nan
    return (max if higher_better else min)(ok, key=lambda t: t[1])


def stats(seed_map):
    arr = np.array(list(seed_map.values()), dtype=float)
    n_present = len(arr)
    finite = arr[np.isfinite(arr)]
    n_div = n_present - len(finite)
    mean = float(finite.mean()) if len(finite) else np.nan
    std = float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
    return mean, std, n_present, n_div


def style_ax(ax, title):
    ax.set_xscale("log")
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel("learning rate (nominal, base width 64)", color=TEXT_2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir")
    p.add_argument("--epoch", type=int, default=None, help="epoch to read (default: each run's last)")
    p.add_argument("--best-val-epoch", choices=["val_loss", "val_acc"], default=None,
                   help="use each run's early-stopped epoch maximizing val_acc or minimizing val_loss")
    a = p.parse_args()
    runs, setup = load(a.results_dir, a.epoch, a.best_val_epoch)
    if not runs:
        raise SystemExit("no finished runs found")
    if a.best_val_epoch:
        tag = f"best_{a.best_val_epoch}" + (f"_e{a.epoch}" if a.epoch else "")
    else:
        tag = f"epoch{a.epoch}" if a.epoch else "final"
    dataset, width, _heads, _patch, scale, ln, precision, _bs, _warmup, _sub = setup
    all_seeds = sorted({s for by_seed in runs.values() for s in by_seed})
    n_seeds = len(all_seeds)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0), facecolor=SURFACE)
    table = []
    chosen_lrs = {}  # (metric_key, depth) -> best_lr
    for ax, (key, (title, higher)) in zip(axes.flat, METRICS.items()):
        depths, lrs, seeds, vals = grid(runs, key)
        colors = RAMPS.get(len(depths), RAMPS[5])
        print(f"\n{title} at {tag} (rows: depth, cols: lr; mean over finite seeds, * = partial divergence)")
        print("  depth " + "".join(f"{lr:>11.2e}" for lr in lrs) + "    best lr")
        for d, color in zip(depths, colors):
            per_lr = [stats(vals[d][lr]) for lr in lrs]
            means = [s[0] for s in per_lr]
            stds = [s[1] for s in per_lr]
            n_pres = [s[2] for s in per_lr]
            n_divs = [s[3] for s in per_lr]
            blr, bval = best_lr(lrs, means, higher)
            chosen_lrs[(key, d)] = blr
            best_idx = lrs.index(blr) if np.isfinite(blr) else None
            # Spread of the best lr across aligned seeds (log10), using sample std (ddof=1).
            per_seed = []
            for s in seeds:
                seed_vals = [vals[d][lr].get(s, np.nan) for lr in lrs]
                per_seed.append(best_lr(lrs, seed_vals, higher)[0])
            log_best = np.log10([x for x in per_seed if np.isfinite(x)])
            table.append({
                "metric": key,
                "depth": d,
                "best_lr": blr,
                "best_value": bval,
                "n_diverged_at_best": n_divs[best_idx] if best_idx is not None else np.nan,
                "n_present_at_best": n_pres[best_idx] if best_idx is not None else 0,
                "log10_best_lr_mean": float(log_best.mean()) if len(log_best) else np.nan,
                "log10_best_lr_std": float(log_best.std(ddof=1)) if len(log_best) > 1 else np.nan,
                "n_seeds": len(log_best),
            })
            cells = []
            for m, np_, nd in zip(means, n_pres, n_divs):
                if not np.isfinite(m):
                    cells.append(f"{'div':>11s}" if np_ else f"{'-':>11s}")
                elif nd > 0:
                    cells.append(f"{m:10.3f}*")
                else:
                    cells.append(f"{m:11.3f}")
            blr_s = f"{blr:.2e}" if np.isfinite(blr) else "nan"
            print(f"  {d:5d} " + "".join(cells) + f"   {blr_s}")

            ax.errorbar(lrs, means, yerr=stds if n_seeds > 1 else None, color=color, lw=2, marker="o",
                        ms=6, mec=SURFACE, mew=1, capsize=0, elinewidth=1, label=f"depth {d}", zorder=2)
            if np.isfinite(blr):
                ax.plot([blr], [bval], marker="o", ms=11, color=color, mec=SURFACE, mew=2, zorder=3)
            # Mark all-diverged LRs with × at top margin; partial divergence gets × with k/n label.
            y = 0.97 - 0.05 * depths.index(d)
            all_div = [lr for lr, np_, nd in zip(lrs, n_pres, n_divs) if np_ and nd == np_]
            part_div = [(lr, nd, np_) for lr, np_, nd in zip(lrs, n_pres, n_divs) if 0 < nd < np_]
            if all_div:
                ax.plot(all_div, [y] * len(all_div), ls="none", marker="x", ms=7, mew=2, color=color,
                        transform=ax.get_xaxis_transform(), clip_on=False, zorder=3)
            for lr, nd, np_ in part_div:
                ax.plot([lr], [y], ls="none", marker="x", ms=6, mew=1.5, color=color,
                        transform=ax.get_xaxis_transform(), clip_on=False, zorder=3)
                ax.text(lr, y, f" {nd}/{np_}", color=color, fontsize=7, va="center",
                        transform=ax.get_xaxis_transform(), clip_on=False)
        style_ax(ax, title)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, fontsize=9,
               labelcolor=TEXT)
    fig.suptitle(f"ViT ({dataset}) width {width}, {scale}, LayerNorm {'on' if ln else 'off'}, {precision}, "
                 f"{n_seeds} seed(s), {tag}  (large dot = best lr, × = diverged)",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(a.results_dir)
    fig.savefig(out / f"lr_sweep_{tag}.png", dpi=150)
    plt.close(fig)

    # Generalization gap figure (val vs clean train_eval).
    fig_g, axes_g = plt.subplots(1, 2, figsize=(9.2, 3.8), facecolor=SURFACE)
    for ax, (key, (title, _)) in zip(axes_g, GAP_METRICS.items()):
        depths, lrs, _, vals = grid(runs, key)
        colors = RAMPS.get(len(depths), RAMPS[5])
        for d, color in zip(depths, colors):
            per_lr = [stats(vals[d][lr]) for lr in lrs]
            means = [s[0] for s in per_lr]
            stds = [s[1] for s in per_lr]
            ax.errorbar(lrs, means, yerr=stds if n_seeds > 1 else None, color=color, lw=2, marker="o",
                        ms=6, mec=SURFACE, mew=1, capsize=0, elinewidth=1, label=f"depth {d}", zorder=2)
        ax.axhline(0.0, color=TEXT_2, lw=0.8, ls="--", zorder=1)
        style_ax(ax, title)
    handles_g, labels_g = axes_g[0].get_legend_handles_labels()
    fig_g.legend(handles_g, labels_g, loc="upper right", ncol=len(labels_g), frameon=False, fontsize=9,
                 labelcolor=TEXT)
    fig_g.suptitle(f"Generalization gap ({n_seeds} seed(s), {tag})", x=0.01, ha="left", color=TEXT, fontsize=11)
    fig_g.tight_layout(rect=(0, 0, 1, 0.90))
    fig_g.savefig(out / f"gen_gap_{tag}.png", dpi=150)
    plt.close(fig_g)

    with open(out / f"best_lr_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # Final test reporting + transfer regret from shallowest depth (test never selects LR).
    depths = sorted({d for d, _ in runs})
    d_min = depths[0]
    test_rows = []
    print(f"\nTest performance & transfer regret from depth {d_min} ({tag}; test never selects LR):")
    print(f"  {'selector':>10s} {'depth':>5s} {'best_lr':>10s} {'val_acc':>8s} {'test_acc':>9s} "
          f"{'test_loss':>10s} {'gap_acc':>8s} {'reg_acc':>8s} {'reg_loss':>9s}")
    for selector in ("val_acc", "val_loss", "train_loss"):
        shallow_lr = chosen_lrs.get((selector, d_min), np.nan)
        for d in depths:
            blr = chosen_lrs.get((selector, d), np.nan)
            by_seed = runs.get((d, blr), {}) if np.isfinite(blr) else {}
            by_seed_tr = runs.get((d, shallow_lr), {}) if np.isfinite(shallow_lr) else {}
            def _ms(src, k):
                return stats({s: metric_val(m, k) for s, m in src.items()})[:2]
            va_m, va_s = _ms(by_seed, "val_acc")
            ta_m, ta_s = _ms(by_seed, "test_acc")
            tl_m, tl_s = _ms(by_seed, "test_loss")
            te_m, _ = _ms(by_seed, "train_eval_acc")
            tr_ta_m, _ = _ms(by_seed_tr, "test_acc")
            tr_tl_m, _ = _ms(by_seed_tr, "test_loss")
            # Positive regret = test performance lost by transferring shallowest depth's LR.
            reg_acc = ta_m - tr_ta_m if np.isfinite(ta_m) and np.isfinite(tr_ta_m) else np.nan
            reg_loss = tr_tl_m - tl_m if np.isfinite(tl_m) and np.isfinite(tr_tl_m) else np.nan
            gap_arr = [m["train_eval_acc"] - m["test_acc"] for m in by_seed.values() if m is not None]
            gap_m = float(np.mean(gap_arr)) if gap_arr else np.nan
            gap_s = float(np.std(gap_arr, ddof=1)) if len(gap_arr) > 1 else 0.0
            test_rows.append({
                "selector": selector, "depth": d, "best_lr": blr,
                "shallow_depth": d_min, "shallow_best_lr": shallow_lr,
                "val_acc_mean": va_m, "val_acc_std": va_s,
                "test_acc_mean": ta_m, "test_acc_std": ta_s,
                "test_loss_mean": tl_m, "test_loss_std": tl_s,
                "transferred_test_acc_mean": tr_ta_m, "transferred_test_loss_mean": tr_tl_m,
                "regret_test_acc": reg_acc, "regret_test_loss": reg_loss,
                "train_eval_acc_mean": te_m,
                "train_test_gap_acc_mean": gap_m, "train_test_gap_acc_std": gap_s,
            })
            blr_s = f"{blr:.2e}" if np.isfinite(blr) else "nan"
            print(f"  {selector:>10s} {d:5d} {blr_s:>10s} {va_m:8.3f} {ta_m:9.3f} {tl_m:10.3f} "
                  f"{gap_m:8.3f} {reg_acc:+8.4f} {reg_loss:+9.4f}")
    with open(out / f"test_at_best_lr_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0]))
        w.writeheader()
        w.writerows(test_rows)

    print(f"\nsaved {out / f'lr_sweep_{tag}.png'}, gen_gap_{tag}.png, best_lr_{tag}.csv, test_at_best_lr_{tag}.csv")


if __name__ == "__main__":
    main()
