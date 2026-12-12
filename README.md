# Depthwise Hyperparameter Transfer in Residual ViTs (CSCI 567)

PyTorch + Microsoft `mup` implementation testing depthwise learning-rate transfer in $1/\sqrt{L}$-scaled Vision Transformers on **Tiny ImageNet** (and CIFAR-10), based on Bordelon et al. (ICLR 2024), *Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit* (arXiv:2309.16620).

Our experiment replicates the paper's short-horizon (20-epoch) ViT transfer check (Fig 3(a), Tiny ImageNet) and extends training to ~100 epochs to test whether the optimal learning rate still transfers across depth under validation and test metrics once models overfit.

## Setup (Jetstream2)

On a Jetstream2 GPU instance (with persistent storage under `/workspace`):

```bash
source /workspace/env.sh
pip install -r requirements.txt
```

- **Dataset:** Tiny ImageNet (`--dataset tiny_imagenet`) and CIFAR-10 (`--dataset cifar10`) download automatically on first run to `/workspace/data` (override with `DATA_DIR=/path/to/data` or `--data-dir`).
- **Checkpoints:** Saved automatically to `/workspace/checkpoints` (outside synced `results/` folders; override with `--ckpt-dir` or disable with `--no-ckpt`), keeping only the latest epoch per run and deleting it upon completion.
- **Persistent sessions:** Run long sweeps inside `tmux` (`tmux new -s train`, detach with `Ctrl-b d`), pull `.json`/`.csv`/`.log` results with `js2 pull-results`, and shelve the instance with `js2 stop` when finished.

## Repository layout

- `experiments/model.py` — µP ViT with switches for depth, width, LayerNorm (`--use-layernorm`), and residual branch scaling (`inv_sqrt_L` vs. `none`). Self-test runs shape, init-depth, and gradient checks.
- `experiments/data.py` — Loaders for Tiny ImageNet (64×64, 200 classes: 90k train aug, 5k clean `train_eval`, 10k held-out `val` with `split_seed=0`, 10k official labeled `val/` as `test`) and CIFAR-10 (32×32, 10 classes: 45k train, 5k `train_eval`, 5k `val`, 10k `test`), with deterministic `(seed, epoch)` shuffling via `EpochSampler`.
- `experiments/train.py` — Single training run (`--dataset {cifar10,tiny_imagenet}`, `MuAdam`, 1000-step linear warmup then constant LR, `fp32` / `tf32` / `bf16`) logging per-epoch metrics to JSON, with atomic per-epoch checkpoint/resume, `SIGTERM` graceful pause, mid-epoch/eval finiteness checks, and optional step diagnostics (`--diag-every`).
- `experiments/sweep.py` — Multi-config grid runner with `--hours` graceful stop, resume-safe log appending, and deepest-first scheduling.
- `experiments/coord_check.py` — µP vs. standard-parameterization coordinate check (`--dataset {cifar10,tiny_imagenet}`) across widths 64–1024.
- `experiments/plot.py` — Plots LR sweeps and generalization gaps, outputs aligned-seed best-LR tables (`ddof=1`), early-stopped views (`--best-val-epoch`), and test-set transfer regret (test metrics are never used to select LRs).
- `experiments/results/tiny_coord_check/` — Tiny ImageNet µP vs. standard-parameterization coordinate check plots and CSVs.
- `experiments/results/tiny_preflight/` — 20-epoch Tiny ImageNet LR-bracket pre-flight check (depths 8, 32; 5 LRs; seed 0).
- `experiments/results/tiny_main/` — Main 108-run Tiny ImageNet no-LayerNorm sweep (depths 4, 8, 16, 32 × 9 LRs × 3 seeds × 100 epochs) with epoch-20, epoch-100, and early-stopped plots and CSVs.
- `experiments/results/tiny_preln/` — 54-run Tiny ImageNet Pre-LN ablation (`--use-layernorm`; depths 4, 8, 32 × 6 LRs × 3 seeds × 100 epochs) with epoch-20, epoch-100, and early-stopped plots and CSVs.
- `experiments/PRELIMINARY_RESULTS.md` & `experiments/preliminary_results/` — Summary tables, plots, and CSVs from preliminary CIFAR-10 verification runs.
- `report/` — Course check-in report.

## Running

All commands run from `experiments/`:

```bash
# 1. Sanity checks (data, model shape/depth/grad, µP coordinate check)
python data.py --dataset tiny_imagenet
python model.py
python coord_check.py --dataset tiny_imagenet --out-dir results/tiny_coord_check

# 2. Single training run (patch_size auto-defaults to 8 for tiny_imagenet, 4 for cifar10)
python train.py --dataset tiny_imagenet --depth 32 --lr 1e-3 --seed 0 --epochs 100 \
  --precision tf32 --out-dir results/tiny_main

# 3. Main no-LayerNorm sweep (108 runs: 4 depths x 9 LRs x 3 seeds x 100 epochs)
python sweep.py --depths 4 8 16 32 \
  --lrs 1.2e-5 2.5e-5 5e-5 1e-4 2e-4 4e-4 7e-4 1e-3 1.8e-3 \
  --seeds 0 1 2 --epochs 100 --parallel 3 \
  --dataset tiny_imagenet --precision tf32 --out-dir results/tiny_main

# 3b. Pre-LN ablation (54 runs: 3 depths x 6 LRs x 3 seeds x 100 epochs)
python sweep.py --depths 4 8 32 \
  --lrs 2.5e-5 5e-5 1e-4 4e-4 1e-3 1.8e-3 \
  --seeds 0 1 2 --epochs 100 --parallel 3 \
  --dataset tiny_imagenet --precision tf32 --use-layernorm --out-dir results/tiny_preln

# 4. Plot & summarize (fixed epoch or early-stopped by validation metric)
python plot.py results/tiny_main --epoch 20
python plot.py results/tiny_main --epoch 100
python plot.py results/tiny_main --best-val-epoch val_loss
python plot.py results/tiny_main --best-val-epoch val_acc
```

## Implementation choices for details unspecified in the paper

- **Architecture:** 64 tokens (`patch_size=8` on 64×64 Tiny ImageNet; `patch_size=4` on 32×32 CIFAR-10); width 256 with 4 attention heads ($d_{\text{head}} = 64$); MLP hidden dimension $4\times$ width (GeLU); mean-pooling over tokens instead of a class token; $L$ counts Transformer blocks so both attention and MLP residual branches receive $1/\sqrt{L}$.
- **µP & initialization:** Base/delta shape widths 64 and 128 (`mup.set_base_shapes`); linear weights initialized with $\mathcal{N}(0, 1/\text{fan\_in})$ before `set_base_shapes` (which rescales `MuReadout`); query projection initialized to 0; attention logits scaled by $1/d_{\text{head}}$; no key bias (softmax-invariant); all other biases 0; learned position embeddings $\mathcal{N}(0, 0.02^2)$.
- **Learning rate convention:** `MuAdam` scales hidden width×width matrices by `base_width / width` ($64/256 = 1/4$). Embeddings, position embeddings, biases, and `MuReadout` use `--lr` directly.
- **Training:** Pre-LN LayerNorm off by default (matching Fig 3(a)); `fp32` default (`--precision tf32` supported on A100); batch size 64 with `drop_last=True`; 1000-step linear warmup then constant LR; Adam defaults; no weight decay; no gradient clipping.
- **Data & splits:**
  - **Tiny ImageNet (official sweep):** 10k validation images drawn uniformly from the 100k training split (`split_seed=0`); 5k clean `train_eval` subset from the remaining 90k training images; official 10k labeled `val/` split used as the held-out `test` set (official Tiny ImageNet `test/` has no public labels). Channel mean `(0.4802, 0.4481, 0.3975)`, std `(0.2302, 0.2265, 0.2262)`.
  - **CIFAR-10 (initial verification):** 5k validation images (`split_seed=0`, 478–526/class), 5k clean `train_eval`, 10k `test`.
  - Augmentations (Appendix A.4): random horizontal flip, 10° rotation, affine shear 10° with scale 0.8–1.2, and brightness/contrast/saturation jitter 0.2.

## Completed experiments (Jetstream2 `a100`, `tf32`)

All official report experiments were run on Tiny ImageNet (`64×64`, 200 classes, `patch_size=8` → 64 tokens, width 256, 4 heads, `inv_sqrt_L`, `MuAdam`, `tf32`) on Jetstream2 `a100`:

- **µP coordinate check (`results/tiny_coord_check/`):** Passed across widths 64–1024 (median activation width slopes `0.00–0.17` with 0 NaNs under µP vs. `1.72` by step 2 and 48/48 NaN layers by step 4 under plain Adam).
- **20-epoch pre-flight LR bracket (`results/tiny_preflight/`):** 10 runs (depths 8, 32 × 5 LRs `3e-5..3e-3` × seed 0) confirming optimum around `1e-3` on training metrics and divergence at `3e-3`.
- **Main no-LayerNorm sweep (`results/tiny_main/`):** 108 runs (depths `4, 8, 16, 32` × 9 LRs `1.2e-5..1.8e-3` × seeds `0, 1, 2` × 100 epochs). 96/96 runs in `1.2e-5..1e-3` finished all 100 epochs; 12/12 runs at `1.8e-3` survived epoch 20 and diverged between epochs 31 and 83.
- **Pre-LN ablation (`results/tiny_preln/`):** 54 runs (`--use-layernorm`, depths `4, 8, 32` × 6 LRs `2.5e-5..1.8e-3` × seeds `0, 1, 2` × 100 epochs). 54/54 runs finished all 100 epochs with 0 divergences.

Earlier preliminary single-seed verification runs on CIFAR-10 (shape/init-depth checks, 20-epoch Fig 3(a) check, `lr=3e-3` step-level divergence diagnostic, and 100-epoch depth-32 trial) are documented in [experiments/PRELIMINARY_RESULTS.md](experiments/PRELIMINARY_RESULTS.md).
