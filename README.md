# Depthwise Hyperparameter Transfer in Residual ViTs (CSCI 567)

PyTorch + Microsoft `mup` implementation testing depthwise learning-rate transfer in $1/\sqrt{L}$-scaled Vision Transformers on CIFAR-10, based on Bordelon et al. (ICLR 2024), *Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit* (arXiv:2309.16620).

Our experiment replicates the paper's short-horizon (20-epoch) ViT transfer check and extends training to 100 epochs to test whether the optimal learning rate still transfers across depth under validation and test metrics once models overfit.

## Setup (Jetstream2)

On a Jetstream2 GPU instance (with persistent storage under `/workspace`):

```bash
source /workspace/env.sh
pip install -r requirements.txt
```

- **Dataset:** CIFAR-10 downloads automatically on first run to `/workspace/data` (override with `DATA_DIR=/path/to/data` or `--data-dir`).
- **Checkpoints:** Saved automatically to `/workspace/checkpoints` (outside synced `results/` folders; override with `--ckpt-dir` or disable with `--no-ckpt`), keeping only the latest epoch per run and deleting it upon completion.
- **Persistent sessions:** Run long sweeps inside `tmux` (`tmux new -s train`, detach with `Ctrl-b d`), pull `.json`/`.csv`/`.log` results with `js2 pull-results`, and shelve the instance with `js2 stop` when finished.

## Repository layout

- `experiments/model.py` — µP ViT with switches for depth, width, LayerNorm (`--use-layernorm`), and residual branch scaling (`inv_sqrt_L` vs. `none`). Self-test runs shape, init-depth, and gradient checks.
- `experiments/data.py` — CIFAR-10 loaders (`train` 45k augmented, `train_eval` 5k clean subset, `val` 5k clean held out with fixed split seed 0, `test` 10k) with deterministic `(seed, epoch)` shuffling via `EpochSampler`.
- `experiments/train.py` — Single training run (`MuAdam`, 1000-step linear warmup then constant LR, fp32 default) logging per-epoch metrics to JSON, with atomic per-epoch checkpoint/resume, `SIGTERM` graceful pause, mid-epoch/eval finiteness checks, and optional step diagnostics (`--diag-every`).
- `experiments/sweep.py` — Multi-config grid runner with `--hours` graceful stop, resume-safe log appending, and deepest-first scheduling.
- `experiments/coord_check.py` — µP vs. standard-parameterization coordinate check across widths 64–1024.
- `experiments/plot.py` — Plots LR sweeps and generalization gaps, outputs aligned-seed best-LR tables (`ddof=1`), early-stopped views (`--best-val-epoch`), and test-set transfer regret (test metrics are never used to select LRs).
- `experiments/PRELIMINARY_RESULTS.md` — Summary tables and trends from preliminary verification runs.
- `report/` — Course check-in report.

## Running

All commands run from `experiments/`:

```bash
# 1. Sanity checks (data, model shape/depth/grad, µP coordinate check)
python data.py
python model.py
python coord_check.py

# 2. Single training run
python train.py --depth 8 --lr 1e-3 --seed 0 --epochs 100 --out-dir results/main

# 3. Grid sweep (resumable; optional --hours cap pauses cleanly after current epoch)
python sweep.py --depths 4 8 16 32 --lrs 1e-4 2.2e-4 4.6e-4 7e-4 1e-3 1.5e-3 2.2e-3 \
  --seeds 0 1 2 3 4 --epochs 100 --out-dir results/main

# 4. Plot & summarize (final epoch, fixed epoch, or early-stopped by val)
python plot.py results/main --epoch 20
python plot.py results/main --epoch 100
python plot.py results/main --best-val-epoch val_loss
python plot.py results/main --best-val-epoch val_acc
```

## Implementation choices for details unspecified in the paper

- **Architecture:** Patch size 4 (64 tokens for 32×32 CIFAR-10); width 256 with 4 attention heads ($d_{\text{head}} = 64$); MLP hidden dimension $4\times$ width (GeLU); mean-pooling over tokens instead of a class token; $L$ counts Transformer blocks so both attention and MLP residual branches receive $1/\sqrt{L}$.
- **µP & initialization:** Base/delta shape widths 64 and 128 (`mup.set_base_shapes`); linear weights initialized with $\mathcal{N}(0, 1/\text{fan\_in})$ before `set_base_shapes` (which rescales `MuReadout`); query projection initialized to 0; attention logits scaled by $1/d_{\text{head}}$; no key bias (softmax-invariant); all other biases 0; learned position embeddings $\mathcal{N}(0, 0.02^2)$.
- **Learning rate convention:** `MuAdam` scales hidden width×width matrices by `base_width / width` ($64/256 = 1/4$). Embeddings, position embeddings, biases, and `MuReadout` use `--lr` directly.
- **Training:** Pre-LN LayerNorm off by default (matching Fig 3(a)); `fp32`; batch size 64 with `drop_last=True`; 1000-step linear warmup then constant LR; Adam defaults; no weight decay; no gradient clipping.
- **Data & splits:** 5k validation images drawn uniformly from the 50k training split with fixed `split_seed=0` (478–526 images/class); `train_eval` uses a clean 5k subset of the remaining 45k training images. Augmentations (Appendix A.4): random horizontal flip, 10° rotation, affine shear 10° with scale 0.8–1.2, and brightness/contrast/saturation jitter 0.2.

## Verification status

Preliminary verification runs passed for all pre-sweep checks:
- **Model & µP checks:** Shape/gradient checks, depth-at-init scaling ($1/\sqrt{L}$ residual RMS flat across depths 1–64 vs. exponential growth without scaling), and µP coordinate check across widths 64–1024 (activation width slopes $\le 0.17$ after step 1 vs. standard-Adam divergence by step 4).
- **Short-horizon replication (Fig 3(a), 20 epochs):** Optimal LR aligned at `1e-3` across depths 4, 8, 16, and 32 across all training and validation metrics.
- **Long-horizon stability (100 epochs):** Depth 32 at `lr=1e-3` trained cleanly through 100 epochs without divergence while showing clear overfitting (`val_loss` rising from `0.571` at epoch 20 to `0.836` at epoch 100 as clean train accuracy reached `99.1%`).

For full hardware/software consistency, preliminary artifacts are not committed; all verification checks (`data.py`, `model.py`, `coord_check.py`) and the full multi-seed 100-epoch sweep will be re-run on Jetstream2 prior to the final report submission. See [experiments/PRELIMINARY_RESULTS.md](experiments/PRELIMINARY_RESULTS.md) for the full preliminary tables, divergence diagnostic, and 100-epoch overfitting trajectory.
