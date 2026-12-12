# Preliminary Verification Results & Trends

> **Note:** All results below come from preliminary single-seed **CIFAR-10** verification runs used to validate the µP ViT implementation and design the main sweep. Summary plots and CSVs are stored in [`preliminary_results/`](preliminary_results/) for team review (raw run artifacts are omitted). The official multi-seed **Tiny ImageNet** verification and sweep results are stored in `results/tiny_coord_check/`, `results/tiny_preflight/`, `results/tiny_main/`, and `results/tiny_preln/`.

---

## 1. Architecture & µP Verification (Pass)

- **Parameter counts (width 256, 4 heads, patch size 4):** 3.2M (depth 4), 6.3M (depth 8), 12.6M (depth 16), 25.3M (depth 32).
- **µP coordinate check (`coord_check.py`, widths 64–1024, depth 4, `lr=1e-2`, 5 steps, 3 seeds):**
  - **µP:** Every layer's log-log activation-vs-width slope stays $\le 0.17$ after step 1 (the readout layer's `0.49` slope at step 1 is expected from $1/\sqrt{\text{width\_mult}}$ initialization scaling).
  - **Standard parameterization (plain Adam):** Median width slope reaches `1.8` by step 2, and widths up to 1024 hit `NaN` by step 4.
- **Depth check at initialization (`model.py`, width 256, depths 1–64, last-block residual RMS):**
  - **`inv_sqrt_L` (no LayerNorm):** Flat at `1.3–1.6` across all depths 1–64.
  - **`none` (no LayerNorm):** Explodes exponentially (`35` at depth 8, $2\times 10^7$ at depth 32).
  - **`none` + LayerNorm:** Grows as $\sqrt{L}$.

![µP Coordinate Check](preliminary_results/coord_check_mup.png)
![Standard Parameterization Coordinate Check](preliminary_results/coord_check_sp.png)

*(CSVs: [`coord_check_mup.csv`](preliminary_results/coord_check_mup.csv), [`coord_check_sp.csv`](preliminary_results/coord_check_sp.csv))*

---

## 2. Short-Horizon Fig 3(a) Replication — 20 Epochs (Pass)

Setup: width 256, `inv_sqrt_L`, no LayerNorm, `MuAdam`, `fp32`, seed 0, 20 epochs, CIFAR-10.

### Clean Train Loss (5k `train_eval`) at Epoch 20
| Depth | `1e-4` | `3e-4` | `1e-3` | `3e-3` | `1e-2` | Best LR |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.165 | 0.775 | **0.493** | 0.554 | div | `1.00e-03` |
| 8 | 1.061 | 0.668 | **0.376** | div | div | `1.00e-03` |
| 16 | 0.943 | 0.579 | **0.317** | div | div | `1.00e-03` |
| 32 | 0.830 | 0.491 | **0.297** | div | div | `1.00e-03` |

### Validation Loss at Epoch 20
| Depth | `1e-4` | `3e-4` | `1e-3` | `3e-3` | `1e-2` | Best LR |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.183 | 0.858 | **0.690** | 0.690 | div | `1.00e-03` |
| 8 | 1.085 | 0.769 | **0.623** | div | div | `1.00e-03` |
| 16 | 0.982 | 0.743 | **0.602** | div | div | `1.00e-03` |
| 32 | 0.906 | 0.682 | **0.598** | div | div | `1.00e-03` |

### Performance & Generalization Gap at `lr=1e-3` (Epoch 20)
| Depth | Clean Train Acc (`train_eval`) | Val Acc | Test Acc | Train–Val Acc Gap |
|---:|---:|---:|---:|---:|
| 4 | 0.822 | 0.764 | 0.768 | 5.8% |
| 8 | 0.867 | 0.791 | 0.785 | 7.6% |
| 16 | 0.887 | 0.801 | 0.795 | 8.6% |
| 32 | 0.890 | 0.807 | 0.799 | 8.3% |

**Trends observed:**
- **Paper replication holds at epoch 20:** `lr=1e-3` is optimal at every depth (4, 8, 16, 32) across all training and validation metrics, and deeper models converge faster at the same LR.
- **Early-stopping hint even at 20 epochs:** Under early stopping by minimum `val_loss`, depth 4 actually achieves a lower `val_loss` at `3e-3` (`0.632`, `val_acc=0.775`) than at `1e-3` (`0.677`, `val_acc=0.771`), whereas depths 8, 16, and 32 all diverge at `3e-3`.
- **Late instability at `3e-3`:** While `1e-2` diverged immediately (epoch 2) at all depths, `3e-3` trained smoothly for 14–18 epochs before suddenly hitting `NaN` at depths 8, 16, and 32 (epochs 15, 17, 19).

![20-epoch LR Sweep (Final Epoch)](preliminary_results/lr_sweep_final.png)
![20-epoch Generalization Gap (Final Epoch)](preliminary_results/gen_gap_final.png)
![20-epoch LR Sweep (Best Val Loss Epoch)](preliminary_results/lr_sweep_best_val_loss.png)
![20-epoch Generalization Gap (Best Val Loss Epoch)](preliminary_results/gen_gap_best_val_loss.png)

*(CSVs: [`best_lr_final.csv`](preliminary_results/best_lr_final.csv), [`test_at_best_lr_final.csv`](preliminary_results/test_at_best_lr_final.csv), [`best_lr_best_val_loss.csv`](preliminary_results/best_lr_best_val_loss.csv), [`test_at_best_lr_best_val_loss.csv`](preliminary_results/test_at_best_lr_best_val_loss.csv))*

---

## 3. Late-Divergence Diagnostic at `lr=3e-3`

To verify that the `3e-3` crash was not an implementation bug (and to check whether `1e-3` risked similar late failure over 100 epochs), we ran step-level diagnostics (`--diag-every 25` / `50`) tracking max attention logit (`max(|q·k / d_head|)`), residual stream RMS, output logit scale, and gradient norm:

- **Depth 8 (`lr=3e-3`):** Survived 20 epochs under `EpochSampler` (`val_acc=0.778`), confirming `3e-3` sits right on the stability edge. While `resid_rms_last` (`1.64 → 2.26`) and `grad_norm` (`1.2–3.4`) stayed bounded, `max_attn_logit` crossed `100` by epoch 2 and spiked to `294` (step 8250) and `569` (step 12600).
- **Depth 16 (`lr=3e-3`):** Diverged at epoch 17, step 11375. Right before failure:

| Step | Batch Loss | `max_attn_logit` (block) | `resid_rms_last` | `logit_max` | `grad_norm` | `grad_max` (param) |
|---:|---:|---:|---:|---:|---:|---:|
| 11300 | 0.539 | 167.8 (blk 15) | 1.78 | 12.4 | 1.72 | 0.069 (`readout.bias`) |
| 11325 | 0.800 | 149.4 (blk 15) | 1.77 | 16.2 | 2.11 | 0.059 (`readout.bias`) |
| **11350** | **4414.4** | **5.47e8** (blk 15) | **3326.5** | **10701.7** | **nan** | **7.93e29** (`blocks.4.attn.v.weight`) |
| **11375** | **nan** | **nan** | **nan** | **nan** | **nan** | **nan** |

**Mechanism:** Without LayerNorm, both the MLP and attention value branches scale linearly with the residual norm $h$, so aligned per-block gains compound exponentially with depth ($(1 + c/\sqrt{L})^L \approx e^{c\sqrt{L}}$). Once triggered, `resid_rms` jumped $1880\times$ in $<25$ steps, attention logits (quadratic in $h$) jumped $\approx 1880^2\times$, and backprop amplified gradients to $7.9\times 10^{29}$ → fp32 overflow (`NaN`). Additionally, `MuAdam` normalizes gradients by $\sqrt{v_t}$ and does not scale block LRs by $1/\sqrt{L}$, reducing stability margin at larger depths.

*(Step-level CSVs: [`diag_d8_lr3e-3.csv`](preliminary_results/diag_d8_lr3e-3.csv), [`diag_d16_lr3e-3.csv`](preliminary_results/diag_d16_lr3e-3.csv))*

---

## 4. Long-Horizon Stability & Overfitting Trial — 100 Epochs (Pass)

Setup: deepest model (**depth 32**), `lr=1e-3`, width 256, `inv_sqrt_L`, no LayerNorm, `fp32`, seed 0, 100 epochs (`--diag-every 200`).

### Stability Across 100 Epochs
- Completed all 100 epochs with **zero instability or upward creep**:
  - `resid_rms_last`: mean `2.30`, max `2.61`, epoch-100 `2.17`
  - `max_attn_logit`: mean `63.1`, max `177.1`, epoch-100 `78.9`
  - `grad_norm`: mean `1.54`, max `3.70`, epoch-100 `1.55`
- **Conclusion:** No architectural change (LayerNorm / gradient clipping) is needed to run the exact no-LayerNorm paper setup cleanly through 100 epochs around the optimum.

### Overfitting Trajectory (Depth 32, `lr=1e-3`)
| Epoch | Clean Train (`loss / acc`) | Val (`loss / acc`) | Test (`loss / acc`) | Train–Val Acc Gap |
|---:|---:|---:|---:|---:|
| **20** (paper) | 0.294 / 0.898 | **0.571** / 0.812 | 0.582 / 0.797 | 8.6% |
| **50** | 0.036 / 0.989 | 0.733 / **0.827** | 0.759 / 0.811 | 16.2% |
| **75** | 0.045 / 0.984 | 0.876 / 0.812 | 0.909 / 0.809 | 17.2% |
| **100** | **0.027 / 0.991** | **0.836** / 0.817 | **0.898** / 0.802 | **17.4%** |

- `val_loss` reaches its minimum right at **epoch 20** (`0.571`) and degrades markedly thereafter (peaking at `0.976` at epoch 93) as clean train accuracy climbs to `99.1%` and `train_eval_loss` drops $11\times$ (`0.294 → 0.027`).
- `val_acc` peaks at **epoch 50** (`0.827`) and plateaus, doubling the train–val accuracy gap from `8.6%` to `17.4%`.

*(Step-level stability CSV: [`diag_d32_lr1e-3_100ep.csv`](preliminary_results/diag_d32_lr1e-3_100ep.csv))*

---

## 5. Completed Official Jetstream2 Runs (Tiny ImageNet)

Following the preliminary CIFAR-10 verification above, all official report experiments were run on Jetstream2 (`a100`, `--precision tf32`) on **Tiny ImageNet** (`64×64`, 200 classes, `patch_size=8` → 64 tokens):
1. **Verification & pre-flight:** `results/tiny_coord_check/` (µP vs. SP coordinate check) and `results/tiny_preflight/` (20-epoch LR-bracket check: depths `8, 32` × 5 LRs `3e-5..3e-3` × seed 0).
2. **Main no-LayerNorm sweep (`results/tiny_main/`, 108 runs):** Depths `4, 8, 16, 32` × 9 LRs (`1.2e-5, 2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4, 7e-4, 1e-3, 1.8e-3`) × seeds `0, 1, 2` × 100 epochs, evaluated at epoch 20, epoch 100, and early-stopped epochs (`best_val_loss`, `best_val_acc`).
3. **Pre-LN ablation (`results/tiny_preln/`, 54 runs):** `--use-layernorm` across depths `4, 8, 32` × 6 LRs (`2.5e-5, 5e-5, 1e-4, 4e-4, 1e-3, 1.8e-3`) × seeds `0, 1, 2` × 100 epochs, evaluated with the same four views.
