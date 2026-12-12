import argparse
import contextlib
import csv
import importlib.metadata
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mup import MuAdam

from data import DATASETS, get_loaders
from model import build_model


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), default="cifar10")
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--patch-size", type=int, default=None, help="default: 4 for cifar10, 8 for tiny_imagenet")
    p.add_argument("--use-layernorm", action="store_true")
    p.add_argument("--residual-scale", choices=["none", "inv_sqrt_L"], default="inv_sqrt_L")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default="fp32")
    p.add_argument("--train-subset", type=int, default=None, help="use only N training images (debugging)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    p.add_argument("--ckpt-dir", default=None,
                   help="checkpoint folder (default: /workspace/checkpoints if /workspace exists, else <out-dir>/checkpoints)")
    p.add_argument("--no-ckpt", action="store_true", help="disable checkpoint save/resume")
    p.add_argument("--diag-every", type=int, default=0, help="log attention/resid/logit/grad stats every N steps")
    p.add_argument("--check-finite-every", type=int, default=50, help="check loss finiteness every N steps")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    if a.patch_size is None:
        a.patch_size = DATASETS[a.dataset]["default_patch_size"]
    return a


def run_id(a):
    ds_prefix = f"{a.dataset}_" if a.dataset != "cifar10" else ""
    rid = f"{ds_prefix}d{a.depth}_w{a.width}_lr{a.lr:.2e}_s{a.seed}_e{a.epochs}_{a.residual_scale}"
    if a.patch_size != DATASETS[a.dataset]["default_patch_size"]:
        rid += f"_p{a.patch_size}"
    rid += "_ln" if a.use_layernorm else ""
    rid += f"_{a.precision}" if a.precision != "fp32" else ""
    rid += f"_sub{a.train_subset}" if a.train_subset else ""
    return rid


def set_precision(precision):
    torch.set_float32_matmul_precision("high" if precision == "tf32" else "highest")
    if precision == "bf16":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader, device, autocast):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast():
            logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    model.train()
    return loss_sum / n, correct / n


def save_json(path, record):
    # Write then rename, so a job killed mid-write never leaves a corrupt file.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, allow_nan=False))
    os.replace(tmp, path)


def is_completed(path):
    try:
        return json.loads(path.read_text()).get("completed", False)
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def mup_version():
    try:
        return importlib.metadata.version("mup")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def warmup_scale(step_idx, warmup_steps):
    return 1.0 if warmup_steps <= 0 else min(1.0, step_idx / warmup_steps)


def save_ckpt(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def grad_stats(model):
    sq_sum, g_max, g_max_name = 0.0, 0.0, ""
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        sq_sum += g.pow(2).sum().item()
        cur_max = g.abs().max().item()
        if not math.isfinite(cur_max) or cur_max > g_max:
            g_max, g_max_name = cur_max, name
    return math.sqrt(sq_sum) if math.isfinite(sq_sum) else float("nan"), g_max, g_max_name


def main():
    a = parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = run_id(a)
    path = out_dir / f"{rid}.json"
    if not a.overwrite and is_completed(path):
        print(f"skip: {path.name} already completed")
        return

    default_ckpt_dir = Path("/workspace/checkpoints") if Path("/workspace").is_dir() else out_dir / "checkpoints"
    ckpt_path = None if a.no_ckpt else (Path(a.ckpt_dir) if a.ckpt_dir else default_ckpt_dir) / f"{rid}.pt"
    if a.overwrite and ckpt_path and ckpt_path.exists():
        ckpt_path.unlink()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.precision != "fp32" and device != "cuda":
        raise SystemExit(f"--precision {a.precision} needs a GPU")
    autocast = set_precision(a.precision)
    seed_everything(a.seed)

    ds_meta = DATASETS[a.dataset]
    loaders = get_loaders(dataset=a.dataset, data_dir=a.data_dir, batch_size=a.batch_size, seed=a.seed,
                          train_subset=a.train_subset, num_workers=a.num_workers)
    model = build_model(a.depth, a.width, n_heads=a.n_heads, patch_size=a.patch_size,
                        image_size=ds_meta["image_size"], num_classes=ds_meta["num_classes"],
                        use_layernorm=a.use_layernorm, residual_scale=a.residual_scale).to(device)
    opt = MuAdam(model.parameters(), lr=a.lr)
    # Multiplies each param group's own lr, so MuAdam's per-layer width scaling is kept.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_scale(s + 1, a.warmup_steps))

    record = {
        "run_id": rid,
        "config": vars(a),
        "env": {
            "torch": torch.__version__,
            "mup": mup_version(),
        },
        "n_params": sum(p.numel() for p in model.parameters()),
        "steps_per_epoch": len(loaders["train"]),
        "epochs": [],
        "diverged": False,
        "completed": False,
    }

    start_epoch, step, prior_wall_s = 1, 0, 0.0
    if ckpt_path and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start_epoch = ckpt["epoch"] + 1
        step = ckpt["step"]
        prior_wall_s = ckpt.get("wall_time_s", 0.0)
        record["epochs"] = ckpt.get("epochs", [])
        random.setstate(ckpt["rng_py"])
        np.random.set_state(ckpt["rng_np"])
        torch.set_rng_state(ckpt["rng_torch"].cpu())
        if device == "cuda" and ckpt.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
        print(f"[resume] {rid} from epoch {ckpt['epoch']}/{a.epochs}")

    # Allow sweep.py (--hours) to pause a run cleanly at the next epoch boundary.
    stop_requested = False

    def _request_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"signal {signum} received; will pause after current epoch", flush=True)

    signal.signal(signal.SIGTERM, _request_stop)

    print(f"{record['run_id']} | {device} | {record['n_params'] / 1e6:.1f}M params | "
          f"{record['steps_per_epoch']} steps/epoch")

    diag_fields = ["epoch", "step", "lr", "step_loss", "max_attn_logit", "max_attn_block",
                   "resid_rms_last", "resid_rms_max", "resid_rms_max_block",
                   "logit_rms", "logit_max", "grad_norm", "grad_max", "grad_max_param"]
    diag_file, diag_writer = None, None
    if a.diag_every > 0:
        diag_path = out_dir / f"{rid}_diag.csv"
        append = start_epoch > 1 and diag_path.exists()
        diag_file = open(diag_path, "a" if append else "w", newline="")
        diag_writer = csv.DictWriter(diag_file, fieldnames=diag_fields)
        if not append:
            diag_writer.writeheader()
            diag_file.flush()

    t_start = time.time()
    try:
        for epoch in range(start_epoch, a.epochs + 1):
            t_epoch = time.time()
            loaders["train"].sampler.set_epoch(epoch)
            loss_sum = torch.zeros((), device=device)
            correct = torch.zeros((), device=device, dtype=torch.long)
            n_seen = 0
            diverged_mid = False
            for batch_idx, (x, y) in enumerate(loaders["train"]):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                do_diag = a.diag_every > 0 and (step == 0 or (step + 1) % a.diag_every == 0)
                with autocast():
                    if do_diag:
                        logits, diag = model(x, return_diag=True)
                    else:
                        logits = model(x)
                loss = F.cross_entropy(logits.float(), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if do_diag:
                    gnorm, gmax, gmax_name = grad_stats(model)
                    diag_writer.writerow({
                        "epoch": epoch,
                        "step": step + 1,
                        "lr": a.lr * warmup_scale(step + 1, a.warmup_steps),
                        "step_loss": loss.item(),
                        **diag,
                        "grad_norm": gnorm,
                        "grad_max": gmax,
                        "grad_max_param": gmax_name,
                    })
                    diag_file.flush()
                opt.step()
                sched.step()
                step += 1
                # Kept on the GPU; calling .item() every step would stall the GPU.
                loss_sum += loss.detach() * len(y)
                correct += (logits.argmax(1) == y).sum()
                n_seen += len(y)

                check_now = do_diag or (a.check_finite_every > 0 and step % a.check_finite_every == 0)
                if check_now and not torch.isfinite(loss).item():
                    record["diverged"] = True
                    record["diverged_epoch"] = epoch
                    record["diverged_step"] = step
                    diverged_mid = True
                    print(f"epoch {epoch} step {step}: loss is {loss.item()}, stopping (diverged)")
                    break

            if diverged_mid:
                break

            train_loss = loss_sum.item() / n_seen
            train_time = time.time() - t_epoch

            if not math.isfinite(train_loss):
                record["diverged"] = True
                record["diverged_epoch"] = epoch
                record["diverged_step"] = step
                print(f"epoch {epoch}: loss is {train_loss}, stopping (diverged)")
                break

            # Nominal lr (the --lr value times warmup); MuAdam's hidden layers use lr * base_width / width.
            metrics = {"epoch": epoch, "step": step, "lr": a.lr * warmup_scale(step, a.warmup_steps),
                       "train_loss": train_loss, "train_acc": correct.item() / n_seen}
            eval_finite = True
            for split in ("train_eval", "val", "test"):
                s_loss, s_acc = evaluate(model, loaders[split], device, autocast)
                if not math.isfinite(s_loss):
                    eval_finite = False
                    break
                metrics[f"{split}_loss"], metrics[f"{split}_acc"] = s_loss, s_acc
            if not eval_finite:
                record["diverged"] = True
                record["diverged_epoch"] = epoch
                record["diverged_step"] = step
                print(f"epoch {epoch}: non-finite eval loss, stopping (diverged)")
                break

            metrics["train_time_s"] = train_time
            metrics["epoch_time_s"] = time.time() - t_epoch
            record["epochs"].append(metrics)
            record["wall_time_s"] = prior_wall_s + (time.time() - t_start)
            save_json(path, record)
            if ckpt_path and epoch < a.epochs:
                save_ckpt(ckpt_path, {
                    "epoch": epoch,
                    "step": step,
                    "wall_time_s": record["wall_time_s"],
                    "epochs": record["epochs"],
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "rng_py": random.getstate(),
                    "rng_np": np.random.get_state(),
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None,
                })
            print(f"epoch {epoch:3d} | train {metrics['train_loss']:.3f} / {metrics['train_acc']:.3f} | "
                  f"val {metrics['val_loss']:.3f} / {metrics['val_acc']:.3f} | "
                  f"test {metrics['test_acc']:.3f} | {train_time:.1f}s train, {metrics['epoch_time_s']:.1f}s total")
            if stop_requested and epoch < a.epochs:
                print(f"paused after epoch {epoch}/{a.epochs}; checkpoint saved at {ckpt_path}")
                return
    finally:
        if diag_file is not None:
            diag_file.close()

    record["completed"] = True
    record["wall_time_s"] = prior_wall_s + (time.time() - t_start)
    save_json(path, record)
    if ckpt_path and ckpt_path.exists():
        ckpt_path.unlink()
    print(f"saved {path}")


if __name__ == "__main__":
    main()
