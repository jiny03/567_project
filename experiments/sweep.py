import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from train import parse_args as train_args, run_id

HERE = Path(__file__).parent


def is_completed(path):
    try:
        return json.loads(path.read_text()).get("completed", False)
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def main():
    p = argparse.ArgumentParser(description="Unknown flags (e.g. --use-layernorm, --out-dir) go to train.py.")
    p.add_argument("--depths", type=int, nargs="+", required=True)
    p.add_argument("--lrs", type=float, nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--parallel", type=int, default=1, help="runs at once on the one GPU")
    p.add_argument("--hours", type=float, default=None, help="stop cleanly after N hours (saves checkpoints)")
    p.add_argument("--dry-run", action="store_true")
    a, extra = p.parse_known_args()
    os.chdir(HERE)

    jobs = []
    # Deepest (slowest) runs first, so the last runs to finish are short ones.
    for depth, lr, seed in itertools.product(sorted(a.depths, reverse=True), a.lrs, a.seeds):
        args = ["--depth", str(depth), "--lr", str(lr), "--seed", str(seed), "--epochs", str(a.epochs), *extra]
        targs = train_args(args)
        out_dir = Path(targs.out_dir)
        rid = run_id(targs)
        json_path = out_dir / f"{rid}.json"
        if is_completed(json_path) and not targs.overwrite:
            continue
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
        jobs.append((rid, args, out_dir / "logs" / f"{rid}.log", json_path))

    n_total = len(a.depths) * len(a.lrs) * len(a.seeds)
    limit_str = f", time limit {a.hours:g}h" if a.hours else ""
    print(f"{len(jobs)} of {n_total} runs to do ({n_total - len(jobs)} already completed), "
          f"{a.parallel} at a time{limit_str}")
    if a.dry_run:
        for rid, args, _, _ in jobs:
            print("  python train.py " + " ".join(args))
        return

    queue, running, failed, paused = list(jobs), [], [], []
    n_done, t0 = 0, time.time()
    deadline = t0 + a.hours * 3600 if a.hours else None
    stopping_for_time = False
    try:
        while queue or running:
            if deadline and time.time() >= deadline:
                if not stopping_for_time:
                    stopping_for_time = True
                    print(f"[time limit] {a.hours:g}h reached; pausing running job(s) after current epoch", flush=True)
                    queue.clear()
                    for _, proc, _, _, _, _ in running:
                        proc.terminate()
            while queue and len(running) < a.parallel:
                rid, args, log, json_path = queue.pop(0)
                f = open(log, "a")
                f.write(f"\n--- start {time.strftime('%Y-%m-%d %H:%M:%S')} {rid} ---\n")
                f.flush()
                proc = subprocess.Popen([sys.executable, "-u", "train.py", *args], stdout=f, stderr=subprocess.STDOUT)
                running.append((rid, proc, f, log, json_path, time.time()))
                print(f"[start] {rid}", flush=True)
            time.sleep(5)
            for item in list(running):
                rid, proc, f, log, json_path, t_start = item
                if proc.poll() is None:
                    continue
                f.close()
                running.remove(item)
                n_done += 1
                if proc.returncode != 0:
                    failed.append((rid, log))
                    status = f"FAILED (exit {proc.returncode})"
                elif is_completed(json_path):
                    status = "ok"
                else:
                    paused.append(rid)
                    status = "paused (checkpoint saved)"
                print(f"[{n_done}/{len(jobs)}] {rid}: {status} "
                      f"in {(time.time() - t_start) / 60:.1f} min | elapsed {(time.time() - t0) / 60:.1f} min",
                      flush=True)
    finally:
        # Ctrl-C (or a crash) stops the children cleanly so no orphan DataLoader workers remain.
        for _, proc, _, _, _, _ in running:
            if proc.poll() is None:
                proc.terminate()
        for _, proc, f, _, _, _ in running:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            f.close()

    print(f"done in {(time.time() - t0) / 60:.1f} min; {len(paused)} paused, {len(failed)} failed")
    for rid, log in failed:
        print(f"  FAILED {rid}: see {log}")


if __name__ == "__main__":
    main()
