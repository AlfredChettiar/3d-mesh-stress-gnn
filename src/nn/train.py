"""Train and validate a mesh surrogate (Transolver or MeshGraphNet) on one NAFEMS pack, CPU-friendly.

Usage:
  python -m src.nn.train --pack d1 --model transolver
  python -m src.nn.train --pack d1 --model mgn --epochs 150
  python -m src.nn.train --pack d1 --model transolver --smoke      # 1-minute pipeline check
Outputs: runs/<pack>/<model>/seed<k>/{model.pt, metrics.json, history.csv}
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.metrics import aggregate, case_metrics
from src.nn.data import KTN_PACKS, load_samples, split_cases
from src.nn.models import build_model, n_params
from src.physics import sigma_nom

ROOT = Path(__file__).resolve().parents[2]


def code_version() -> str:
    """Git commit of the code (VERSION file in deployed bundles, else `git rev-parse`)."""
    v = ROOT / "VERSION"
    if v.exists():
        return v.read_text().split()[0]
    try:
        import subprocess
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return (h + ("-dirty" if dirty else "")) or "unknown"
    except OSError:
        return "unknown"


@dataclass
class TrainConfig:
    """Training settings; model_kw are passed to the model constructor."""
    pack: str
    model: str
    epochs: int = 400
    seed: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    subsample: int = 16000          # Transolver: nodes per training step (inference uses all nodes)
    peak_weight: float = 4.0        # extra loss weight on each sample's top-5 % stress nodes
    eval_every: int = 10
    patience: int = 80              # epochs without validation improvement before stopping
    val_frac: float = 0.2
    threads: int = 0
    max_minutes: float = 0.0        # wall-clock training budget (0 = epochs/patience only)
    device: str = "cpu"
    amp: bool = False               # fp16 mixed precision (CUDA only)
    model_kw: dict = field(default_factory=dict)


def to_torch(s: dict, mean: float, std: float, device: str = "cpu") -> dict:
    y = s["s1"] / s["sigma_ref"]
    return {"x": torch.from_numpy(s["x"]).to(device), "e": torch.from_numpy(s["edges"]).to(device),
            "ea": torch.from_numpy(s["edge_attr"]).to(device),
            "y": torch.from_numpy(((y - mean) / std).astype(np.float32)).to(device)}


@torch.no_grad()
def predict_s1(model: torch.nn.Module, t: dict, sigma_ref: float, mean: float, std: float) -> np.ndarray:
    """Full-mesh prediction of max principal stress in MPa."""
    model.eval()
    out = model(t["x"], t["e"], t["ea"])[:, 0].double().cpu().numpy()
    return (out * std + mean) * sigma_ref


def evaluate(model, samples, tens, idx, mean, std) -> tuple[dict, list[dict]]:
    """Site metrics per validation case; with several packs, 'overall' etc. are the mean of per-pack scores."""
    rows = []
    for i in idx:
        s = samples[i]
        p = predict_s1(model, tens[i], s["sigma_ref"], mean, std)
        peak = float(p.max())
        has_ktn = s["pack"] in KTN_PACKS
        ktn = peak / sigma_nom(s["params"]) if has_ktn else None
        r = case_metrics(p, s["s1"].astype(np.float64), peak, s["peak"], ktn, s["ktn"] if has_ktn else None)
        rows.append({"pack": s["pack"], "case": s["name"], **r})
    packs = sorted({r["pack"] for r in rows})
    per = {pk: aggregate([r for r in rows if r["pack"] == pk]) for pk in packs}
    agg = {k: float(np.mean([per[pk][k] for pk in packs])) for k in per[packs[0]]}
    agg["per_pack"] = per
    return agg, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="d1..d6, a comma list (d1,d2) or 'all' for one joint model")
    ap.add_argument("--model", required=True, choices=["transolver", "mgn"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--subsample", type=int)
    ap.add_argument("--patience", type=int, help="epochs without validation improvement before stopping")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="wall-clock budget; same for every model")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision on CUDA")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--model-kw", default="{}", help='JSON, e.g. {"width": 128, "layers": 6}')
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    cfg = TrainConfig(pack=a.pack, model=a.model, seed=a.seed, threads=a.threads, max_minutes=a.max_minutes,
                      device=dev, amp=(dev == "cuda" and not a.no_amp), model_kw=json.loads(a.model_kw))
    if a.model == "mgn":
        cfg.epochs, cfg.eval_every, cfg.patience = 150, 5, 40
    for k in ("epochs", "lr", "subsample", "patience"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    if a.smoke:
        cfg.epochs, cfg.eval_every, cfg.subsample = 2, 1, 2000
        cfg.model_kw = {**({"width": 32, "layers": 2, "slices": 8, "heads": 4} if a.model == "transolver"
                           else {"width": 16, "steps": 2}), **cfg.model_kw}
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads or os.cpu_count() or 1)
    rng = np.random.default_rng(cfg.seed)
    packs = [f"d{i}" for i in range(1, 7)] if cfg.pack == "all" else cfg.pack.split(",")
    version = code_version()
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{version}_seed{cfg.seed}"   # unique: runs are never overwritten
    out = Path(a.out_root) / cfg.pack.replace(",", "+") / (cfg.model + ("_smoke" if a.smoke else "")) / run_id
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "w", encoding="utf-8")
    (out / "epochs.csv").write_text("epoch,train_loss,lr,elapsed_s\n", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    samples, tr, va = [], [], []
    for pk in packs:                                         # split fixed per pack, shared by all models
        ss = [{**s, "pack": pk} for s in load_samples(pk)]
        t_, v_ = split_cases(ss, pk)                        # blind-test meshes never enter training

        tr += [len(samples) + i for i in t_]
        va += [len(samples) + i for i in v_]
        samples += ss
    if a.smoke:
        tr = tr[:3]
    ys = np.concatenate([samples[i]["s1"] / samples[i]["sigma_ref"] for i in tr])
    mean, std = float(ys.mean()), float(ys.std())
    tens = [to_torch(s, mean, std, cfg.device) for s in samples]
    model = build_model(cfg.model, samples[0]["x"].shape[1], **cfg.model_kw).to(cfg.device)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    budget = cfg.max_minutes * 60.0

    def set_lr(frac: float) -> None:
        """3 % linear warm-up, then cosine decay over the epoch or time budget (whichever is tighter)."""
        f = min(max(frac, 0.0), 1.0)
        lr = cfg.lr * (f / 0.03 if f < 0.03 else 0.5 * (1 + math.cos(math.pi * (f - 0.03) / 0.97)))
        for g in opt.param_groups:
            g["lr"] = max(lr, 1e-6)

    log(f"{cfg.model} on {cfg.pack}: {n_params(model):,} params, train {len(tr)} / val {len(va)} cases, "
        f"run {run_id}, threads {torch.get_num_threads()}, budget {cfg.max_minutes or '-'} min, torch {torch.__version__}, "
        f"device {cfg.device}{' (' + torch.cuda.get_device_name(0) + ', fp16 amp)' if cfg.amp else ''}")

    best, best_ep, hist, t0 = (-1.0, -float("inf")), 0, [], time.time()
    last_eval, steps, stop, skipped = t0, 0, False, 0
    for ep in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for i in rng.permutation(tr):
            steps += 1
            set_lr(max(steps / (cfg.epochs * len(tr)), (time.time() - t0) / budget if budget else 0.0))
            t = tens[i]
            y = t["y"]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cfg.amp):
                if cfg.model == "transolver" and len(y) > cfg.subsample:
                    top = torch.topk(y, max(1, len(y) // 50)).indices.cpu().numpy()
                    idx = np.unique(np.concatenate([top, rng.choice(len(y), cfg.subsample - len(top), replace=False)]))
                    idx_t = torch.from_numpy(idx).to(cfg.device)
                    pred, y = model(t["x"][idx_t])[:, 0], y[idx_t]
                else:
                    pred = model(t["x"], t["e"], t["ea"])[:, 0]
            pred = pred.float()
            w = 1.0 + cfg.peak_weight * (y >= torch.quantile(y, 0.95)).float()
            loss = (w * (pred - y) ** 2).mean()
            if not torch.isfinite(loss):          # never let a bad step poison the weights
                skipped += 1
                continue
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        out_of_time = budget > 0 and time.time() - t0 >= budget
        with open(out / "epochs.csv", "a", encoding="utf-8") as ef:
            ef.write(f"{ep},{np.mean(losses):.6f},{opt.param_groups[0]['lr']:.3e},{time.time() - t0:.1f}\n")
        if ep % cfg.eval_every == 0 or ep == cfg.epochs or out_of_time or time.time() - last_eval > 300:
            last_eval = time.time()
            agg, _ = evaluate(model, samples, tens, va, mean, std)
            if not np.isfinite(agg["rmse"]):              # weights went bad: restore best and halve LR
                ck = torch.load(out / "model.pt", weights_only=False, map_location=cfg.device)
                model.load_state_dict(ck["state"])
                cfg.lr *= 0.5
                log(f"ep {ep:4d} non-finite validation: restored best checkpoint, lr -> {cfg.lr:.1e}")
                agg = {"overall": -1.0, "global": 0.0, "field": 0.0, "rmse": float("inf"), "per_pack": {}}
            hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), **{k: agg[k] for k in ("overall", "global", "field")},
                         "elapsed_s": time.time() - t0})
            flag = ""
            key = (agg["overall"], -agg["rmse"])     # R² is clamped at 0 early on: break ties on RMSE
            if key > best:
                best, best_ep, flag = key, ep, " *"
                torch.save({"state": model.state_dict(), "config": asdict(cfg), "mean": mean, "std": std,
                            "in_dim": samples[0]["x"].shape[1]}, out / "model.pt")
            log(f"ep {ep:4d} loss {np.mean(losses):.4f} val overall {agg['overall']:.4f} "
                f"global {agg['global']:.4f} field {agg['field']:.4f} [{time.time() - t0:.0f}s]{flag}"
                + (f" (skipped {skipped} non-finite steps)" if skipped else ""))
            if len(packs) > 1:
                log("        per pack overall: " + "  ".join(f"{k} {v['overall']:.3f}" for k, v in agg["per_pack"].items()))
            if ep - best_ep >= cfg.patience:
                log(f"early stop at epoch {ep} (best {best_ep})")
                stop = True
        if stop or out_of_time:
            if out_of_time:
                log(f"time budget reached at epoch {ep}")
            break
    train_time = time.time() - t0
    ck = torch.load(out / "model.pt", weights_only=False, map_location=cfg.device)
    model.load_state_dict(ck["state"])
    t1 = time.time()
    agg, rows = evaluate(model, samples, tens, va, mean, std)
    infer = (time.time() - t1) / max(1, len(va))
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    (out / "metrics.json").write_text(json.dumps({
        "run_id": run_id, "code_version": version, "config": asdict(cfg), "n_params": n_params(model), "train_cases": [samples[i]["name"] for i in tr],
        "val_cases": [samples[i]["name"] for i in va], "best_epoch": best_ep, "train_time_s": train_time,
        "inference_time_s_per_case": infer, "skipped_nonfinite_steps": skipped, "threads": torch.get_num_threads(), "val": agg, "val_cases_metrics": rows,
        "torch": torch.__version__}, indent=2))
    log(f"DONE {cfg.model} {cfg.pack}: val overall {agg['overall']:.4f} global {agg['global']:.4f} "
          f"field {agg['field']:.4f} | best epoch {best_ep} | train {train_time / 60:.1f} min | "
        f"inference {infer:.2f} s/case")
    logf.close()


if __name__ == "__main__":
    main()
