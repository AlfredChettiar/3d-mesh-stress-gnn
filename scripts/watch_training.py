"""Live training monitor (read-only): plots loss, validation scores and learning rate of the active run.

Usage: python -m scripts.watch_training [--once] [--every 15]
Reads runs/<pack>/<model>/seed*/train.log (+ epochs.csv when present) and logs/campaign.log.
Saves runs/live.png on every refresh. Never touches the training process.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import matplotlib

EVAL_RE = re.compile(r"ep\s+(\d+) loss ([\d.]+) val overall ([\d.]+) global ([\d.]+) field ([\d.]+) \[(\d+)s\]")
HEAD_RE = re.compile(r"budget ([\d.]+) min")
REFRESH_S = 15


def runs() -> list[Path]:
    return sorted((p for p in Path("runs").glob("d?/*/seed*/train.log") if "smoke" not in str(p)),
                  key=lambda p: p.stat().st_mtime)


def parse(log: Path) -> dict:
    txt = log.read_text(encoding="utf-8", errors="ignore")
    ev = [tuple(float(v) for v in m.groups()) for m in EVAL_RE.finditer(txt)]
    b = HEAD_RE.search(txt)
    ep_csv = log.with_name("epochs.csv")
    epochs = []
    if ep_csv.exists():
        with open(ep_csv, newline="") as f:
            epochs = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return {"name": f"{log.parts[-4]} {log.parts[-3]}", "evals": ev, "epochs": epochs,
            "budget_s": float(b.group(1)) * 60 if b and b.group(1) != "-" else 0.0,
            "done": "DONE" in txt, "last": txt.strip().splitlines()[-1] if txt.strip() else ""}


def draw(fig, plt) -> None:
    fig.clf()
    rs = runs()
    if not rs:
        fig.text(0.5, 0.5, "waiting for the first run ...", ha="center")
        return
    cur = parse(rs[-1])
    ax1, ax2, ax3 = fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2), fig.add_subplot(2, 2, 3)
    axt = fig.add_subplot(2, 2, 4)
    axt.axis("off")
    if cur["epochs"]:
        t = [e["elapsed_s"] / 60 for e in cur["epochs"]]
        ax1.plot(t, [e["train_loss"] for e in cur["epochs"]], lw=1, color="#4C78A8", label="train loss (per epoch)")
        ax3.plot(t, [e["lr"] for e in cur["epochs"]], color="#54A24B")
    if cur["evals"]:
        te = [e[5] / 60 for e in cur["evals"]]
        ax1.plot(te, [e[1] for e in cur["evals"]], "o-", ms=3, color="#F58518", label="train loss (at eval)")
        for k, (lab, col) in enumerate((("overall", "#E45756"), ("global (peak/Kt)", "#72B7B2"), ("field R²", "#B279A2"))):
            ax2.plot(te, [e[2 + k] for e in cur["evals"]], "o-", ms=3, color=col, label=lab)
    ax1.set(yscale="log", xlabel="elapsed (min)", ylabel="weighted MSE (scaled)", title="Training loss")
    ax1.legend(fontsize=8)
    ax2.set(xlabel="elapsed (min)", ylabel="score (1 = perfect)", ylim=(0, 1.02), title="Validation (held-out cases)")
    ax2.legend(fontsize=8, loc="lower right")
    ax3.set(xlabel="elapsed (min)", ylabel="learning rate", title="Learning rate (warm-up + cosine)")
    if not cur["epochs"]:
        ax3.text(0.5, 0.5, "per-epoch log starts with the next run", ha="center", transform=ax3.transAxes)
    best = max(cur["evals"], key=lambda e: (e[2], -e[1])) if cur["evals"] else None
    el = cur["evals"][-1][5] if cur["evals"] else 0
    lines = [f"ACTIVE RUN: {cur['name']}{'  (finished)' if cur['done'] else ''}",
             f"epoch {int(cur['evals'][-1][0]) if cur['evals'] else 0}, elapsed {el / 60:.1f} / "
             f"{cur['budget_s'] / 60:.0f} min budget",
             f"best val overall {best[2]:.4f} at epoch {int(best[0])}" if best else "no validation yet",
             f"last: {cur['last'][:70]}", "", "FINISHED RUNS (val overall / field):"]
    for p in rs[:-1]:
        r = parse(p)
        if r["evals"]:
            b = max(r["evals"], key=lambda e: (e[2], -e[1]))
            lines.append(f"  {r['name']:16s} {b[2]:.4f} / {b[4]:.4f}")
    camp = Path("logs/campaign.log")
    if camp.exists():
        lines += ["", "CAMPAIGN:"] + ["  " + s for s in camp.read_text(encoding="utf-8-sig", errors="ignore").splitlines()[-4:]]
    axt.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
    fig.suptitle(f"Live training monitor — {time.strftime('%H:%M:%S')}", fontsize=11)
    fig.tight_layout()
    fig.savefig("runs/live.png", dpi=90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="draw once to runs/live.png and exit")
    ap.add_argument("--every", type=float, default=REFRESH_S)
    a = ap.parse_args()
    if a.once:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 7.5))
    while True:
        try:
            draw(fig, plt)
        except Exception as e:  # a half-written log line should never kill the monitor
            print("refresh skipped:", e)
        if a.once:
            break
        plt.pause(a.every)
        if not plt.fignum_exists(fig.number):
            break


if __name__ == "__main__":
    main()
