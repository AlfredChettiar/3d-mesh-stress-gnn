"""Per-pack caches of general mesh features (numpy only) and the shared, seeded validation split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.dataset import load_pack
from src.meshdata import build_features, from_nafems_case

PACK_DIRS = {f"d{i}": [f"train/nafems-d{i}-train-v1/plate-with-hole-nafems-d{i}-train-v1",
                       f"train/plate-with-hole-nafems-d{i}-train-v1"] for i in range(1, 7)}
KTN_PACKS = {"d1", "d2", "d3", "d4"}


def pack_dir(pack: str) -> str:
    return next((d for d in PACK_DIRS[pack] if Path(d).exists()), PACK_DIRS[pack][-1])


def build_pack_cache(pack: str) -> Path:
    """Read every case of a pack, build general features, save data/<pack>/nn_cache.npz."""
    out = Path("data") / pack / "nn_cache.npz"
    if out.exists():
        return out
    cases = load_pack(pack_dir(pack), cache=f"data/{pack}/cache.npz")
    arrays, meta = {}, []
    for i, c in enumerate(cases):
        s = from_nafems_case(c)
        f = build_features(s)
        arrays.update({f"{i}_x": f.x, f"{i}_e": f.edges, f"{i}_ea": f.edge_attr,
                       f"{i}_s1": c.s1.astype(np.float32)})
        meta.append({"name": c.name, "sigma_ref": f.sigma_ref, "l_ref": f.l_ref, "params": c.params,
                     "peak": c.peak, "ktn": c.ktn, "n": int(len(c.points))})
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=json.dumps(meta), **arrays)
    return out


def load_samples(pack: str) -> list[dict]:
    """List of dicts: x (N,F), edges (E,2), edge_attr (E,4), s1 (N,) MPa, sigma_ref, name, params, ..."""
    z = np.load(build_pack_cache(pack), allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return [{**m, "x": z[f"{i}_x"], "edges": z[f"{i}_e"], "edge_attr": z[f"{i}_ea"], "s1": z[f"{i}_s1"]}
            for i, m in enumerate(meta)]


def split_cases(samples: list[dict], val_frac: float = 0.2, seed: int = 0) -> tuple[list[int], list[int]]:
    """Seeded split; validation cases are drawn from the interior of the varied-parameter envelope."""
    keys = sorted(samples[0]["params"])
    P = np.array([[s["params"][k] for k in keys] for s in samples])
    varied = np.ptp(P, axis=0) > 0
    edge = (np.isclose(P[:, varied], P[:, varied].min(0)) | np.isclose(P[:, varied], P[:, varied].max(0))).any(1)
    interior = np.flatnonzero(~edge)
    n_val = max(1, int(round(val_frac * len(samples))))
    val = sorted(np.random.default_rng(seed).choice(interior, size=min(n_val, len(interior)), replace=False).tolist())
    return [i for i in range(len(samples)) if i not in val], val
