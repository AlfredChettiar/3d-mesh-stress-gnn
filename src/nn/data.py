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


SPLITS = Path("data/splits.json")


def geometry_key(x: np.ndarray, l_ref: float) -> str:
    """Identifies a mesh geometry from its scaled coordinates (same mesh in two packs -> same key)."""
    c = x[:, :3].astype(np.float64)
    return f"{len(x)}:{l_ref:.3f}:{np.abs(c).sum():.4f}:{(c ** 2).sum():.4f}"


def make_splits(val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 0) -> dict:
    """Mesh-grouped train / val / blind-test split over all six packs, saved to data/splits.json.

    Cases sharing a mesh (e.g. D1/D2/D4 differ only in load or thickness) always get the same role.
    Val and test groups are drawn from the interior of each pack's varied-parameter envelope.
    The blind test set is never used for training or model selection (only by predict.py).
    """
    groups: dict[str, list[tuple[str, str]]] = {}
    edge_groups: set[str] = set()
    for pk in PACK_DIRS:
        ss = load_samples(pk)
        keys = sorted(ss[0]["params"])
        P = np.array([[s["params"][k] for k in keys] for s in ss])
        var = np.ptp(P, axis=0) > 0
        edge = (np.isclose(P[:, var], P[:, var].min(0)) | np.isclose(P[:, var], P[:, var].max(0))).any(1)
        for s, e in zip(ss, edge):
            g = geometry_key(s["x"], s["l_ref"])
            groups.setdefault(g, []).append((pk, s["name"]))
            if e:
                edge_groups.add(g)
        del ss
    rng = np.random.default_rng(seed)
    interior = sorted(set(groups) - edge_groups)
    rng.shuffle(interior)
    n_test, n_val = round(test_frac * len(groups)), round(val_frac * len(groups))
    role = {g: "train" for g in groups}
    role.update({g: "test" for g in interior[:n_test]})
    role.update({g: "val" for g in interior[n_test:n_test + n_val]})
    cases = {pk: {} for pk in PACK_DIRS}
    for g, members in groups.items():
        for pk, name in members:
            cases[pk][name] = {"role": role[g], "geometry": g}
    out = {"seed": seed, "val_frac": val_frac, "test_frac": test_frac, "n_geometries": len(groups), "cases": cases}
    SPLITS.parent.mkdir(parents=True, exist_ok=True)
    SPLITS.write_text(json.dumps(out, indent=1))
    return out


def split_cases(samples: list[dict], pack: str) -> tuple[list[int], list[int]]:
    """(train, val) indices for a pack from data/splits.json; blind-test cases are excluded entirely."""
    roles = json.loads(SPLITS.read_text())["cases"][pack]
    tr = [i for i, s in enumerate(samples) if roles[s["name"]]["role"] == "train"]
    va = [i for i, s in enumerate(samples) if roles[s["name"]]["role"] == "val"]
    return tr, va


def blind_test_cases(role: str = "test") -> list[tuple[str, str, str]]:
    """(pack, case name, case folder) of every case with this role ('test' = blind; 'val' for calibration)."""
    cases = json.loads(SPLITS.read_text())["cases"]
    return [(pk, n, str(Path(pack_dir(pk)) / "cases" / n)) for pk, d in cases.items() for n, v in sorted(d.items())
            if v["role"] == role]
