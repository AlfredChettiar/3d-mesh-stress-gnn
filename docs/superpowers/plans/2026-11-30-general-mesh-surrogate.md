# General Mesh Stress Surrogate (Transolver + MeshGraphNet) — Plan v2

> Supersedes the model choice of `2026-11-29-plate-with-hole-surrogate.md` (POD-GP stays in the repo as an
> archived, geometry-specific experiment; it is not part of the comparison).
> Execution: native (Claude implements), Sonnet helpers for plots/page. Steps use `- [ ]`.

**Goal:** One mesh-agnostic surrogate that predicts nodal stress fields from any FE mesh (shell or solid,
any element type) plus loads/BCs/properties, validated on the six NAFEMS plate-with-hole packs and ready to
take OptiStruct `.fem` + results later (automotive concept-level "first cut" direction finding).

**Decisions (user, 2026-11-30):** models = Transolver and MeshGraphNet, best one selected by the same
validation; develop/test in the laptop workspace, full training on Windows (CPU, PyTorch); **no further
AIPhysics submissions** — compare only against published leaderboard numbers, clearly labelled.

## Architecture

```
reader (VTU now, OptiStruct .fem/.h3d later) ──► MeshSample ──► features ──► model ──► de-normalise ──► outputs
                                                (nodes, cells by type,      Transolver | MeshGraphNet      .vtu / .fem+.hwascii
                                                 BC/load flags, props)                                     trust report
```

**MeshSample (src/meshdata.py)** — solver-independent: `points (N,3) mm`, `cells {vtk_type: (M,k)}`,
`node_fields {name: (N,)}` (targets), `node_flags` (fixed, loaded), `props` (thickness mm, E MPa, nu,
load N), `meta`. Readers: `from_nafems_case()` now; `from_optistruct()` later (GRID/CTRIA3/CQUAD4/CHEXA/
CTETRA/PSHELL/MAT1/SPC/FORCE + results via `hvtrans`).

**Node features (general, no plate-specific parameters):**
- coordinates centred and scaled by the bounding-box diagonal (scale invariance);
- distance to the nearest free boundary (free edges for shells, free faces for solids), scaled the same way:
  gives every node global geometric context cheaply;
- BC flags: fixed / loaded node (NAFEMS: fixed at min-z edge, loaded at max-z edge — derived from
  the displacement field convention and checked; OptiStruct: from SPC/FORCE cards);
- thickness / reference length, and element-dimension flag (shell = 1, solid = 0).

**Target scaling (physics, general for linear statics):** predict `S1 / sigma_ref`, with
`sigma_ref = total load / (loaded boundary length x thickness)` (shells) or `/ loaded area` (solids).
Linear elasticity then makes load magnitude exact by construction; everything else is learnt.

**Models (src/nn/)** — pure PyTorch, no torch-geometric (simpler Windows install):
- `Transolver`: Physics-Attention (Wu et al., 2024): nodes softly assigned to M learnt slices, attention
  between slice tokens, de-sliced back; cost ~O(N·M). 6 layers, width 128, 8 heads, 32 slices (config).
  Trained on random node subsets (default 16k) per step; inference on the full mesh.
- `MeshGraphNet`: encode–process–decode on mesh edges (from element connectivity of any type), edge
  features = relative position + length, 10 message-passing steps, width 96, **plus a global mean-pool
  token per step** so information crosses the whole part (plain MGN needs too many hops on 50k-node meshes).

**Training (src/nn/train.py):** AdamW, cosine LR, weighted MSE on scaled stress (extra weight on the top
5 % stress nodes so the peak is learnt), early stopping on validation, fixed seeds, `runs/<pack>/<model>/`
with `config.json`, `metrics.json`, checkpoint. Peak S1 = max of the predicted field (no plate formula).

**Validation (identical for both models):** per pack a fixed, seeded split — ~20 % of training cases held
out, chosen inside the parameter envelope (like the site's holdout); same split for both models; metrics =
site formulas (field R² clamped, peak accuracy, MAE/RMSE/AE-in-peak, Overall = √(G·F)). Selection by
validation Overall, then a 3-seed deep ensemble of the winner → mean ± std, calibrated on validation.
Extra checks: extrapolation block split and a scrambled-label negative control on D1.

**Trust (predict.py):** ensemble spread (±%, 95 % band), out-of-distribution score (latent-space distance to
training samples + geometry/BC envelope), grade High / Medium / Low, as before.

## Global constraints
- Inputs mm / N / MPa at the boundaries; scaled internally. No NaN/Inf (asserted).
- Same split, metrics and budget per model; every run seeded and logged.
- Tests CPU-only and fast; `python -m tests.run` (no pytest needed) or `pytest -q`.
- Never read raw meshes into chat; scripts print summaries.
- Leaderboard numbers are holdout scores on hidden cases; ours are validation on held-out *training*
  cases — every comparison table says so.

## Tasks
1. `src/meshdata.py` + feature builder + tests (BC flags, boundary distance, scaling, linear load scaling).
2. `src/nn/transolver.py`, `src/nn/meshgraphnet.py` + shape/finite/permutation-equivariance/overfit tests.
3. `src/nn/train.py` CLI (`--pack d1 --model transolver|mgn`) + `scripts/evaluate_nn.py` (site metrics).
4. Windows: `setup_windows.bat` (venv + CPU torch), smoke run on D1, then full runs D1–D6 × 2 models.
5. Selection + 3-seed ensemble + calibration; comparison tables/figures (Sonnet helper).
6. `predict.py` (any mesh → field, ±%, trust grade; `.vtu`, `.fem` + `.hwascii` for HyperView, `.h3d` via hvtrans).
7. Portfolio page with honest comparison to published leaderboard runs.
8. (Later, out of scope) `from_optistruct()` reader and automotive components.

## Review focus
1. Meshes with mixed element types (quad8 + tri6) and duplicate nodes → edges/features still valid.
2. Very large meshes → Transolver chunked inference keeps memory bounded.
3. Load given in a different direction/axis → BC flags and scaling stay correct (not hard-coded z).
4. Pack with wide plates (L < W, D3) → no axis assumptions anywhere.
5. Unseen geometry far from training → finite output, trust grade "Low".
