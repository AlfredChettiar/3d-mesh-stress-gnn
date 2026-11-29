# Plate-with-Hole Stress-Field Surrogate — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train, validate and submit a stress-field surrogate for the six AIPhysics.org NAFEMS plate-with-hole packs (D1→D6, one at a time), ship a `predict.py` that gives S1 contours + calibrated uncertainty + a trust grade for any new plate mesh, export results for HyperView (.fem + .hwascii → .h3d), and publish a portfolio page.

**Architecture:** *Physics-anchored POD–Gaussian-Process surrogate.* Every mesh is mapped into a fixed reference domain (hole-edge→plate-edge "star map"), the stress field is non-dimensionalised by the net-section nominal stress, compressed with POD, and the POD coefficients and the stress-concentration factor are regressed with Gaussian processes on dimensionless geometry features (Kt residual on the Heywood formula). Inference is numpy-only and maps the prediction back onto the holdout nodes.

**Tech Stack:** Python 3, numpy, scipy, scikit-learn, matplotlib (training/report); numpy only (submission plugin + `predict.py` runtime). No torch/VTK needed — VTU is read with a small numpy+zlib reader.

**Spec:** this document's "Design" section (no separate spec; requirements come from the user's request and the AIPhysics docs cited inline).

## Facts verified on 2026-11-29 (drive the design)

- Data (local): `train/nafems-dN-train-v1.tar.gz`, D1 extracted: 19 train cases, ~53.5k nodes each, VTU is base64 + zlib (`header_type="UInt32"`), fields include `S_Principal_Max`; params per case in `case_data.yml` and `training.csv` (`F_N, Ktn_measured, L_mm, W_mm, d_mm, offset_w_mm, offset_z_mm, peak_S1_MPa, t_mm`). Plate lies in plane x=0, width along y (±W/2), length along z (±L/2).
- Check: case0 d=30 → σ_nom = F/((W−d)t) = 1e5/(270·5) = 74.07 MPa; 196.30/74.07 = 2.650 = `Ktn_measured`. So **Ktn is net-section Kt** and peak = Ktn·σ_nom.
- Pack sizes: D1 22 cases (19 train), D2 25, D3 22, D4 22, D5 21, D6 96 (LHS, all 7 params). D6 tar = 1.28 GB.
- Scoring: per-case accuracy = max(0, 1−|pred−true|/|true|) on `peak_S1_MPa` (+ `Ktn_measured` for D1–D4) → "Global"; nodal R² clamped at 0, mean over cases → "Field"; **Overall = √(Global·Field)**. Leaderboard best: D1 0.989 (Two-Stream Transformer, ~17 min GPU), D6 0.982 (MeshGraphNet, ~9.7 h GPU).
- Submission (BYOM): one `.zip`/`.tar.gz` ≤ 1 GB; root `submission.json` (`schemaVersion`, `modelType:"byom"`, `pluginDir:"plugin"`, `architecture` required), `plugin/__init__.py` with exactly one `AIPhysicsModel` subclass from `aiphysics_eval.byom_contract`, `requires_mesh = True`, `describe_parameters()`, `describe_outputs()`, `run_inference(mesh, parameters) -> CustomInferenceResult(mesh=..., global_outputs={...})`, nodal output `mesh["S_Principal_Max_pred"]` of length n_points in mesh order. Rejected: duplicate model, wrong `benchmarkId` (`nafems-d1`…`nafems-d6`), training data/logs/plots/ground truth inside the archive. Attempt limits/rate limits are **not documented** → treat every upload as precious.
- Compute: cloud container has numpy/scipy/sklearn/matplotlib (no torch, no internet for pip); the device VM has numpy only, 3 GB RAM, no GitHub access. → Train in the container; extract/prepare data on the device VM; the user (or Claude via the built-in browser, with approval) uploads and pushes.

## Design — why this model

| Option | Fit for 19–96 cases, ~50k-node meshes | Verdict |
|---|---|---|
| MeshGraphNet / GNN | Leader on D6 but ~10 GPU-hours; data-hungry; no CUDA on the user's laptop; uncertainty needs ensembles | Rejected for v1 (upgrade path) |
| Transformer (TST) | D1 leader 0.989; same compute/uncertainty issues | Rejected for v1 |
| Analytic (Kirsch + Heywood) | Zero data, exact-ish peak, wrong far-field & finite-width/offset effects | Kept as **baseline B0** and as the Kt prior |
| Nearest-case / RBF interpolation | Cheap, no uncertainty, jumps between cases | Baselines **B1/B2** |
| **POD + GP, physics-anchored (chosen)** | Linear elasticity ⇒ the normalised field lives on a low-dim manifold; GP is the best small-data regressor and gives calibrated variance natively; trains in seconds on CPU; interpretable modes | **Chosen** |

Physics reductions that make it data-efficient (each verified by LOOCV, not assumed): (1) linear, in-plane membrane shell ⇒ S1 ∝ F/t exactly, so D2 (thickness) and D4 (load) collapse to D1 after dividing by σ_nom; (2) geometric similarity ⇒ only d/W, L/W, offset_w/W, offset_z/L matter; D6's 7 inputs become 4 features. (3) Kt learned as a residual on Heywood `Ktn = 2 + (1 − d/W)^3`.

Uncertainty / trust: GP posterior std on each POD coefficient → per-node std (Σφ²σ²) + POD truncation error; scale factor calibrated on LOOCV so the 95 % band has ~95 % empirical coverage; envelope check (inputs inside training range, distance to nearest training case) → trust grade **High / Medium / Low**.

## Global Constraints

- Submission runtime imports **numpy only**; `requirements.txt` contains exactly `numpy`.
- Archive contents: `submission.json`, `requirements.txt`, `plugin/__init__.py`, `plugin/pwh_rt/*.py`, `plugin/model/model.npz` — nothing else. Target size < 20 MB.
- Output names exactly: nodal `S_Principal_Max_pred` (float64, len = mesh.n_points); globals `peak_S1_MPa` (all packs) and `Ktn_measured` (D1–D4 only).
- Parameter names exactly: `d_mm, t_mm, L_mm, W_mm, offset_w_mm, offset_z_mm, F_N`.
- `benchmarkId` = `nafems-d1` … `nafems-d6`; one submission per dataset; never upload before the contract check and the LOOCV gate pass.
- Submission gate: LOOCV Overall ≥ 0.97 (aspiration ≥ 0.985) and no NaN/inf anywhere.
- Repo excludes `train/`, `data/`, `resume/`, `submissions/`, large prediction dumps (`.gitignore`).
- Never read raw VTU/large arrays into the chat context; scripts print compact summaries only.

## Review Focus

1. Holdout mesh is the triangulated `.vtp`-style mesh or has a different point order than training → plugin uses only `mesh.points`, output length = n_points (test in Task 7).
2. Mesh translated/rotated or in another plane → frame found by PCA + bounds, same (s, θ) (test in Task 2).
3. `parameters` dict has ints, missing or extra keys → cast to float, defaults from `describe_parameters()` (test in Task 4).
4. Inputs outside the training envelope → finite output, trust grade "Low" in `predict.py` (tests in Tasks 4 and 10).
5. Nodes on/inside the hole boundary or at plate corners (s < 0 or s > 1 numerically) → clamp to [0, 1], no NaN (test in Task 2).

---

## File Structure (repo `3d-mesh-stress-gnn`)

```
pwh/io_vtu.py        VTU read/write (numpy+zlib+base64), read_case()
pwh/physics.py       sigma_nom, heywood_ktn, features()
pwh/geometry.py      PlateFrame, fit_frame, to_reference, detect_params, REF grid
pwh/gp_numpy.py      export_gp (sklearn→arrays), gp_predict (numpy only)
pwh/model.py         PlateSurrogate fit/predict/save/load, Prediction
pwh/metrics.py       case_metrics, aggregate (site formulas)
pwh/trust.py         envelope check + trust grade
scripts/prepare_data.py   case dirs → data/dN/*.npz   (numpy only; runs on device VM)
scripts/train_eval.py     LOOCV + baselines + final fit → results/dN/
scripts/make_report.py    figures → results/dN/figs/
scripts/package_submission.py  → submissions/nafems-dN.zip + contract check
tests/fake_contract/aiphysics_eval/byom_contract.py   mock of the eval contract
tests/contract_check.py   unpacks archive, runs plugin in clean `python -I` subprocess
export/hyperworks.py      write_fem, write_hwascii, to_h3d (hvtrans)
predict.py                CLI for new meshes
results/scoreboard.json   LOOCV vs leaderboard score per dataset
docs/portfolio/           page source copied into AlfredChettiar.github.io
```

## Tasks

### Task 0: Pre-flight (no code)

- [ ] Read the Submission Guide sample plugin and the Architectures list with the built-in browser (`get_page_text` on `/docs/submission-guide` and `/architectures`); record exact import line, `ParameterSpec`/`OutputSpec` signatures and the accepted architecture string in `docs/submission_contract.md`. If the sample differs from "Facts verified", the sample wins — update Task 7.
- [ ] Ask for delete permission on the project folder once (git needs it for lock files); `git init` / add remote `AlfredChettiar/3d-mesh-stress-gnn`; write `.gitignore` per Global Constraints.
- [ ] Commit: `chore: repo scaffold and submission contract notes`.

### Task 1: VTU I/O and case loading

**Files:** Create `pwh/io_vtu.py`; Test `tests/test_io.py`
**Produces:** `read_vtu(path) -> dict(points=(N,3) f8, conn, offsets, types, point_data={name: ndarray})`; `write_vtu(path, points, conn, offsets, types, point_data)`; `Case` dataclass (`name, points, conn, offsets, types, s1 (N,), params: dict[str,float], peak: float, ktn: float|None`); `read_case(case_dir) -> Case`.

- [ ] Tests: `read_case(case0_Train11)` → 53516 points, `s1.max()` ≈ 196.30075 (rel 1e-6), `params["d_mm"] == 30.0`, `ktn == 2.65006`; `write_vtu`→`read_vtu` round-trip equal arrays.
- [ ] Implement: parse XML with `xml.etree`; binary arrays = base64 → UInt32 block header (nblocks, blocksize, lastsize, compressed sizes) → zlib per block; support `format="ascii"` too. Params from `case_data.yml` via a 10-line `key: value` parser (no PyYAML at runtime).
- [ ] Run tests → PASS. Commit `feat: numpy VTU reader/writer`.

### Task 2: Physics + reference-domain geometry

**Files:** Create `pwh/physics.py`, `pwh/geometry.py`; Test `tests/test_geometry.py`
**Produces:** `sigma_nom(p) -> float`; `heywood_ktn(d, W) -> float`; `features(p, keys) -> ndarray` with keys from {`d/W`,`L/W`,`ow/W`,`oz/L`,`t/W`}; `PlateFrame(origin, e_u, e_v, W, L, uc, vc, R)`; `fit_frame(points, params) -> PlateFrame`; `to_reference(points, frame) -> (s, theta)`; `detect_params(points) -> dict` (d, W, L, offsets); constants `REF_S = (np.arange(96)/95)**2`, `REF_THETA = np.linspace(-pi, pi, 360, endpoint=False)`.

- [ ] Tests: case0 `sigma_nom == 1e5/(270*5)`, `ktn/heywood` within 4 %; hole-edge nodes (r ≈ d/2) give s < 1e-3, corner nodes s ≈ 1; rotating + translating the points by a random rigid transform leaves (s, θ) unchanged to 1e-9 (RF2); a point at the hole centre and one 1 µm outside the plate give s ∈ [0,1], finite (RF5); `detect_params(case0.points)` recovers d, W, L within 1 %.
- [ ] Implement: PCA normal → in-plane axes; e_v = longer extent (load direction), e_u = width; hole centre = plate centre + (offset_w, offset_z) **verified against geometry** (no node within 0.99R) — if the check fails, fall back to circle fit on the inner boundary (the D5 convention must be confirmed in Task 9). s = (r − R)/(R_out(θ) − R), R_out = ray–rectangle distance; clamp.
- [ ] Run → PASS. Commit `feat: physics normalisation and star-map reference domain`.

### Task 3: numpy-only GP inference

**Files:** Create `pwh/gp_numpy.py`; Test `tests/test_gp.py`
**Produces:** `export_gp(gpr) -> dict[str, ndarray]`; `gp_predict(state, X) -> (mean, std)`. Kernel restricted to `ConstantKernel * RBF(length_scale=ARD) + WhiteKernel`, `normalize_y=True`.

- [ ] Test: random 1-D and 3-D data, 20 points; `gp_predict` matches `gpr.predict(X, return_std=True)` to 1e-8.
- [ ] Implement; run → PASS. Commit `feat: numpy GP predictor`.

### Task 4: PlateSurrogate

**Files:** Create `pwh/model.py`; Test `tests/test_model.py`
**Consumes:** Tasks 1–3. **Produces:** `Prediction(s1, s1_std, peak, peak_std, ktn, ktn_std)`; `PlateSurrogate(feature_keys, energy=0.9999, peak_match=False)`; `.fit(cases) -> self`; `.predict(points, params) -> Prediction`; `.save(path)`; `PlateSurrogate.load(path)`; attribute `envelope` (min/max per feature + training feature matrix).

- [ ] Tests: fit on D1's 19 cases, predict a training case → R² > 0.999; save/load round-trip predictions identical; `load`+`predict` succeed with `scipy` and `sklearn` blocked via `sys.modules[...] = None`; params given as ints, with `t_mm` missing and an extra key → same result as full floats (RF3); `d_mm = 1.5 × max train` → all finite (RF4).
- [ ] Implement: grid snapshots q = S1/σ_nom interpolated in (s, θ) with `scipy.interpolate.LinearNDInterpolator` (θ padded ±10° periodic); POD via SVD on centred snapshots, keep modes to `energy`; one GP per mode coefficient + one GP on `K/heywood − 1` (K = peak/σ_nom); inference = bilinear lookup on the reconstructed grid (numpy) → S1 = q·σ_nom; std = sqrt(Σφ_k²σ_k² + trunc_var)·calib (calib set by Task 5); `peak_match` rescales the field so max = predicted peak.
- [ ] Run → PASS. Commit `feat: physics-anchored POD-GP surrogate`.

### Task 5: Metrics, LOOCV, baselines

**Files:** Create `pwh/metrics.py`, `scripts/prepare_data.py`, `scripts/train_eval.py`; Test `tests/test_metrics.py`
**Produces:** `case_metrics(pred_s1, true_s1, pred_peak, true_peak, pred_ktn=None, true_ktn=None) -> dict(r2, mae, rmse, me, ae_in_peak, ae_at_peak, acc_peak, acc_ktn)`; `aggregate(rows) -> dict(global, field, overall)`; CLI `train_eval.py --dataset dN [--features ...] [--peak-match]` → `results/dN/{metrics.json, loocv_cases.csv, baselines.csv, calibration.json, model.npz}`.

- [ ] Tests: identical arrays → r2 = 1, acc = 1; pred = 2×true → acc 0 (floored), r2 clamped ≥ 0; aggregate of [(G=1,F=0.81)] → overall 0.9.
- [ ] Implement LOOCV over all train cases for: B0 analytic (Heywood peak, Kirsch field scaled), B1 nearest case, B2 POD+RBF, **Ours** (± `peak_match`, ± `t/W` feature). Calibrate std scale so 95 % coverage on LOOCV nodes ≥ 0.95. Print one compact table.
- [ ] Run D1 → record table; gate: Ours LOOCV Overall ≥ 0.97 and beats every baseline. If not: try more grid resolution (Ns 128), then Matern kernel; stop and report if still failing.
- [ ] Commit `feat: LOOCV evaluation with baselines (D1)`.

### Task 6: Report figures (delegate to a Sonnet subagent with this task text)

**Files:** Create `scripts/make_report.py` → `results/dN/figs/`
- [ ] Figures (PNG, 150 dpi, dataviz skill palette): `01_pod_energy.png` (cumulative energy vs modes); `02_parity_peak.png` + `03_parity_ktn.png` (LOOCV pred vs FEA, ±2 % band); `04_r2_per_case.png`; `05_baselines.png` (Overall/Global/Field bars per method); `06_contours_{best,median,worst}.png` (4 panels: FEA | prediction | |error| | 95 % half-width, shared colour bar, plate outline); `07_error_hist.png` (nodal error / σ_nom); `08_calibration.png` (expected vs observed coverage); `09_param_response.png` (D1: Ktn vs d/W with GP band, Heywood curve, train points); `10_timing.png` (train/infer seconds vs leaderboard).
- [ ] Verify by viewing a contact sheet (one image) — not each figure. Commit `feat: report figures`.

### Task 7: Plugin, packaging, contract check

**Files:** Create `plugin_template/__init__.py`, `scripts/package_submission.py`, `tests/fake_contract/aiphysics_eval/byom_contract.py`, `tests/contract_check.py`
**Consumes:** `PlateSurrogate.load/predict`; `docs/submission_contract.md` (Task 0).
- [ ] Mock contract mirrors the sample exactly (`AIPhysicsModel`, `CustomInferenceResult`, `OutputSpec`, `ParameterSpec`); mesh stub exposes `.points`, `.n_points`, `__setitem__/__getitem__` like pyvista.
- [ ] `contract_check.py <archive> <case_dir>` asserts: only allowed files; size < 20 MB; `submission.json` has required keys and `benchmarkId` matches; plugin runs under `python -I` with only numpy + mock on the path; output `S_Principal_Max_pred` float64, len == n_points, finite; globals keys exact per dataset; on a stub built from the triangulated `case_data.vtp` points (different count/order) output length still matches (RF1); prediction R² vs truth > 0.99 on a training case (sanity).
- [ ] `package_submission.py --dataset dN` copies numpy-only modules into `plugin/pwh_rt/`, writes `submission.json` (architecture string from Task 0, `architectureSummary`, `trainingTimeSeconds`, hardware "Cloud CPU · 2 vCPU · 7 GB", hyperparameters), zips, runs the check, prints SHA256.
- [ ] Commit `feat: BYOM plugin + offline contract check`.

### Task 8: Submit D1

- [ ] Show the user: archive name, size, SHA256, wizard fields (problem NAFEMS D1, model name `PA-PODGP-d1`, architecture, license MIT, repo link). Upload only after the user says yes (they upload, or Claude via built-in browser).
- [ ] Watch the track page; record scores in `results/scoreboard.json` (`loocv_overall`, `holdout_overall`, `global`, `field`, date). If the job errors: read the error, fix, re-run Task 7 check, then ask before re-uploading.
- [ ] Commit `docs: D1 holdout score`.

### Task 9: D2 → D6 loop (one dataset at a time, same scripts)

Per dataset: extract tar on device VM → `prepare_data.py` on VM (numpy only) → stage `data/dN/*.npz` → `train_eval.py` → gate → `make_report.py` → `package_submission.py` → Task 8 steps.

| Pack | Features (start) | Check specifically |
|---|---|---|
| D2 | d/W (+ t/W tested) | t truly scales out (feature importance ~0) |
| D3 | d/W, L/W | W from geometry, not hard-coded 300 |
| D4 | d/W | F scales out exactly |
| D5 | d/W, ow/W, oz/L | hole-centre convention vs geometry; no `Ktn_measured` output |
| D6 | d/W, L/W, ow/W, oz/L (+ t/W) | 96 cases; ARD length-scales; no `Ktn_measured` |

- [ ] One commit per dataset: `feat: dN model, LOOCV <score>, holdout <score>`.

### Task 10: `predict.py` — new mesh + trust report

**Files:** Create `pwh/trust.py`, `predict.py`; Test `tests/test_predict.py`
**Produces:** `trust_report(model, params) -> dict(in_envelope, nearest_case, nearest_dist, peak, peak_ci95, ktn, ktn_ci95, cv_peak_pct, cv_field_pct, loocv_expected_err_pct, grade)`; CLI `python predict.py --mesh FILE(.vtu|.vtp|.stl|.fem) --model results/dN/model.npz [--d_mm .. --t_mm .. --F_N ..] [--auto-geom] --out DIR`.
- [ ] Grade rules: High = in envelope and CI95 half-width ≤ 3 %; Medium ≤ 8 % or within 5 % of an envelope edge; Low otherwise (always Low outside the envelope).
- [ ] Tests: training case in → grade High, peak within 2 %; d 1.5× max → grade Low, finite (RF4); `--auto-geom` on an `.stl` recovers d/W/L within 1 %.
- [ ] Outputs: `prediction.vtu` (S1_pred, S1_std, S1_pct_uncert), `.fem` + `.hwascii` (Task 11), `trust_report.md/.json`. Commit `feat: predict CLI with trust report`.

### Task 11: HyperView export (delegate to a Sonnet subagent)

**Files:** Create `export/hyperworks.py`; Test `tests/test_export.py`
**Produces:** `write_fem(path, points, conn, offsets, types)` (GRID free-field, CTRIA3/CQUAD4/CTRIA6/CQUAD8 from VTK types 5/9/22/23, one PSHELL/MAT1 steel); `write_hwascii(path, node_ids, fields: dict[str, ndarray])` (HyperWorks ASCII nodal scalar results); `to_h3d(fem, hwascii, out_h3d, hvtrans_exe) -> bool`.
- [ ] Tests: `.fem` re-parsed → same node/element counts; `.hwascii` has one block per field with N values.
- [ ] Verification needs the user's HyperWorks: open `.fem` + `.hwascii` in HyperView, then run `hvtrans` to get `.h3d` (Claude can drive this with computer use if the user prefers). Commit `feat: HyperView export`.

### Task 12: Portfolio page (delegate to a Sonnet subagent; frontend-design skill)

- [ ] Get folder access to `C:\Users\alfre\Projects\AlfredChettiar.github.io`; match the site's existing style; add `projects/plate-with-hole/index.html` + compressed figures: problem, why POD-GP (design table above), physics reductions, results table per dataset (LOOCV vs holdout vs leaderboard best, train time), contours, calibration, trust-grade demo, HyperView screenshot, links to repo + AIPhysics run pages; link from the home page.
- [ ] Check the page in the built-in browser (desktop + mobile width). The user runs `git push` for both repos (the VM can't reach GitHub). Commit `feat: plate-with-hole portfolio page`.

### Task 13 (later, out of scope now): OptiStruct `.fem`/`.h3d` training

Reuse `export/hyperworks.py` parser for `.fem` meshes; get results from `.h3d` via `hvtrans` → ASCII/`.op2` and read with numpy; same `PlateSurrogate` pipeline. Planned separately.

## Execution cost plan (token budget)

- Opus (this session): Tasks 0–5, 7, 8 loop, 10 — correctness-critical.
- Sonnet subagents with task text only: Tasks 6, 11, 12 (mechanical, well specified).
- D2–D6 reuse the same scripts: only metrics tables enter the context.
- No extra plugins/hooks: they would add context without improving quality.
