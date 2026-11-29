# AIPhysics BYOM contract (read from /docs/submission-guide on 2026-11-29)

Layout: `submission.json`, `plugin/__init__.py`, `plugin/model/...`, `requirements.txt` (optional, pip deps the plugin imports).

```python
from aiphysics_eval.byom_contract import AIPhysicsModel, CustomInferenceResult, OutputSpec, ParameterSpec

class MyPlateModel(AIPhysicsModel):
    requires_mesh = True
    def __init__(self, artifacts_dir: Path) -> None:
        super().__init__(artifacts_dir)          # load from self.artifacts_dir / "model" / ...
    def describe_parameters(self) -> list[ParameterSpec]:
        return [ParameterSpec(name="d_mm", default=10.0)]
    def describe_outputs(self) -> OutputSpec:
        return OutputSpec(point_fields=["S_Principal_Max"], global_outputs=["peak_S1_MPa"])
    def run_inference(self, mesh, parameters: dict[str, float]) -> CustomInferenceResult:
        mesh["S_Principal_Max_pred"] = np.asarray(nodal_s1, dtype=np.float64)   # len = mesh.n_points
        return CustomInferenceResult(mesh=mesh, global_outputs={"peak_S1_MPa": float(peak)})
```

Notes
- `point_fields` lists the field name WITHOUT `_pred`; the array is written as `NAME_pred`.
- `Ktn_measured` global output: D1–D4 only.
- submission.json example keys: schemaVersion 1, benchmarkId "nafems-d1", modelType "byom", pluginDir "plugin", displayName, architecture, architectureSummary, trainingTimeSeconds, trainingHardwareSummary, trainingHardwareDetails, hyperparameters.
- Wizard sets: model name, organization, architecture, license, summary, links (wizard wins over submission.json).
- Mesh object type is not documented; use only `mesh.points`, `mesh.n_points`, `mesh[...] = ...` (pyvista-compatible).
