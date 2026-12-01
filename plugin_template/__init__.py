"""AIPhysics.org BYOM plugin: physics-anchored POD-GP surrogate for NAFEMS plate-with-hole.

Inference uses numpy only. Inputs mm / N, outputs MPa.
"""
from pathlib import Path

import numpy as np
from aiphysics_eval.byom_contract import (
    AIPhysicsModel,
    CustomInferenceResult,
    OutputSpec,
    ParameterSpec,
)

from .pwh_rt.model import PlateSurrogate
from .pwh_rt.physics import DEFAULT_PARAMS

GLOBAL_OUTPUTS = __GLOBAL_OUTPUTS__


class PlateWithHolePODGP(AIPhysicsModel):
    requires_mesh = True

    def __init__(self, artifacts_dir: Path) -> None:
        super().__init__(artifacts_dir)
        base = Path(getattr(self, "artifacts_dir", artifacts_dir))
        for cand in (base / "model" / "model.npz", base / "plugin" / "model" / "model.npz",
                     Path(__file__).resolve().parent / "model" / "model.npz"):
            if cand.exists():
                self._model = PlateSurrogate.load(cand)
                break
        else:
            raise FileNotFoundError(f"model.npz not found under {base}")

    def describe_parameters(self) -> list[ParameterSpec]:
        return [ParameterSpec(name=k, default=float(v)) for k, v in DEFAULT_PARAMS.items()]

    def describe_outputs(self) -> OutputSpec:
        return OutputSpec(point_fields=["S_Principal_Max"], global_outputs=list(GLOBAL_OUTPUTS))

    def run_inference(self, mesh, parameters: dict[str, float]) -> CustomInferenceResult:
        points = np.asarray(mesh.points, dtype=np.float64)
        pred = self._model.predict(points, dict(parameters or {}))
        mesh["S_Principal_Max_pred"] = np.asarray(pred.s1, dtype=np.float64)
        values = {"peak_S1_MPa": float(pred.peak), "Ktn_measured": float(pred.ktn)}
        return CustomInferenceResult(mesh=mesh, global_outputs={k: values[k] for k in GLOBAL_OUTPUTS})
