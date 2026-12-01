"""Local stand-in for the AIPhysics eval contract (mirrors the Submission Guide sample)."""
from pathlib import Path


class ParameterSpec:
    def __init__(self, name: str, default: float | None = None, **kw) -> None:
        self.name, self.default = name, default


class OutputSpec:
    def __init__(self, point_fields=(), global_outputs=(), **kw) -> None:
        self.point_fields, self.global_outputs = list(point_fields), list(global_outputs)


class CustomInferenceResult:
    def __init__(self, mesh, global_outputs=None, **kw) -> None:
        self.mesh, self.global_outputs = mesh, dict(global_outputs or {})


class AIPhysicsModel:
    requires_mesh = False

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
