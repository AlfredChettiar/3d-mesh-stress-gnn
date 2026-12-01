"""Model tests (skipped when PyTorch is not installed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _graph(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.normal(size=(n, 11)), dtype=torch.float32)
    e = torch.tensor(np.column_stack([np.arange(n - 1), np.arange(1, n)]), dtype=torch.long)
    ea = torch.tensor(rng.normal(size=(n - 1, 4)), dtype=torch.float32)
    return x, e, ea


def _shape_and_equivariance(name):
    from src.nn.models import build_model
    torch.manual_seed(0)
    kw = {"width": 32, "layers": 2, "slices": 8, "heads": 4} if name == "transolver" else {"width": 16, "steps": 2}
    m = build_model(name, 11, **kw).eval()
    x, e, ea = _graph()
    out = m(x, e, ea)
    assert out.shape == (60, 1) and torch.isfinite(out).all()
    perm = torch.randperm(60)
    inv = torch.argsort(perm)
    out_p = m(x[perm], inv[e], ea)
    assert torch.allclose(out_p, out[perm], atol=1e-5)


def test_transolver_shape_and_equivariance():
    _shape_and_equivariance("transolver")


def test_mgn_shape_and_equivariance():
    _shape_and_equivariance("mgn")


def test_tiny_overfit():
    from src.nn.models import build_model
    torch.manual_seed(0)
    x, e, ea = _graph(80)
    y = torch.sin(3 * x[:, :1])
    for name, kw in (("transolver", {"width": 32, "layers": 2, "slices": 8, "heads": 4}), ("mgn", {"width": 32, "steps": 2})):
        m = build_model(name, 11, **kw)
        opt = torch.optim.Adam(m.parameters(), 3e-3)
        first = None
        for _ in range(150):
            loss = ((m(x, e, ea) - y) ** 2).mean()
            first = first or loss.item()
            opt.zero_grad(); loss.backward(); opt.step()
        assert loss.item() < 0.1 * first, (name, first, loss.item())
