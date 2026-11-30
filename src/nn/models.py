"""Mesh-agnostic surrogates in plain PyTorch: Transolver (physics-attention) and MeshGraphNet.

Both take per-node features (N, F) of any mesh size; MeshGraphNet also takes mesh edges.
Outputs are per-node scaled stresses (N, out_dim).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def mlp(i: int, h: int, o: int, layers: int = 2, norm: bool = False) -> nn.Sequential:
    mods: list[nn.Module] = [nn.Linear(i, h), nn.GELU()]
    for _ in range(layers - 2):
        mods += [nn.Linear(h, h), nn.GELU()]
    mods.append(nn.Linear(h, o))
    if norm:
        mods.append(nn.LayerNorm(o))
    return nn.Sequential(*mods)


class PhysicsAttention(nn.Module):
    """Transolver physics-attention (Wu et al., ICML 2024): nodes -> M learnt slices -> attention -> nodes."""

    def __init__(self, dim: int, heads: int = 8, slices: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.in_x, self.in_fx = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.to_slice = nn.Linear(self.dh, slices)
        nn.init.orthogonal_(self.to_slice.weight)
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.q, self.k, self.v = (nn.Linear(self.dh, self.dh, bias=False) for _ in range(3))
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, N, C)
        # Sums over all N nodes overflow fp16 on large meshes (>100k nodes): keep this block in fp32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._forward(x.float())

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        fx = self.in_fx(x).view(B, N, self.h, self.dh).transpose(1, 2)        # B H N d
        xm = self.in_x(x).view(B, N, self.h, self.dh).transpose(1, 2)
        w = torch.softmax(self.to_slice(xm) / self.temperature.clamp(min=0.05), dim=-1)  # B H N M
        tok = torch.einsum("bhnd,bhnm->bhmd", fx, w) / (w.sum(2)[..., None] + 1e-5)       # B H M d
        att = torch.softmax(self.q(tok) @ self.k(tok).transpose(-1, -2) * self.dh ** -0.5, dim=-1)
        out = torch.einsum("bhmd,bhnm->bhnd", att @ self.v(tok), w)
        return self.out(out.transpose(1, 2).reshape(B, N, C))


class TransolverBlock(nn.Module):
    def __init__(self, dim: int, heads: int, slices: int, mlp_ratio: int, dropout: float) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = PhysicsAttention(dim, heads, slices, dropout)
        self.mlp = mlp(dim, dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class Transolver(nn.Module):
    """Node features (N,F) or (B,N,F) -> node outputs; cost ~O(N * slices)."""

    def __init__(self, in_dim: int, out_dim: int = 1, width: int = 128, layers: int = 6, heads: int = 8,
                 slices: int = 32, mlp_ratio: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.embed = mlp(in_dim, 2 * width, width)
        self.blocks = nn.ModuleList(TransolverBlock(width, heads, slices, mlp_ratio, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, out_dim))

    def forward(self, x: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 2
        h = self.embed(x[None] if squeeze else x)
        for b in self.blocks:
            h = b(h)
        out = self.head(h)
        return out[0] if squeeze else out


class MeshGraphNet(nn.Module):
    """Encode-process-decode GNN on mesh edges with a global token per step (Pfaff et al., 2021 + pooling)."""

    def __init__(self, in_dim: int, edge_dim: int = 4, out_dim: int = 1, width: int = 64, steps: int = 8,
                 use_checkpoint: bool = True) -> None:
        super().__init__()
        self.enc_n, self.enc_e = mlp(in_dim, width, width, norm=True), mlp(edge_dim, width, width, norm=True)
        self.edge_mlps = nn.ModuleList(mlp(3 * width, width, width, norm=True) for _ in range(steps))
        self.node_mlps = nn.ModuleList(mlp(3 * width, width, width, norm=True) for _ in range(steps))
        self.glob_mlps = nn.ModuleList(mlp(width, width, width) for _ in range(steps))
        self.dec = mlp(width, width, out_dim)
        self.use_checkpoint = use_checkpoint

    def _step(self, k: int, h: torch.Tensor, e: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
              inv_deg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = e + self.edge_mlps[k](torch.cat([e, h[src], h[dst]], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, e) * inv_deg
        g = self.glob_mlps[k](h.mean(0, keepdim=True)).expand_as(h)
        return h + self.node_mlps[k](torch.cat([h, agg, g], dim=-1)), e

    def forward(self, x: torch.Tensor, edges: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """x (N,F); edges (E,2) undirected; edge_attr (E,4) = dx, dy, dz, length."""
        src = torch.cat([edges[:, 0], edges[:, 1]])
        dst = torch.cat([edges[:, 1], edges[:, 0]])
        ea = torch.cat([edge_attr, torch.cat([-edge_attr[:, :3], edge_attr[:, 3:]], dim=1)])
        inv_deg = 1.0 / torch.bincount(dst, minlength=len(x)).clamp(min=1).to(x.dtype)[:, None]
        h, e = self.enc_n(x), self.enc_e(ea)
        for k in range(len(self.edge_mlps)):
            if self.use_checkpoint and self.training:
                h, e = checkpoint(self._step, k, h, e, src, dst, inv_deg, use_reentrant=False)
            else:
                h, e = self._step(k, h, e, src, dst, inv_deg)
        return self.dec(h)


def build_model(name: str, in_dim: int, **kw) -> nn.Module:
    if name == "transolver":
        return Transolver(in_dim, **kw)
    if name == "mgn":
        return MeshGraphNet(in_dim, **kw)
    raise ValueError(f"unknown model {name!r}")


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

