"""Minimal VTK XML reader/writer (.vtu UnstructuredGrid, .vtp PolyData) using numpy only.

Supports inline ``format="ascii"`` and ``format="binary"`` (zlib-compressed or raw) arrays,
which is what the AIPhysics.org NAFEMS packs use. Units are whatever the file stores
(NAFEMS packs: coordinates in mm, stresses in MPa).
"""
from __future__ import annotations

import base64
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

_DTYPES = {"Float32": "<f4", "Float64": "<f8", "Int8": "<i1", "UInt8": "<u1", "Int16": "<i2",
           "UInt16": "<u2", "Int32": "<i4", "UInt32": "<u4", "Int64": "<i8", "UInt64": "<u8"}
_HEADER = {"UInt32": "<u4", "UInt64": "<u8"}
# sub-triangle patterns per VTK cell type (local node indices)
_TRI_PATTERNS = {
    5: [(0, 1, 2)],                                                    # triangle
    9: [(0, 1, 2), (0, 2, 3)],                                         # quad
    22: [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)],                  # quadratic triangle
    23: [(0, 4, 7), (4, 1, 5), (5, 2, 6), (6, 3, 7), (4, 5, 6), (4, 6, 7)],  # quad8
    28: [(0, 4, 7), (4, 1, 5), (5, 2, 6), (6, 3, 7), (4, 5, 6), (4, 6, 7)],  # quad9 (corners+mids)
}
_NODES = {5: 3, 9: 4, 22: 6, 23: 8, 28: 9}


def _decode_binary(text: str, vtk_type: str, header_type: str, compressed: bool) -> np.ndarray:
    s = "".join(text.split())
    dt, ht = np.dtype(_DTYPES[vtk_type]), np.dtype(_HEADER[header_type])
    hs = ht.itemsize
    if not s:
        return np.zeros(0, dt)
    if not compressed:  # header + data in one base64 chunk
        raw = base64.b64decode(s)
        n = int(np.frombuffer(raw[:hs], ht)[0])
        return np.frombuffer(raw[hs:hs + n], dt).copy()
    first = base64.b64decode(s[: 8 if hs == 4 else 12])
    nblocks = int(np.frombuffer(first[:hs], ht)[0])
    hlen = (3 + nblocks) * hs
    hchars = 4 * ((hlen + 2) // 3)
    header = np.frombuffer(base64.b64decode(s[:hchars])[:hlen], ht)
    data = base64.b64decode(s[hchars:])
    out, pos = [], 0
    for size in header[3:].astype(np.int64):
        out.append(zlib.decompress(data[pos:pos + size]))
        pos += int(size)
    return np.frombuffer(b"".join(out), dt).copy()


def read_vtk_xml(path: str | Path) -> dict:
    """Read a .vtu/.vtp file.

    Returns dict with ``points`` (N,3) float64, ``connectivity``, ``offsets``, ``types``
    (VTK cell type ids) and ``point_data`` {name: ndarray (N,) or (N,k)}.
    """
    root = ET.parse(path).getroot()
    kind = root.get("type")
    compressed = root.get("compressor") is not None
    header_type = root.get("header_type", "UInt32")
    piece = root.find(f"./{kind}/Piece")
    if piece is None:
        raise ValueError(f"{path}: no Piece element")

    def arr(el: ET.Element) -> np.ndarray:
        fmt, typ = el.get("format"), el.get("type")
        ncomp = int(el.get("NumberOfComponents", "1"))
        if fmt == "ascii":
            a = np.array((el.text or "").split(), dtype=_DTYPES[typ])
        elif fmt == "binary":
            a = _decode_binary(el.text or "", typ, header_type, compressed)
        else:
            raise ValueError(f"{path}: unsupported DataArray format {fmt!r}")
        return a.reshape(-1, ncomp) if ncomp > 1 else a

    points = arr(piece.find("./Points/DataArray")).astype(np.float64).reshape(-1, 3)
    pdata = {el.get("Name"): arr(el) for el in piece.findall("./PointData/DataArray")}
    if kind == "UnstructuredGrid":
        cells = {el.get("Name"): arr(el) for el in piece.findall("./Cells/DataArray")}
        conn, offs, types = cells["connectivity"], cells["offsets"], cells["types"]
    elif kind == "PolyData":
        polys = {el.get("Name"): arr(el) for el in piece.findall("./Polys/DataArray")}
        conn, offs = polys.get("connectivity", np.zeros(0, int)), polys.get("offsets", np.zeros(0, int))
        npts = np.diff(np.concatenate([[0], offs]))
        types = np.where(npts == 3, 5, np.where(npts == 4, 9, 7))
    else:
        raise ValueError(f"{path}: unsupported VTK type {kind!r}")
    return {"points": points, "connectivity": conn.astype(np.int64), "offsets": offs.astype(np.int64),
            "types": np.asarray(types, np.int64), "point_data": pdata}


def triangulate(connectivity: np.ndarray, offsets: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Split all surface cells into linear triangles; returns (M,3) node indices."""
    starts = np.concatenate([[0], offsets[:-1]])
    tris = []
    for t, pattern in _TRI_PATTERNS.items():
        sel = types == t
        if not sel.any():
            continue
        idx = starts[sel][:, None] + np.arange(_NODES[t])
        nodes = connectivity[idx]
        tris.extend(nodes[:, list(p)] for p in pattern)
    for c in np.flatnonzero(types == 7):  # generic polygon: fan
        poly = connectivity[starts[c]:offsets[c]]
        tris.extend(np.array([[poly[0], poly[k], poly[k + 1]] for k in range(1, len(poly) - 1)]))
    return np.concatenate(tris).astype(np.int64) if tris else np.zeros((0, 3), np.int64)


def _encode(a: np.ndarray) -> str:
    raw = np.ascontiguousarray(a).tobytes()
    comp = zlib.compress(raw)
    hdr = np.array([1, len(raw), len(raw), len(comp)], "<u4").tobytes()
    return base64.b64encode(hdr).decode() + base64.b64encode(comp).decode()


def write_vtu(path: str | Path, points: np.ndarray, triangles: np.ndarray,
              point_data: dict[str, np.ndarray]) -> None:
    """Write a triangle surface mesh with float64 point fields as a compressed .vtu file."""
    tri = np.asarray(triangles, np.int64)
    n, m = len(points), len(tri)
    rev = {np.dtype(v).str: k for k, v in _DTYPES.items()}

    def da(name: str, a: np.ndarray, ncomp: int = 1) -> str:
        a = np.asarray(a)
        a = a.astype("<f8") if a.dtype.kind == "f" else a
        return (f'<DataArray type="{rev[a.dtype.str]}" Name="{name}" NumberOfComponents="{ncomp}" '
                f'format="binary">{_encode(a)}</DataArray>')

    fields = "".join(da(k, v, 1 if np.ndim(v) == 1 else np.shape(v)[1]) for k, v in point_data.items())
    xml = ('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1" '
           'byte_order="LittleEndian" header_type="UInt32" compressor="vtkZLibDataCompressor">'
           f'<UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="{m}">'
           f'<PointData>{fields}</PointData>'
           f'<Points>{da("Points", np.asarray(points, "<f8"), 3)}</Points><Cells>'
           f'{da("connectivity", tri.ravel())}{da("offsets", np.arange(3, 3 * m + 1, 3, dtype=np.int64))}'
           f'{da("types", np.full(m, 5, np.uint8))}</Cells></Piece></UnstructuredGrid></VTKFile>\n')
    Path(path).write_text(xml)
