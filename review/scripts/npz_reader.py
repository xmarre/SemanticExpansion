"""Minimal pure-Python reader for .npy/.npz files (no numpy dependency)."""

from __future__ import annotations

import ast
import struct
import zipfile
from pathlib import Path
from typing import Any

_DTYPE_FMT = {
    "<f4": ("f", 4),
    "<f8": ("d", 8),
    "<f2": ("e", 2),
    "<i8": ("q", 8),
    "<i4": ("i", 4),
    "<i2": ("h", 2),
    "<u1": ("B", 1),
    "|b1": ("?", 1),
}


def _parse_npy(data: bytes) -> tuple[tuple[int, ...], str, list[Any]]:
    if data[:6] != b"\x93NUMPY":
        raise ValueError("Not a valid .npy payload")
    major = data[6]
    if major == 1:
        hlen = struct.unpack_from("<H", data, 8)[0]
        offset = 10
    elif major in (2, 3):
        hlen = struct.unpack_from("<I", data, 8)[0]
        offset = 12
    else:
        raise ValueError(f"Unsupported .npy version: {major}")
    header = ast.literal_eval(data[offset : offset + hlen].decode("latin1").strip())
    descr = header["descr"]
    shape = tuple(header["shape"])
    if header.get("fortran_order", False):
        raise ValueError("Fortran-order arrays not supported")
    body = data[offset + hlen :]
    count = 1
    for dim in shape:
        count *= dim
    if descr in _DTYPE_FMT:
        code, size = _DTYPE_FMT[descr]
        values = list(struct.unpack_from(f"<{count}{code}", body, 0))
        return shape, descr, values
    if descr.startswith("<U"):
        nchars = int(descr[2:])
        stride = nchars * 4
        values = [
            body[i * stride : (i + 1) * stride].decode("utf-32-le").rstrip("\x00")
            for i in range(count)
        ]
        return shape, descr, values
    raise ValueError(f"Unsupported dtype: {descr}")


def load_npz(path: str | Path) -> dict[str, tuple[tuple[int, ...], str, list[Any]]]:
    """Return mapping key -> (shape, descr, flat_list)."""
    out: dict[str, tuple[tuple[int, ...], str, list[Any]]] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            key = name[:-4]
            out[key] = _parse_npy(zf.read(name))
    return out
