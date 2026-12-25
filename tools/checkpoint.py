"""Reads and writes the C++ checkpoints (torch::save of an AzNet) with numpy only.

The file is a TorchScript archive: a zip with one pickle that describes the
module tree and one raw file per tensor. PyTorch dropped its Python loader for
these (torch.jit.load) in recent releases, so the tools read them here; the C++
library still loads and saves them.

    tensors = read_tensors("models/1v1/checkpoint.pt")      # name -> numpy array
    write_tensors("models/1v1/checkpoint.pt", "new.pt", tensors)   # same layout, new values
"""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import numpy as np

DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16, "LongStorage": np.int64,
          "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8, "ByteStorage": np.uint8,
          "BoolStorage": np.bool_}


class _Module:
    def __setstate__(self, state):
        self.state = state


class _Tensor:
    def __init__(self, storage, offset, size, stride, *_):
        _, self.dtype, self.key, _, _ = storage
        self.size = tuple(size)
        contiguous = tuple(int(np.prod(self.size[i + 1:], dtype=np.int64)) for i in range(len(self.size)))
        if offset != 0 or any(s != c for s, c, n in zip(stride, contiguous, self.size) if n > 1):
            raise ValueError("a tensor in the checkpoint is a view; not written by catan_agent?")


class _Unpickler(pickle.Unpickler):
    """Knows the few names a module archive holds, and refuses everything else."""

    def find_class(self, module, name):
        if module == "__torch__" or module.startswith("__torch__."):
            return _Module
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _Tensor
        if (module, name) == ("collections", "OrderedDict"):
            return dict
        raise pickle.UnpicklingError(f"unexpected {module}.{name} in a checkpoint")

    def persistent_load(self, pid):
        return pid


def _layout(archive: zipfile.ZipFile) -> tuple[str, dict[str, _Tensor]]:
    pickles = [n for n in archive.namelist() if n.count("/") == 1 and n.endswith("/data.pkl")]
    if len(pickles) != 1:
        raise ValueError(f"{archive.filename} is not a catan_agent checkpoint")
    root = pickles[0].split("/")[0]
    with archive.open(pickles[0]) as handle:
        module = _Unpickler(handle).load()
    found: dict[str, _Tensor] = {}

    def walk(node: _Module, prefix: str) -> None:
        for name, value in node.state.items():
            if isinstance(value, _Tensor):
                found[prefix + name] = value
            elif isinstance(value, _Module):
                walk(value, prefix + name + ".")

    walk(module, "")
    return root, found


def read_tensors(path: str | Path) -> dict[str, np.ndarray]:
    """Every parameter and buffer by its name in the C++ module."""
    with zipfile.ZipFile(path) as archive:
        root, layout = _layout(archive)
        return {name: np.frombuffer(archive.read(f"{root}/data/{t.key}"), t.dtype).reshape(t.size).copy()
                for name, t in layout.items()}


def write_tensors(template: str | Path, out: str | Path, tensors: dict[str, np.ndarray]) -> None:
    """Copies `template` to `out` with the given tensors replaced (same names and shapes)."""
    with zipfile.ZipFile(template) as source:
        root, layout = _layout(source)
        replaced = {}
        for name, value in tensors.items():
            t = layout[name]
            if tuple(value.shape) != t.size:
                raise ValueError(f"{name}: shape {tuple(value.shape)}, the checkpoint has {t.size}")
            replaced[f"{root}/data/{t.key}"] = np.ascontiguousarray(value, t.dtype).tobytes()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as target:
            for info in source.infolist():
                target.writestr(zipfile.ZipInfo(info.filename), replaced.get(info.filename) or source.read(info))
