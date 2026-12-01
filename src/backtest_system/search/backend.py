"""One array interface over NumPy and, when a device is present, CuPy.

CuPy is imported only if a caller asks for it or for automatic selection.
``backend='gpu'`` raises ``GpuUnavailableError`` when no CUDA device is
visible. It does not quietly switch to NumPy.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

import numpy as np


class GpuUnavailableError(RuntimeError):
    """A GPU was requested and this process cannot see a CUDA device."""


@dataclass(frozen=True)
class DeviceInfo:
    backend: str
    requested: str
    device_name: str | None
    vram_bytes: int | None
    free_vram_bytes: int | None
    cuda_version: str | None
    cupy_version: str | None
    numpy_version: str
    python_version: str

    def as_dict(self) -> dict:
        return {
            "backend": self.backend,
            "requested": self.requested,
            "device_name": self.device_name,
            "vram_bytes": self.vram_bytes,
            "free_vram_bytes": self.free_vram_bytes,
            "cuda_version": self.cuda_version,
            "cupy_version": self.cupy_version,
            "numpy_version": self.numpy_version,
            "python_version": self.python_version,
        }


class Backend:
    """``xp`` is either the ``numpy`` module or the ``cupy`` module."""

    def __init__(self, name: str, xp, requested: str, info: DeviceInfo):
        self.name = name
        self.xp = xp
        self.requested = requested
        self.info = info

    def asarray(self, value, dtype=np.float64):
        return self.xp.asarray(value, dtype=dtype)

    def to_numpy(self, value) -> np.ndarray:
        if self.name == "numpy":
            return np.asarray(value)
        return self.xp.asnumpy(value)

    def free_bytes(self) -> int | None:
        """Free device memory. ``None`` on the CPU path, where RAM is shared."""
        if self.name != "cupy":
            return None
        free, _total = self.xp.cuda.runtime.memGetInfo()
        return int(free)

    def oom_type(self) -> type[BaseException]:
        if self.name != "cupy":
            return MemoryError
        return self.xp.cuda.memory.OutOfMemoryError


def resolve_backend(requested: str = "auto") -> Backend:
    """Return a backend for ``auto``, ``cpu`` / ``numpy``, or ``gpu`` / ``cupy``."""
    key = (requested or "auto").strip().lower()
    if key not in {"auto", "cpu", "numpy", "gpu", "cupy"}:
        raise ValueError("backend must be auto, cpu, or gpu")
    if key in {"cpu", "numpy"}:
        return _numpy_backend(key)
    cupy, reason = _try_cupy()
    if key in {"gpu", "cupy"}:
        if cupy is None:
            raise GpuUnavailableError(
                "GPU was requested but no CUDA device is available. "
                f"{reason} Refusing to fall back to NumPy."
            )
        return _cupy_backend(cupy, key)
    if cupy is not None:
        return _cupy_backend(cupy, key)
    return _numpy_backend(key)


def _numpy_backend(requested: str) -> Backend:
    info = DeviceInfo(
        backend="numpy",
        requested=requested,
        device_name=None,
        vram_bytes=None,
        free_vram_bytes=None,
        cuda_version=None,
        cupy_version=None,
        numpy_version=np.__version__,
        python_version=platform.python_version(),
    )
    return Backend("numpy", np, requested, info)


def _cupy_backend(cupy, requested: str) -> Backend:
    props = cupy.cuda.runtime.getDeviceProperties(0)
    name = props["name"]
    if isinstance(name, bytes):
        name = name.decode()
    free, total = cupy.cuda.runtime.memGetInfo()
    cuda_int = int(cupy.cuda.runtime.runtimeGetVersion())
    cuda = f"{cuda_int // 1000}.{(cuda_int % 1000) // 10}"
    info = DeviceInfo(
        backend="cupy",
        requested=requested,
        device_name=str(name),
        vram_bytes=int(total),
        free_vram_bytes=int(free),
        cuda_version=cuda,
        cupy_version=str(cupy.__version__),
        numpy_version=np.__version__,
        python_version=platform.python_version(),
    )
    return Backend("cupy", cupy, requested, info)


def _try_cupy():
    try:
        import cupy
    except Exception as exc:
        return None, f"CuPy did not import ({exc.__class__.__name__}: {exc})."
    try:
        count = int(cupy.cuda.runtime.getDeviceCount())
    except Exception as exc:
        return None, f"CuPy imported but CUDA is not usable ({exc.__class__.__name__}: {exc})."
    if count < 1:
        return None, "CuPy imported but cuda device count is 0."
    return cupy, ""
