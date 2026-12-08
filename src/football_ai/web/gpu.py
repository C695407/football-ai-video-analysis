"""Local CUDA probe for the workbench.

The analysis engine already chooses ``cpu`` or ``cuda`` through torch.
This module only reports what that same torch can see on this computer.
It does not change ``runtime.device`` and it does not start a run.
A missing torch, a CPU-only build, or a probe error is unavailable.
A device name or a VRAM size is included only when torch returned it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from football_ai.detection.device import cuda_is_available
from football_ai.errors import MissingDependencyError

_MAX_DEVICES = 64
_CUDA_VERSION = re.compile(r"^[0-9]+(?:\.[0-9]+){0,3}$")
_REASONS = frozenset({"torch_missing", "cuda_unavailable", "probe_failed"})
_MESSAGES = {
    "torch_missing": "未安装 PyTorch，所以不能探测 CUDA。没有写成有显卡。",
    "cuda_unavailable": "当前 PyTorch 看不到 CUDA 设备。没有写成有显卡。",
    "probe_failed": "显卡探测失败。没有写成有显卡。",
}


@dataclass(frozen=True)
class GpuDevice:
    """One CUDA device torch listed. ``name`` and VRAM stay empty when unknown."""

    index: int
    name: str | None
    total_vram_bytes: int | None

    @property
    def vram_label(self) -> str:
        return format_vram_bytes(self.total_vram_bytes)


@dataclass(frozen=True)
class GpuStatus:
    """What this process can honestly say about local CUDA devices."""

    available: bool
    device_count: int
    devices: tuple[GpuDevice, ...]
    cuda_version: str | None
    selected_device: str
    selected_index: int | None
    reason: str | None

    def __post_init__(self) -> None:
        indexes = tuple(device.index for device in self.devices)
        if self.available:
            if self.reason is not None or self.selected_device != "cuda":
                raise ValueError("an available probe reports cuda and no failure reason")
            if self.device_count < 1 or indexes != tuple(range(self.device_count)):
                raise ValueError("an available probe lists each device index once")
            if self.selected_index is None or not 0 <= self.selected_index < self.device_count:
                raise ValueError("the default device index must be one of the listed devices")
            return
        if self.devices or self.device_count != 0:
            raise ValueError("an unavailable probe lists no devices")
        if self.selected_device != "cpu" or self.selected_index is not None:
            raise ValueError("an unavailable probe hints at cpu")
        if self.reason not in _REASONS:
            raise ValueError("an unavailable probe needs a known reason")

    @property
    def message(self) -> str:
        """Chinese sentence for the settings page. Empty when a GPU was listed."""

        if self.available or self.reason is None:
            return ""
        if self.reason == "cuda_unavailable" and self.cuda_version:
            return (
                "当前 PyTorch 看不到 CUDA 设备。"
                f"已安装的 CUDA 构建版本是 {self.cuda_version}。"
                "没有写成有显卡。"
            )
        return _MESSAGES[self.reason]

    def as_dict(self) -> dict[str, object]:
        return {
            "available": self.available,
            "device_count": self.device_count,
            "devices": [
                {
                    "index": device.index,
                    "name": device.name,
                    "total_vram_bytes": device.total_vram_bytes,
                }
                for device in self.devices
            ],
            "cuda_version": self.cuda_version,
            "selected_device": self.selected_device,
            "selected_index": self.selected_index,
            "reason": self.reason,
        }


_cached_real: GpuStatus | None = None


def format_vram_bytes(total: int | None) -> str:
    """Render a byte count from torch. ``None`` stays unknown."""

    if total is None:
        return "未知"
    gib = total / (1024**3)
    return f"{gib:.1f} GB"


def unavailable_gpu(reason: str, *, cuda_version: str | None = None) -> GpuStatus:
    """A probe that found no device to report."""

    if reason not in _REASONS:
        reason = "probe_failed"
    return GpuStatus(
        available=False,
        device_count=0,
        devices=(),
        cuda_version=cuda_version,
        selected_device="cpu",
        selected_index=None,
        reason=reason,
    )


def probe_local_gpu(
    torch_module: Any | None = None,
    *,
    importer: Callable[[], Any] | None = None,
) -> GpuStatus:
    """Read CUDA devices visible to torch on this machine.

    ``torch_module`` and ``importer`` are for tests. The real probe loads
    torch when it is installed and remembers that one result for the process.
    This function never raises: a missing torch or a failed read is unavailable.
    """

    global _cached_real
    if torch_module is None and importer is None:
        if _cached_real is None:
            _cached_real = _probe(None, None)
        return _cached_real
    return _probe(torch_module, importer)


def _probe(torch_module: Any | None, importer: Callable[[], Any] | None) -> GpuStatus:
    if torch_module is None:
        module, reason = _load_torch(importer)
        if reason is not None or module is None:
            return unavailable_gpu(reason or "probe_failed")
        torch_module = module
    try:
        return _from_torch(torch_module)
    except Exception:
        return unavailable_gpu("probe_failed")


def _load_torch(importer: Callable[[], Any] | None) -> tuple[Any | None, str | None]:
    try:
        if importer is not None:
            return importer(), None
        from football_ai.detection.dependencies import import_torch

        return import_torch(), None
    except (ImportError, MissingDependencyError):
        return None, "torch_missing"
    except Exception:
        return None, "probe_failed"


def _from_torch(torch_module: Any) -> GpuStatus:
    cuda_version = _cuda_version(torch_module)
    if not cuda_is_available(torch_module):
        return unavailable_gpu("cuda_unavailable", cuda_version=cuda_version)
    cuda = getattr(torch_module, "cuda", None)
    count = _device_count(cuda)
    if count is None:
        return unavailable_gpu("probe_failed", cuda_version=cuda_version)
    if count == 0:
        return unavailable_gpu("cuda_unavailable", cuda_version=cuda_version)
    devices = tuple(_read_device(cuda, index) for index in range(count))
    return GpuStatus(
        available=True,
        device_count=count,
        devices=devices,
        cuda_version=cuda_version,
        selected_device="cuda",
        selected_index=_selected_index(cuda, count),
        reason=None,
    )


def _cuda_version(torch_module: Any) -> str | None:
    version_mod = getattr(torch_module, "version", None)
    raw = getattr(version_mod, "cuda", None)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if _CUDA_VERSION.fullmatch(text) is None:
        return None
    return text


def _device_count(cuda: Any) -> int | None:
    fn = getattr(cuda, "device_count", None)
    if not callable(fn):
        return None
    try:
        raw = fn()
    except Exception:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    if raw < 0 or raw > _MAX_DEVICES:
        return None
    return raw


def _read_device(cuda: Any, index: int) -> GpuDevice:
    return GpuDevice(index=index, name=_device_name(cuda, index), total_vram_bytes=_device_vram(cuda, index))


def _device_name(cuda: Any, index: int) -> str | None:
    fn = getattr(cuda, "get_device_name", None)
    if not callable(fn):
        return None
    try:
        raw = fn(index)
    except Exception:
        return None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or len(text) > 200 or any(ord(char) < 32 for char in text):
        return None
    return text


def _device_vram(cuda: Any, index: int) -> int | None:
    fn = getattr(cuda, "get_device_properties", None)
    if not callable(fn):
        return None
    try:
        props = fn(index)
    except Exception:
        return None
    if isinstance(props, Mapping):
        total = props.get("total_memory")
    else:
        total = getattr(props, "total_memory", None)
    return _vram_bytes(total)


def _vram_bytes(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _selected_index(cuda: Any, count: int) -> int:
    fn = getattr(cuda, "current_device", None)
    if not callable(fn):
        return 0
    try:
        raw = fn()
    except Exception:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    if 0 <= raw < count:
        return raw
    return 0
