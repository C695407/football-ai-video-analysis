"""Choose CUDA or CPU, and whether FP16 is actually used.

FP16 is a CUDA path. CPU inference stays FP32 even when the config asks for
FP16, because Ultralytics rejects half precision on CPU. ``device: auto``
falls back to CPU when CUDA is unavailable. An explicit ``cuda`` request
fails with an actionable error instead of silently changing devices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from football_ai.config import RuntimeConfig
from football_ai.errors import DetectionError


@dataclass(frozen=True)
class InferenceRuntime:
    """Resolved device name (``cpu`` or ``cuda``) and the precision to request."""

    device: str
    fp16: bool


def cuda_is_available(torch_module: Any) -> bool:
    """Return whether ``torch_module`` can see a CUDA device."""

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not hasattr(cuda, "is_available"):
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def resolve_inference_runtime(runtime: RuntimeConfig, *, cuda_available: bool) -> InferenceRuntime:
    """Apply the hardware budget to a concrete device and precision."""

    if runtime.device == "cuda" and not cuda_available:
        raise DetectionError(
            "runtime.device is 'cuda', but CUDA is not available. "
            "Install a CUDA build of torch that matches this machine, or set "
            "runtime.device to 'auto' so detection falls back to CPU. "
            f"The configured budget is {runtime.max_vram_gb} GB with fp16={runtime.fp16}."
        )
    if runtime.device == "cpu" or not cuda_available:
        return InferenceRuntime(device="cpu", fp16=False)
    return InferenceRuntime(device="cuda", fp16=bool(runtime.fp16))
