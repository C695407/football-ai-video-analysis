"""Ultralytics YOLO backend for player and ball detection.

The Ultralytics and torch packages are imported in :meth:`UltralyticsDetector.prepare`,
not when this module loads. Tests inject a fake model and a fake torch module
so the mapping, device, and precision logic can run without weights.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from football_ai.config import RunConfig
from football_ai.detection.class_map import compile_class_map, map_class_name
from football_ai.detection.device import cuda_is_available, resolve_inference_runtime
from football_ai.detection.types import MappedDetection, VideoFrame
from football_ai.detection.weights import resolve_model_reference
from football_ai.errors import DetectionError


class UltralyticsDetector:
    """Run a Ultralytics model and map its classes through ``detection.class_map``.

    Unmapped classes are dropped, so a COCO checkpoint keeps ``person`` and
    ``sports ball`` and ignores the rest. A custom football checkpoint that
    already emits ``player``, ``goalkeeper``, ``referee``, and ``ball`` passes
    those names through the same map.
    """

    def __init__(
        self,
        config: RunConfig,
        *,
        yolo_loader: Callable[[str], Any] | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self._config = config
        self._yolo_loader = yolo_loader
        self._torch_module = torch_module
        self._class_map = compile_class_map(config.detection.class_map)
        self._model: Any | None = None
        self.model_name = config.detection.model
        self.device_used = "cpu"
        self.fp16_used = False

    def prepare(self) -> None:
        """Load the model and resolve CUDA versus CPU. Safe to call twice."""

        if self._model is not None:
            return
        torch_module = self._torch_module
        if torch_module is None:
            from football_ai.detection.dependencies import import_torch

            torch_module = import_torch()
        runtime = resolve_inference_runtime(
            self._config.runtime,
            cuda_available=cuda_is_available(torch_module),
        )
        source = resolve_model_reference(
            self._config.detection.model,
            self._config.detection.weights_dir,
        )
        loader = self._yolo_loader or _load_yolo
        try:
            model = loader(source)
        except DetectionError:
            raise
        except Exception as exc:
            raise DetectionError(
                f"Could not load detection model {self._config.detection.model!r} "
                f"from {source!r}. Place the weight file in "
                f"{self._config.detection.weights_dir} or pass a model name Ultralytics "
                f"can resolve. Weights are not stored in the repository. ({exc})"
            ) from exc
        self._model = model
        self.device_used = runtime.device
        self.fp16_used = runtime.fp16
        self.model_name = self._config.detection.model

    def detect_batch(self, frames: Sequence[VideoFrame]) -> list[list[MappedDetection]]:
        self.prepare()
        if self._model is None:
            raise DetectionError("Detection model is not loaded.")
        if not frames:
            return []
        images = [frame.image for frame in frames]
        try:
            predicted = self._model.predict(
                source=images,
                conf=self._config.detection.conf_threshold,
                iou=self._config.detection.iou_threshold,
                imgsz=self._config.detection.imgsz,
                device=self.device_used,
                half=self.fp16_used,
                verbose=False,
                stream=False,
            )
        except RuntimeError as exc:
            if self.device_used == "cuda" and "out of memory" in str(exc).lower():
                raise DetectionError(
                    "CUDA ran out of memory during detection "
                    f"(budget runtime.max_vram_gb={self._config.runtime.max_vram_gb}). "
                    "Lower detection.batch_size or detection.imgsz. The default profile "
                    "(yolo11s, imgsz 960, batch 8, FP16) targets an 8 GB GPU such as an "
                    f"RTX 5060. Original error: {exc}"
                ) from exc
            raise
        results = list(predicted)
        if len(results) != len(frames):
            raise DetectionError(
                f"Ultralytics returned {len(results)} results for a batch of {len(frames)} frames."
            )
        return [map_result(result, self._class_map) for result in results]


def map_result(result: Any, class_map: Mapping[str, str]) -> list[MappedDetection]:
    """Convert one Ultralytics result into mapped boxes. Unmapped classes are omitted."""

    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    names = getattr(result, "names", None)
    xyxy = _rows(getattr(boxes, "xyxy", None))
    confidences = _flat(getattr(boxes, "conf", None))
    class_ids = _flat(getattr(boxes, "cls", None))
    if not xyxy and not confidences and not class_ids:
        return []
    if not (len(xyxy) == len(confidences) == len(class_ids)):
        raise DetectionError(
            "Detector returned mismatched box, confidence, and class arrays "
            f"({len(xyxy)} boxes, {len(confidences)} scores, {len(class_ids)} classes)."
        )
    mapped: list[MappedDetection] = []
    for box, confidence, class_id_raw in zip(xyxy, confidences, class_ids, strict=True):
        detection = _map_one(box, confidence, class_id_raw, names, class_map)
        if detection is not None:
            mapped.append(detection)
    return mapped


def _map_one(
    box: Sequence[Any],
    confidence: Any,
    class_id_raw: Any,
    names: Any,
    class_map: Mapping[str, str],
) -> MappedDetection | None:
    if len(box) != 4:
        return None
    try:
        coords = tuple(float(value) for value in box)
        score = float(confidence)
        class_id = int(round(float(class_id_raw)))
    except (TypeError, ValueError):
        return None
    if class_id < 0 or not math.isfinite(score) or not all(math.isfinite(value) for value in coords):
        return None
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        return None
    score = min(1.0, max(0.0, score))
    raw_name = _raw_class_name(names, class_id)
    class_name = map_class_name(raw_name, class_map)
    if class_name is None:
        return None
    return MappedDetection(
        bbox_xyxy=(x1, y1, x2, y2),
        confidence=score,
        class_id=class_id,
        class_name=class_name,
    )


def _raw_class_name(names: Any, class_id: int) -> str:
    if isinstance(names, Mapping):
        if class_id in names:
            return str(names[class_id])
        if str(class_id) in names:
            return str(names[str(class_id)])
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _rows(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value)


def _flat(value: Any) -> list[Any]:
    rows = _rows(value)
    if len(rows) == 1 and isinstance(rows[0], list):
        return list(rows[0])
    return rows


def _load_yolo(source: str) -> Any:
    from football_ai.detection.dependencies import import_yolo

    yolo_cls = import_yolo()
    return yolo_cls(source)
