"""Typed run configuration loaded from YAML and overridden by the CLI.

The default configuration does not name a video. Callers pass a path at
runtime so any broadcast file can be analyzed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from football_ai.errors import ConfigError
from football_ai.schemas import STAGE_NAMES

DEVICES: frozenset[str] = frozenset({"auto", "cpu", "cuda"})

_TOP_LEVEL_KEYS = frozenset({"input", "output", "runtime", "stages"})
_INPUT_KEYS = frozenset({"video_path", "start_sec", "duration_sec"})
_OUTPUT_KEYS = frozenset({"directory"})
_RUNTIME_KEYS = frozenset({"device", "fp16", "max_vram_gb"})
_STAGE_KEYS = frozenset(STAGE_NAMES)


@dataclass(frozen=True)
class InputConfig:
    """Where the broadcast video comes from and which slice to analyze."""

    video_path: Path | None = None
    start_sec: float = 0.0
    duration_sec: float | None = None


@dataclass(frozen=True)
class OutputConfig:
    """Parent directory for run folders. Each run adds its own subdirectory."""

    directory: Path = Path("outputs")


@dataclass(frozen=True)
class RuntimeConfig:
    """Hardware budget recorded for later inference stages.

    Defaults target an RTX 5060 Laptop with 8 GB of VRAM: automatic device
    selection, FP16, and an 8 GB ceiling. Phase 1 does not load a model.
    """

    device: str = "auto"
    fp16: bool = True
    max_vram_gb: float = 8.0


@dataclass(frozen=True)
class StageToggles:
    """Which later-phase stages a run should attempt."""

    detect: bool = True
    track: bool = True
    jersey_ocr: bool = True
    calibrate: bool = True
    metrics: bool = True
    report: bool = True

    def is_enabled(self, name: str) -> bool:
        if name not in STAGE_NAMES:
            raise ConfigError(f"Unknown stage {name!r}. Expected one of: {', '.join(STAGE_NAMES)}.")
        return bool(getattr(self, name))


@dataclass(frozen=True)
class RunConfig:
    """Complete configuration for one ``football-ai run`` invocation."""

    input: InputConfig = field(default_factory=InputConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    stages: StageToggles = field(default_factory=StageToggles)


def default_config() -> RunConfig:
    """Return the built-in defaults mirrored by ``configs/default.yaml``."""

    return RunConfig()


def load_config(path: str | Path) -> RunConfig:
    """Load a YAML config file. Missing sections keep the built-in defaults."""

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(
            f"Config file not found: {config_path}. "
            "Pass an existing YAML file via --config, or run from the repository root "
            "so configs/default.yaml can be found."
        )
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Could not read config file {config_path}. ({exc})") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(
            f"Could not parse YAML config {config_path}: {exc}. "
            "Fix the file or pass a different --config path."
        ) from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"Config file {config_path} must contain a YAML mapping at the top level.")
    config = config_from_mapping(loaded)
    validate_config(config)
    return config


def config_from_mapping(data: dict[str, object]) -> RunConfig:
    """Build a :class:`RunConfig` from a plain mapping, rejecting unknown keys."""

    unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown:
        raise ConfigError(
            "Unknown config key(s): "
            + ", ".join(unknown)
            + ". Allowed keys: "
            + ", ".join(sorted(_TOP_LEVEL_KEYS))
            + "."
        )
    base = RunConfig()
    input_data = _section(data, "input", _INPUT_KEYS)
    output_data = _section(data, "output", _OUTPUT_KEYS)
    runtime_data = _section(data, "runtime", _RUNTIME_KEYS)
    stage_data = _section(data, "stages", _STAGE_KEYS)

    input_config = base.input
    if "video_path" in input_data:
        input_config = replace(input_config, video_path=_as_optional_path(input_data["video_path"]))
    if "start_sec" in input_data:
        input_config = replace(input_config, start_sec=_as_float(input_data["start_sec"], "input.start_sec"))
    if "duration_sec" in input_data:
        input_config = replace(
            input_config,
            duration_sec=_as_optional_float(input_data["duration_sec"], "input.duration_sec"),
        )

    output_config = base.output
    if "directory" in output_data:
        directory = output_data["directory"]
        if not isinstance(directory, str) or not directory.strip():
            raise ConfigError(
                "output.directory must be a non-empty path string, "
                f"got {directory!r}."
            )
        output_config = replace(output_config, directory=Path(directory.strip()))

    runtime_config = base.runtime
    if "device" in runtime_data:
        device = runtime_data["device"]
        if not isinstance(device, str):
            raise ConfigError(f"runtime.device must be a string, got {device!r}.")
        runtime_config = replace(runtime_config, device=device.strip())
    if "fp16" in runtime_data:
        runtime_config = replace(runtime_config, fp16=_as_bool(runtime_data["fp16"], "runtime.fp16"))
    if "max_vram_gb" in runtime_data:
        runtime_config = replace(
            runtime_config,
            max_vram_gb=_as_float(runtime_data["max_vram_gb"], "runtime.max_vram_gb"),
        )

    stage_values = {name: getattr(base.stages, name) for name in STAGE_NAMES}
    for name in STAGE_NAMES:
        if name in stage_data:
            stage_values[name] = _as_bool(stage_data[name], f"stages.{name}")
    stages = StageToggles(**stage_values)
    return RunConfig(
        input=input_config,
        output=output_config,
        runtime=runtime_config,
        stages=stages,
    )


def apply_cli_overrides(
    config: RunConfig,
    *,
    video_path: str | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> RunConfig:
    """Override input fields that were explicitly passed on the command line.

    ``None`` means the flag was omitted, so the YAML or default value is kept.
    ``--output`` is not applied here: it selects the run directory itself,
    while ``output.directory`` is only the parent used when ``--output`` is omitted.
    """

    input_config = config.input
    if video_path is not None:
        input_config = replace(input_config, video_path=_as_optional_path(video_path, allow_empty=False))
    if start_sec is not None:
        input_config = replace(input_config, start_sec=_as_float(start_sec, "--start"))
    if duration_sec is not None:
        input_config = replace(input_config, duration_sec=_as_optional_float(duration_sec, "--duration"))
    return replace(config, input=input_config)


def validate_config(config: RunConfig, *, require_video: bool = False) -> None:
    """Raise :class:`ConfigError` when a value cannot be used for a run."""

    if require_video and config.input.video_path is None:
        raise ConfigError(
            "No input video. Pass --video <path> or set input.video_path in the YAML config. "
            "Do not hardcode a video path in the repository."
        )
    if config.input.start_sec < 0:
        raise ConfigError(
            f"input.start_sec must be >= 0, got {config.input.start_sec}. "
            "Time is measured in seconds from the start of the video."
        )
    if config.input.duration_sec is not None and config.input.duration_sec <= 0:
        raise ConfigError(
            f"input.duration_sec must be > 0 when set, got {config.input.duration_sec}. "
            "Use null or omit --duration to analyze through the end of the video."
        )
    if config.runtime.device not in DEVICES:
        allowed = ", ".join(sorted(DEVICES))
        raise ConfigError(
            f"runtime.device must be one of {allowed}, got {config.runtime.device!r}."
        )
    if not isinstance(config.runtime.fp16, bool):
        raise ConfigError(f"runtime.fp16 must be a boolean, got {config.runtime.fp16!r}.")
    if (
        isinstance(config.runtime.max_vram_gb, bool)
        or not isinstance(config.runtime.max_vram_gb, (int, float))
        or not math.isfinite(config.runtime.max_vram_gb)
        or config.runtime.max_vram_gb <= 0
    ):
        raise ConfigError(
            f"runtime.max_vram_gb must be a finite number > 0, got {config.runtime.max_vram_gb!r}."
        )
    if not isinstance(config.output.directory, Path):
        raise ConfigError("output.directory must be a path.")
    if not str(config.output.directory).strip():
        raise ConfigError("output.directory must not be empty.")


def resolve_config_path(explicit: str | None, *, cwd: Path | None = None) -> Path | None:
    """Find the YAML file for this invocation.

    An explicit ``--config`` must exist. When the flag is omitted, use
    ``configs/default.yaml`` under ``cwd`` if that file is present, otherwise
    ``None`` so the caller can use :func:`default_config`.
    """

    root = Path.cwd() if cwd is None else cwd
    if explicit is not None:
        path = Path(explicit)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise ConfigError(
                f"Config file not found: {explicit}. "
                "Pass an existing YAML file via --config."
            )
        return path
    default_path = root / "configs" / "default.yaml"
    if default_path.is_file():
        return default_path
    return None


def _section(data: dict[str, object], key: str, allowed: frozenset[str]) -> dict[str, object]:
    raw = data.get(key, {})
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{key} must be a mapping, got {type(raw).__name__}.")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(
            f"Unknown {key} key(s): "
            + ", ".join(str(name) for name in unknown)
            + ". Allowed keys: "
            + ", ".join(sorted(allowed))
            + "."
        )
    return raw


def _as_bool(value: object, label: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{label} must be a boolean (true or false), got {value!r}.")


def _as_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{label} must be a finite number, got {value!r}.")
    return number


def _as_optional_float(value: object, label: str) -> float | None:
    if value is None:
        return None
    return _as_float(value, label)


def _as_optional_path(value: object, *, allow_empty: bool = False) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, Path)):
        raise ConfigError(
            "input.video_path must be a string path or null, "
            f"got {value!r}. Pass the video at runtime with --video."
        )
    text = str(value).strip()
    if not text:
        if allow_empty:
            return None
        raise ConfigError(
            "input.video_path is empty. Omit it or pass the video with --video. "
            "Do not leave a blank path in the config."
        )
    return Path(text)
