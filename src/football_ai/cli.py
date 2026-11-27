"""Command-line entrypoint for probing video and preparing an analysis run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from football_ai.config import (
    apply_cli_overrides,
    default_config,
    load_config,
    resolve_config_path,
    validate_config,
)
from football_ai.errors import FootballAIError
from football_ai.pipeline import execute_run
from football_ai.schemas import RunManifest
from football_ai.video.probe import format_metadata_text, probe_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="football-ai",
        description=(
            "Probe a broadcast football video and prepare a match-analysis run directory. "
            "Pass any MP4, MOV, MKV, AVI, or TS path at runtime. "
            "This command does not load a detection model."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe = subparsers.add_parser(
        "probe",
        help="Read container, codec, duration, and frame metadata with ffprobe.",
    )
    probe.add_argument(
        "video_path",
        help="Path to a broadcast video. The path is not read from the repository defaults.",
    )
    probe.add_argument(
        "--json",
        action="store_true",
        help="Print VideoMetadata as JSON instead of key: value lines.",
    )

    run = subparsers.add_parser(
        "run",
        help="Validate config, probe the video, and write the standardized run directory.",
    )
    run.add_argument(
        "--video",
        default=None,
        help=(
            "Input video path. Overrides input.video_path from the config. "
            "Required when the config leaves video_path empty."
        ),
    )
    run.add_argument(
        "--config",
        default=None,
        help=(
            "YAML config path. Defaults to configs/default.yaml when that file exists "
            "in the current directory; otherwise built-in defaults are used."
        ),
    )
    run.add_argument(
        "--output",
        default=None,
        help="Run directory to create. Defaults to <output.directory>/<run_id>, usually outputs/<run_id>.",
    )
    run.add_argument(
        "--start",
        type=float,
        default=None,
        help="Analysis window start in seconds from the beginning of the video. Overrides input.start_sec.",
    )
    run.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Analysis window length in seconds. Overrides input.duration_sec. Omit to run through the end.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and exit with 0 on success, 1 on a known error, 2 on usage errors."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            code = command_probe(args)
        elif args.command == "run":
            code = command_run(args)
        else:
            parser.error(f"Unknown command {args.command!r}.")
            return
    except FootballAIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


def command_probe(args: argparse.Namespace) -> int:
    metadata = probe_video(args.video_path)
    if args.json:
        print(json.dumps(metadata.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_metadata_text(metadata))
    return 0


def command_run(args: argparse.Namespace) -> int:
    config_path = resolve_config_path(args.config)
    config = load_config(config_path) if config_path is not None else default_config()
    config = apply_cli_overrides(
        config,
        video_path=args.video,
        start_sec=args.start,
        duration_sec=args.duration,
    )
    validate_config(config, require_video=True)
    run_dir = Path(args.output) if args.output else None
    manifest = execute_run(config, run_dir=run_dir, config_path=config_path)
    print(format_run_summary(manifest))
    return 0


def format_run_summary(manifest: RunManifest) -> str:
    window = manifest.window
    if window.duration_sec is None:
        requested = "through end of video"
    else:
        requested = f"{window.duration_sec}s"
    lines = [
        f"run_dir: {manifest.output_dir}",
        f"run_id: {manifest.run_id}",
        f"video: {manifest.video_path}",
        (
            f"window: start={window.start_sec}s requested={requested} "
            f"effective={window.effective_duration_sec}s"
        ),
        "stages:",
    ]
    for stage in manifest.stages:
        if stage.elapsed_sec is None:
            elapsed = "n/a"
        else:
            elapsed = f"{stage.elapsed_sec:.6f}s"
        lines.append(f"  {stage.name}: {stage.status} ({elapsed})")
    lines.append("note: not_implemented means the stage is enabled and reserved for a later phase.")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
