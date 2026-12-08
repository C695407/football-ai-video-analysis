"""Command-line entrypoint for probing video and preparing an analysis run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from football_ai.config import (
    RunConfig,
    apply_cli_overrides,
    default_config,
    load_config,
    resolve_config_path,
    validate_config,
)
from football_ai.errors import (
    ConfigError,
    ExportError,
    FootballAIError,
    MissingWebDependencyError,
    QualityError,
)
from football_ai.export.stage import build_standard_tracks, write_standard_tracks
from football_ai.io import read_json
from football_ai.pipeline import execute_run
from football_ai.quality.stage import build_quality_report, write_quality_reports
from football_ai.schemas import RunManifest
from football_ai.video.probe import format_metadata_text, probe_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="football-ai",
        description=(
            "Probe a broadcast football video and run match analysis. "
            "Pass any MP4, MOV, MKV, AVI, or TS path at runtime. "
            "The detect stage loads a model only when stages.detect is true and the ml extra is installed. "
            "The track stage associates detections within a shot and across camera cuts. "
            "The jersey OCR stage votes shirt numbers when the ocr extra is installed. "
            "The report stage writes report.json and report.html from the run directory. "
            "The quality stage then writes quality_report.json and quality_report.html. "
            "The export stage writes standard_tracks.jsonl, standard_tracks_meta.json, "
            "and standard_tracks.csv from the analysis frames already stored. "
            "football-ai quality rebuilds the quality files from a finished run directory. "
            "football-ai export-tracks writes the three standard tracking files from a finished run directory. "
            "football-ai web serves the local workbench on this computer. "
            "The analysis page can start football-ai run against a local video path. "
            "The match library only reads finished run directories."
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
        help="Probe the video, run enabled stages, and write the run directory.",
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
        "--run-id",
        default=None,
        help=(
            "Manifest run id. Omit it to generate one. "
            "The workbench passes the output directory name so the library shows the same id."
        ),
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
    run.add_argument(
        "--model",
        default=None,
        help=(
            "Detection model name or weight-file path. Overrides detection.model. "
            "A file in detection.weights_dir with the same name is preferred. "
            "Weights are not part of the repository."
        ),
    )
    run.add_argument(
        "--frame-stride",
        type=int,
        default=None,
        help="Process every Nth frame inside the analysis window. Overrides detection.frame_stride.",
    )
    run.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many processed frames. Overrides detection.max_frames.",
    )
    run.add_argument(
        "--save-annotated",
        action="store_true",
        default=None,
        help=(
            "Write annotated_detections.mp4, annotated_tracks.mp4, "
            "annotated_identities.mp4, annotated_calibration.mp4, and "
            "annotated_pitch.mp4 into the run directory. Overrides "
            "detection.save_annotated_video, tracking.save_annotated_video, "
            "jersey_ocr.save_annotated_video, calibration.save_annotated_video, and "
            "metrics.save_annotated_video when passed."
        ),
    )
    run.add_argument(
        "--device",
        default=None,
        choices=["auto", "cpu", "cuda"],
        help="Inference device. Overrides runtime.device. auto uses CUDA when available, else CPU.",
    )

    quality = subparsers.add_parser(
        "quality",
        help="Write quality_report.json and quality_report.html from an existing run directory.",
    )
    quality.add_argument(
        "--run-dir",
        required=True,
        help=(
            "Existing analysis directory that already contains report.json, tracks.jsonl, "
            "identities.json, calibration.json, metrics_summary.json, and video_meta.json. "
            "Detection, tracking, calibration, metrics, and the match report are not run again."
        ),
    )
    quality.add_argument(
        "--config",
        default=None,
        help=(
            "Optional YAML config. Used only for calibration.project_ball and "
            "quality.short_visible_track_sec. When omitted, the manifest config_path is used "
            "if that file still exists; otherwise ball projection defaults to true and the "
            "visible-duration warning stays off."
        ),
    )

    export_tracks = subparsers.add_parser(
        "export-tracks",
        help=(
            "Write standard_tracks.jsonl, standard_tracks_meta.json, and standard_tracks.csv "
            "from an existing run directory."
        ),
    )
    export_tracks.add_argument(
        "--run-dir",
        required=True,
        help=(
            "Existing analysis directory that already contains tracks.jsonl, identities.json, "
            "calibration.json, and video_meta.json. Detection, tracking, calibration, metrics, "
            "the match report, and the quality report are not run again."
        ),
    )
    export_tracks.add_argument(
        "--match-id",
        default=None,
        help=(
            "Optional match id written into the export. Omit it to leave match_id null. "
            "The video filename is not used as a match name."
        ),
    )

    web = subparsers.add_parser(
        "web",
        help="Serve the local match workbench on this computer.",
    )
    web.add_argument(
        "--workspace",
        default=None,
        help=(
            "Directory of finished run folders. Each run contains run_manifest.json. "
            "Overrides FOOTBALL_AI_WORKSPACE. When both are omitted, output.directory "
            "from the config is used, otherwise <cwd>/outputs. "
            "Do not rely on a path baked into the repository."
        ),
    )
    web.add_argument(
        "--config",
        default=None,
        help=(
            "YAML config used only for output.directory when --workspace and "
            "FOOTBALL_AI_WORKSPACE are both omitted."
        ),
    )
    web.add_argument(
        "--host",
        default=None,
        help=(
            "Bind address. Only 127.0.0.1, localhost, or ::1. Default 127.0.0.1. "
            "0.0.0.0, ::, and other addresses are rejected before listen. "
            "Overrides FOOTBALL_AI_WEB_HOST."
        ),
    )
    web.add_argument(
        "--port",
        type=int,
        default=None,
        help="TCP port. Default 8765. Overrides FOOTBALL_AI_WEB_PORT.",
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
        elif args.command == "quality":
            code = command_quality(args)
        elif args.command == "export-tracks":
            code = command_export_tracks(args)
        elif args.command == "web":
            code = command_web(args)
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
        model=args.model,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
        save_annotated=args.save_annotated,
        device=args.device,
    )
    validate_config(config, require_video=True)
    run_dir = Path(args.output) if args.output else None
    manifest = execute_run(config, run_dir=run_dir, config_path=config_path, run_id=args.run_id)
    print(format_run_summary(manifest))
    return 0


def command_quality(args: argparse.Namespace) -> int:
    """Write the two quality files for a run that has already finished."""

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise QualityError(
            f"Run directory not found: {run_dir}. "
            "Pass the existing analysis folder with --run-dir."
        )
    project_ball, short_visible = _quality_settings(args, run_dir)
    payload = build_quality_report(
        run_dir,
        project_ball=project_ball,
        short_visible_track_sec=short_visible,
    )
    json_path, html_path = write_quality_reports(run_dir, payload)
    print(format_quality_summary(payload, json_path, html_path))
    return 0


def command_export_tracks(args: argparse.Namespace) -> int:
    """Write the three standard tracking files for a run that has already finished."""

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise ExportError(
            f"Run directory not found: {run_dir}. "
            "Pass the existing analysis folder with --run-dir."
        )
    match_id = args.match_id
    source = "not_provided" if match_id is None else "cli"
    frames, metadata = build_standard_tracks(
        run_dir,
        match_id=match_id,
        match_id_source=source,
    )
    jsonl_path, meta_path, csv_path = write_standard_tracks(run_dir, frames, metadata)
    print(format_export_summary(metadata, jsonl_path, meta_path, csv_path))
    return 0


def command_web(args: argparse.Namespace) -> int:
    """Serve the local workbench. The analysis page starts football-ai run."""

    try:
        from football_ai.web import load_server

        server = load_server()
    except ImportError as exc:
        raise MissingWebDependencyError() from exc
    from football_ai.web.settings import (
        ENV_WORKSPACE,
        format_listen_url,
        resolve_bind,
        resolve_workspace_path,
        workspace_from_config,
    )

    cwd = Path.cwd()
    env = os.environ
    host, port = resolve_bind(host=args.host, port=args.port, env=env)
    env_workspace = env.get(ENV_WORKSPACE, "")
    has_explicit_workspace = isinstance(args.workspace, str) and bool(args.workspace.strip())
    has_env_workspace = isinstance(env_workspace, str) and bool(env_workspace.strip())
    config_directory = None
    if not has_explicit_workspace and not has_env_workspace:
        config_path = resolve_config_path(args.config, cwd=cwd)
        if config_path is not None:
            config_directory = workspace_from_config(config_path, cwd)
    workspace = resolve_workspace_path(
        workspace=args.workspace,
        config_directory=config_directory,
        env=env,
        cwd=cwd,
    )
    print(f"workspace: {workspace}")
    print(f"url: {format_listen_url(host, port)}")
    print("note: the browser is only the UI. Analysis still runs on this computer.")
    print("note: the match library reads run directories under the workspace. It does not start a run.")
    print("note: /analyze starts football-ai run on this computer and does not upload the video.")
    print("note: /jobs shows progress, the log, and failures for analyses started from /analyze.")
    print("note: open /settings in this browser and authorize pairing before starting an analysis.")
    print("note: the pairing token is shown only on that page. It is not printed here.")
    print("note: listen is loopback only. Other devices cannot connect, even if they send Host: 127.0.0.1.")
    server.serve_local_site(workspace, host, port)
    return 0


def _export_text(value: object) -> str:
    if value is None:
        return "null"
    return str(value)


def format_export_summary(
    metadata: dict[str, object],
    jsonl_path: Path,
    meta_path: Path,
    csv_path: Path,
) -> str:
    lines = [
        f"run_id: {metadata['run_id']}",
        f"match_id: {_export_text(metadata.get('match_id'))}",
        f"match_id_source: {metadata['match_id_source']}",
        f"standard_tracks: {jsonl_path}",
        f"standard_tracks_meta: {meta_path}",
        f"standard_tracks_csv: {csv_path}",
        f"frames: {metadata['frame_count']}",
        f"objects: {metadata['object_count']}",
        f"sampling_rate: {_export_text(metadata.get('sampling_rate'))}",
        f"sampling_method: {metadata['sampling_method']}",
        f"video_fps: {_export_text(metadata.get('video_fps'))}",
        f"observed_frame_step: {_export_text(metadata.get('observed_frame_step'))}",
        "note: timestamps are the analysis frames in tracks.jsonl. This is not a 10 FPS resample.",
        "note: player_id stays null. Unknown jersey numbers and coordinates stay empty, not 0.",
        (
            "note: report.json, tracks.jsonl, identities.json, calibration.json, "
            "quality_report.json, and quality_report.html were not rewritten."
        ),
    ]
    return "\n".join(lines)


def _quality_settings(args: argparse.Namespace, run_dir: Path) -> tuple[bool, float | None]:
    config = _load_quality_config(args, run_dir)
    if config is None:
        return True, None
    return config.calibration.project_ball, config.quality.short_visible_track_sec


def _load_quality_config(args: argparse.Namespace, run_dir: Path) -> RunConfig | None:
    if args.config:
        return load_config(args.config)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = read_json(manifest_path)
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    config_path = manifest.get("config_path")
    if not isinstance(config_path, str) or not config_path.strip():
        return None
    candidate = Path(config_path)
    if not candidate.is_file():
        return None
    try:
        return load_config(candidate)
    except ConfigError:
        return None


def format_quality_summary(payload: dict[str, object], json_path: Path, html_path: Path) -> str:
    overview = payload["overview"]
    validity = overview["calibration_validity"]
    jersey = overview["jersey"]
    lines = [
        f"run_id: {payload['run_id']}",
        f"quality_json: {json_path}",
        f"quality_html: {html_path}",
        (
            "calibration: "
            f"shot={_ratio_text(validity['shot'])} "
            f"frame={_ratio_text(validity['frame'])} "
            f"point={_ratio_text(validity['point'])}"
        ),
        f"jersey: backend={jersey.get('backend_used')} status={jersey.get('status')}",
        f"warnings: {len(payload['warnings'])}",
        "note: ratios are null when the denominator is 0. Unknown jersey confidence stays null.",
        "note: report.json, tracks.jsonl, identities.json, and calibration.json were not rewritten.",
    ]
    return "\n".join(lines)


def _ratio_text(block: dict[str, object]) -> str:
    ratio = block.get("ratio")
    if ratio is None:
        return "null"
    return str(ratio)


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
        metrics = stage.metrics or {}
        if stage.name == "detect" and "frames_processed" in metrics:
            lines.append(
                "    "
                f"frames={metrics.get('frames_processed')} "
                f"detections={metrics.get('total_detections')} "
                f"device={metrics.get('device_used')} "
                f"fp16={metrics.get('fp16_used')} "
                f"model={metrics.get('model')}"
            )
        elif stage.name == "track" and "frames_processed" in metrics:
            lines.append(
                "    "
                f"frames={metrics.get('frames_processed')} "
                f"tracks={metrics.get('total_tracks')} "
                f"track_ids={metrics.get('unique_track_ids')} "
                f"entities={metrics.get('unique_entity_ids')} "
                f"shot_cuts={metrics.get('shot_cuts_detected')}"
            )
        elif stage.name == "jersey_ocr" and "tracks_evaluated" in metrics:
            lines.append(
                "    "
                f"tracks={metrics.get('tracks_evaluated')} "
                f"crops={metrics.get('crops_evaluated')} "
                f"with_jersey={metrics.get('tracks_with_jersey')} "
                f"players={metrics.get('unique_players')} "
                f"merged={metrics.get('merged_entities_count')} "
                f"backend={metrics.get('backend_used')}"
            )
        elif stage.name == "calibrate" and "shots_evaluated" in metrics:
            lines.append(
                "    "
                f"frames={metrics.get('frames_evaluated')} "
                f"shots={metrics.get('shots_evaluated')} "
                f"valid={metrics.get('shots_with_valid_homography')} "
                f"projected={metrics.get('points_projected')} "
                f"null={metrics.get('points_left_null')}"
            )
        elif stage.name == "metrics" and "players_scored" in metrics:
            lines.append(
                "    "
                f"players={metrics.get('players_scored')} "
                f"samples={metrics.get('total_calibrated_distance_samples')} "
                f"heatmaps={metrics.get('heatmaps_written')}"
            )
        elif stage.name == "report" and "players" in metrics:
            lines.append(
                "    "
                f"players={metrics.get('players')} "
                f"with_distance={metrics.get('players_with_distance')} "
                f"without_distance={metrics.get('players_without_distance')} "
                f"shots_calibrated={metrics.get('shots_calibrated')} "
                f"shots_left_null={metrics.get('shots_left_null')} "
                f"points_calibrated={metrics.get('points_calibrated')} "
                f"points_left_null={metrics.get('points_left_null')} "
                f"speed_cautions={metrics.get('speed_cautions')}"
            )
        elif stage.name == "quality" and "warnings" in metrics:
            lines.append(
                "    "
                f"shots={metrics.get('shots')} "
                f"shot_ratio={metrics.get('shot_validity_ratio')} "
                f"frame_ratio={metrics.get('frame_validity_ratio')} "
                f"point_ratio={metrics.get('point_validity_ratio')} "
                f"warnings={metrics.get('warnings')}"
            )
        elif stage.name == "export_tracks" and "frames" in metrics:
            lines.append(
                "    "
                f"frames={metrics.get('frames')} "
                f"objects={metrics.get('objects')} "
                f"sampling_rate={metrics.get('sampling_rate')} "
                f"sampling_method={metrics.get('sampling_method')}"
            )
    lines.append("note: not_implemented means the stage is enabled and reserved for a later phase.")
    lines.append("note: detect status succeeded means player and ball detection completed.")
    lines.append(
        "note: track status succeeded means within-shot tracking and cross-shot association completed."
    )
    lines.append(
        "note: jersey_ocr status succeeded means shirt numbers were voted and identities.json was written."
    )
    lines.append(
        "note: calibrate status succeeded means each shot was fitted or left uncalibrated. "
        "Distance stays null until a shot has a valid homography."
    )
    lines.append(
        "note: metrics status succeeded means distance, speed, sprints, and pitch-plane heatmaps were written."
    )
    lines.append(
        "note: report status succeeded means report.json and report.html were written. "
        "A player with no calibrated path keeps distance, speed, and sprint fields empty."
    )
    lines.append(
        "note: quality status succeeded means quality_report.json and quality_report.html were written. "
        "Existing match artifacts are not rewritten. A ratio stays null when its denominator is 0."
    )
    lines.append(
        "note: export_tracks status succeeded means standard_tracks.jsonl, "
        "standard_tracks_meta.json, and standard_tracks.csv were written from the analysis frames. "
        "The sampling rate is measured from those timestamps. This is not a 10 FPS resample."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
