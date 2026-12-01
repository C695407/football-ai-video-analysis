"""Writers for the standardized match-analysis run directory."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from football_ai.errors import RunError
from football_ai.schemas import (
    PLAYER_SUMMARY_COLUMNS,
    Detection,
    MetricsSummary,
    PlayerSummary,
    RunManifest,
    TrackPoint,
)
from football_ai.video.probe import VideoMetadata

ARTIFACT_FILENAMES: dict[str, str] = {
    "run_manifest": "run_manifest.json",
    "video_meta": "video_meta.json",
    "detections": "detections.jsonl",
    "tracks": "tracks.jsonl",
    "identities": "identities.json",
    "calibration": "calibration.json",
    "metrics_summary": "metrics_summary.json",
    "players_summary": "players_summary.csv",
    "heatmaps": "heatmaps/index.json",
    "report": "report.json",
    "report_html": "report.html",
    "quality_report": "quality_report.json",
    "quality_report_html": "quality_report.html",
    "standard_tracks": "standard_tracks.jsonl",
    "standard_tracks_meta": "standard_tracks_meta.json",
    "standard_tracks_csv": "standard_tracks.csv",
}


@dataclass(frozen=True)
class RunPaths:
    """Absolute paths of every contract file inside one run directory."""

    root: Path
    run_manifest: Path
    video_meta: Path
    detections: Path
    tracks: Path
    identities: Path
    calibration: Path
    metrics_summary: Path
    players_summary: Path
    heatmaps: Path
    report_json: Path
    report_html: Path
    quality_json: Path
    quality_html: Path
    standard_tracks: Path
    standard_tracks_meta: Path
    standard_tracks_csv: Path

    @classmethod
    def for_root(cls, root: Path) -> RunPaths:
        return cls(
            root=root,
            run_manifest=root / ARTIFACT_FILENAMES["run_manifest"],
            video_meta=root / ARTIFACT_FILENAMES["video_meta"],
            detections=root / ARTIFACT_FILENAMES["detections"],
            tracks=root / ARTIFACT_FILENAMES["tracks"],
            identities=root / ARTIFACT_FILENAMES["identities"],
            calibration=root / ARTIFACT_FILENAMES["calibration"],
            metrics_summary=root / ARTIFACT_FILENAMES["metrics_summary"],
            players_summary=root / ARTIFACT_FILENAMES["players_summary"],
            heatmaps=root / ARTIFACT_FILENAMES["heatmaps"],
            report_json=root / ARTIFACT_FILENAMES["report"],
            report_html=root / ARTIFACT_FILENAMES["report_html"],
            quality_json=root / ARTIFACT_FILENAMES["quality_report"],
            quality_html=root / ARTIFACT_FILENAMES["quality_report_html"],
            standard_tracks=root / ARTIFACT_FILENAMES["standard_tracks"],
            standard_tracks_meta=root / ARTIFACT_FILENAMES["standard_tracks_meta"],
            standard_tracks_csv=root / ARTIFACT_FILENAMES["standard_tracks_csv"],
        )

    def artifact_names(self) -> dict[str, str]:
        """Return contract keys mapped to file names relative to the run directory."""

        return dict(ARTIFACT_FILENAMES)


def prepare_run_dir(root: str | Path) -> RunPaths:
    """Create an empty run directory, refusing to mix two runs in one folder."""

    path = Path(root).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise RunError(
            f"Output path exists and is not a directory: {path}. "
            "Pass a new directory with --output."
        )
    if path.exists() and any(path.iterdir()):
        raise RunError(
            f"Output directory is not empty: {path}. "
            "Choose a new --output path so this run does not overwrite another one."
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RunError(f"Could not create the run directory {path}. ({exc})") from exc
    return RunPaths.for_root(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _write_json_text(path, payload)


def write_identities(path: Path, players: Iterable[Mapping[str, Any]]) -> None:
    """Write ``identities.json`` as a JSON list of canonical players."""

    _write_json_text(path, [dict(player) for player in players])


def _write_json_text(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    body = "" if not lines else "\n".join(lines) + "\n"
    path.write_text(body, encoding="utf-8")


@contextmanager
def jsonl_writer(path: Path) -> Iterator[Callable[[Mapping[str, Any]], None]]:
    """Write JSONL records incrementally so a long match is not buffered.

    The file is truncated when the writer opens. Each record is one UTF-8 line.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8")
    try:
        def write(record: Mapping[str, Any]) -> None:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()

        yield write
    finally:
        handle.close()


def read_jsonl(path: Path) -> list[Any]:
    records: list[Any] = []
    text = path.read_text(encoding="utf-8")
    if not text:
        return records
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {line_number} is not valid JSON.") from exc
    return records


def write_video_meta(path: Path, metadata: VideoMetadata) -> None:
    write_json(path, metadata.to_dict())


def write_run_manifest(path: Path, manifest: RunManifest) -> None:
    write_json(path, manifest.to_dict())


def write_detections(path: Path, detections: Iterable[Detection]) -> None:
    write_jsonl(path, (detection.to_dict() for detection in detections))


def write_tracks(path: Path, tracks: Iterable[TrackPoint]) -> None:
    write_jsonl(path, (track.to_dict() for track in tracks))


def write_metrics_summary(path: Path, summary: MetricsSummary) -> None:
    write_json(path, summary.to_dict())


def write_players_summary(path: Path, players: Iterable[PlayerSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAYER_SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for player in players:
            writer.writerow(player.to_csv_row())


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def initialize_summary_artifacts(paths: RunPaths) -> None:
    """Create empty detection/track logs and an initialized metrics summary.

    The detect stage replaces ``detections.jsonl`` when it runs. Empty JSONL
    files contain no rows. The CSV contains only the header. Metrics declare
    meter units and zero players.
    """

    write_detections(paths.detections, [])
    write_tracks(paths.tracks, [])
    write_identities(paths.identities, [])
    write_json(
        paths.calibration,
        {
            "schema_version": 1,
            "distance_unit": "m",
            "pitch_length_m": None,
            "pitch_width_m": None,
            "method": None,
            "shots": [],
            "notes": [
                "Pitch calibration has not run. Distance and speed stay null until a shot has a valid homography."
            ],
        },
    )
    write_json(
        paths.heatmaps,
        {
            "schema_version": 1,
            "plane": "pitch_meters",
            "distance_unit": "m",
            "heatmaps": [],
            "notes": ["Heatmaps have not been written. They lie on the calibrated pitch plane, not image pixels."],
        },
    )
    write_metrics_summary(paths.metrics_summary, MetricsSummary())
    write_players_summary(paths.players_summary, [])
