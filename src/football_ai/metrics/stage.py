"""Metrics stage: distance, speed, sprints, and pitch-plane heatmaps.

Players are grouped by ``player_key`` when jersey OCR produced one, otherwise
by ``entity_id``. Different people are not stitched together. Samples without
pitch coordinates, and jumps across a shot cut, a calibration gap, or an
impossible single step, are not displacement. The report stage reads this
summary and does not recompute it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from football_ai.calibration.pitch import pitch_model
from football_ai.calibration.stage import load_track_rows
from football_ai.config import MetricsConfig, RunConfig
from football_ai.errors import CalibrationError, MetricsError
from football_ai.io import write_json, write_metrics_summary, write_players_summary
from football_ai.metrics.annotate import ANNOTATED_PITCH_NAME
from football_ai.metrics.heatmap import accumulate, colorize, flat_counts, scale_image, write_png
from football_ai.metrics.running import RunningTotals, samples_from_rows, summarize
from football_ai.pipeline import StageOutcome
from football_ai.schemas import STATUS_SUCCEEDED, MetricsSummary

WriterFactory = Callable[[Any], Any]


class MetricsStage:
    """Fill the meter summary, the player CSV, and pitch-plane heatmaps."""

    name = "metrics"

    def __init__(self, *, annotated_writer_factory: WriterFactory | None = None) -> None:
        self._annotated_writer_factory = annotated_writer_factory or build_annotated_writer

    def is_enabled(self, config: RunConfig) -> bool:
        return config.stages.is_enabled(self.name)

    def run(self, context: Any) -> StageOutcome:
        settings = context.config.metrics
        try:
            rows = load_track_rows(context.paths.tracks)
        except CalibrationError as exc:
            raise MetricsError(str(exc)) from exc
        samples = samples_from_rows(rows)
        totals = summarize(samples, settings)
        model = pitch_model(context.config.calibration.pitch_length_m, context.config.calibration.pitch_width_m)
        write_metrics_summary(
            context.paths.metrics_summary,
            MetricsSummary(players=tuple(item.summary for item in totals), notes=_notes(settings)),
        )
        write_players_summary(context.paths.players_summary, (item.summary for item in totals))
        written = _write_heatmaps(context.paths.root, context.paths.heatmaps, totals, settings, model)
        heatmap_pngs = [path for path in written if path.endswith(".png")]

        annotated_name: str | None = None
        if settings.save_annotated_video and rows:
            writer = self._annotated_writer_factory(context)
            try:
                for row in rows:
                    writer.write(_dots(row))
            finally:
                close = getattr(writer, "close", None)
                if callable(close):
                    close()
            annotated_name = ANNOTATED_PITCH_NAME

        calibrated = sum(1 for sample in samples if sample.calibrated)
        metrics = {
            "players_scored": len(totals),
            "total_calibrated_distance_samples": calibrated,
            "heatmaps_written": len(heatmap_pngs),
            "annotated_video": annotated_name,
            "heatmap_files": written,
        }
        message = (
            "Running metrics completed: "
            f"{metrics['players_scored']} players, "
            f"{metrics['total_calibrated_distance_samples']} calibrated samples, "
            f"{metrics['heatmaps_written']} heatmaps."
        )
        if annotated_name is not None:
            message += f" Annotated preview: {annotated_name}."
        return StageOutcome(status=STATUS_SUCCEEDED, message=message, metrics=metrics)


def build_annotated_writer(context: Any) -> Any:
    from football_ai.metrics.annotate import Cv2PitchWriter

    stride = context.config.detection.frame_stride
    fps = context.metadata.fps / stride if stride else context.metadata.fps
    return Cv2PitchWriter(
        context.paths.root / ANNOTATED_PITCH_NAME,
        fps=fps,
        length_m=context.config.calibration.pitch_length_m,
        width_m=context.config.calibration.pitch_width_m,
    )


def _notes(settings: MetricsConfig) -> tuple[str, ...]:
    return (
        "Distance and speed are meters and meters per second on the calibrated pitch plane.",
        "Only samples with both pitch_x_m and pitch_y_m are used. "
        "A shot cut, a calibration gap, a missing position, or a single step faster than "
        f"{settings.max_step_speed_mps:g} m/s breaks the path and is not counted as displacement. "
        "If no valid step remains, distance and max speed stay null rather than 0.",
        (
            "Positions are smoothed with a Savitzky-Golay filter "
            f"(window {settings.smooth_window}, polynomial order {settings.smooth_polyorder}) "
            "before distance, speed, and sprint decisions. "
            "A shorter track uses a shorter odd window, or the raw samples when that window cannot be formed."
        ),
        (
            f"A sprint is speed >= {settings.sprint_speed_mps} m/s for at least "
            f"{settings.sprint_min_duration_sec} s. Missing or uncalibrated samples do not create a sprint."
        ),
        "Heatmap grids are occupancy on the pitch plane. Row 0 is y = 0, the near touchline. "
        "PNG files are flipped so the far touchline is at the top and are smoothed for display only.",
        "A player with no calibrated path has null distance, speed, and sprint fields rather than zeros.",
        "sprint_duration_sec is the summed duration of accepted sprints, in seconds. "
        "It is null when distance is null, and 0 when the player was measured but did not sprint.",
    )


def _write_heatmaps(
    root: Any,
    index_path: Any,
    totals: Sequence[RunningTotals],
    settings: MetricsConfig,
    model: Any,
) -> list[str]:
    directory = root / "heatmaps"
    directory.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    grids: dict[str, list[int]] = {}
    files: list[str] = []

    def store(name: str, points: list[tuple[float, float]], extra: dict[str, Any]) -> None:
        grid = accumulate(
            points,
            length_m=model.length_m,
            width_m=model.width_m,
            bins_x=settings.heatmap_bins_x,
            bins_y=settings.heatmap_bins_y,
        )
        picture = scale_image(colorize(grid, settings.heatmap_sigma_bins, model), settings.heatmap_scale)
        relative = f"heatmaps/{name}.png"
        write_png(root / relative, picture)
        grids[name] = flat_counts(grid)
        files.append(relative)
        entries.append({"name": name, "path": relative, "samples": int(grid.sum()), **extra})

    all_points = [point for item in totals for point in item.points_m]
    store("overview", all_points, {"kind": "overview"})
    for team_id in (0, 1):
        team_points = [point for item in totals if item.team_id == team_id for point in item.points_m]
        if team_points:
            store(f"team_{team_id}", team_points, {"kind": "team", "team_id": team_id})
    for item in totals:
        label = item.summary.player_key or f"entity_{item.summary.entity_id}"
        store(
            f"player_{_token(label)}",
            list(item.points_m),
            {
                "kind": "player",
                "player_key": item.summary.player_key,
                "entity_id": item.summary.entity_id,
                "track_id": item.summary.track_id,
            },
        )
    write_json(
        directory / "grids.json",
        {
            "schema_version": 1,
            "plane": "pitch_meters",
            "distance_unit": "m",
            "pitch_length_m": model.length_m,
            "pitch_width_m": model.width_m,
            "bins_x": settings.heatmap_bins_x,
            "bins_y": settings.heatmap_bins_y,
            "row_order": "row 0 is y = 0 (near touchline); index = y_bin * bins_x + x_bin",
            "counts": grids,
        },
    )
    files.append("heatmaps/grids.json")
    write_json(
        index_path,
        {
            "schema_version": 1,
            "plane": "pitch_meters",
            "distance_unit": "m",
            "pitch_length_m": model.length_m,
            "pitch_width_m": model.width_m,
            "bins_x": settings.heatmap_bins_x,
            "bins_y": settings.heatmap_bins_y,
            "grid": "heatmaps/grids.json",
            "heatmaps": entries,
            "notes": [
                "Heatmaps lie on the calibrated pitch plane in meters, not the uncalibrated pixel plane."
            ],
        },
    )
    return files


def _dots(row: dict[str, Any]) -> list[tuple[float, float, int | None]]:
    dots: list[tuple[float, float, int | None]] = []
    for track in row["tracks"]:
        if track.get("class_name") not in {"player", "goalkeeper"}:
            continue
        x_m = track.get("pitch_x_m")
        y_m = track.get("pitch_y_m")
        if not isinstance(x_m, (int, float)) or not isinstance(y_m, (int, float)):
            continue
        if isinstance(x_m, bool) or isinstance(y_m, bool):
            continue
        team = track.get("team_id")
        team_id = team if isinstance(team, int) and not isinstance(team, bool) else None
        dots.append((float(x_m), float(y_m), team_id))
    return dots


def _token(value: str) -> str:
    cleaned = []
    for character in value:
        if character.isascii() and (character.isalnum() or character in "-_"):
            cleaned.append(character)
        else:
            cleaned.append("_")
    token = "".join(cleaned).strip("_")
    return token[:80] or "player"
