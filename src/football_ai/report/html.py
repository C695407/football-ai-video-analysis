"""Render ``report.html`` as one local file.

Images are relative links to heatmaps already written beside the report.
The page does not call a server and does not load a remote script or font.
"""

from __future__ import annotations

import html

from football_ai.schemas import MatchReport, ReportHeatmap, ReportPlayer

_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("player", "球员", False),
    ("team", "队伍", False),
    ("jersey_number", "号码", False),
    ("entity_ids", "实体", False),
    ("frames_seen", "出现帧", True),
    ("calibration_coverage", "标定覆盖", True),
    ("distance_m", "距离 (m)", True),
    ("max_speed_mps", "最高速度 (m/s)", True),
    ("sprint_count", "冲刺次数", True),
    ("sprint_distance_m", "冲刺距离 (m)", True),
    ("sprint_duration_sec", "冲刺时长 (s)", True),
    ("speed_caution", "速度提示", False),
    ("heatmap", "热力图", False),
)


def render_html(report: MatchReport) -> str:
    """Return a UTF-8 HTML document that can be opened from the run directory."""

    window = report.window
    if window.duration_sec is None:
        requested = "直到视频结束"
    else:
        requested = _format_number(window.duration_sec) + " s"
    caution_count = sum(1 for player in report.players if player.speed_caution)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN">',
        "<head>",
        '<meta charset="utf-8">',
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        f"<title>比赛数据报告 {_esc(report.run_id)}</title>",
        "<style>",
        _CSS,
        "</style>",
        "</head>",
        "<body>",
        "<header>",
        "<h1>比赛数据报告</h1>",
        "<p class=\"units\">距离单位：m。速度单位：m/s。未标定球员的距离、速度和冲刺留空，不是 0。</p>",
        "</header>",
        "<section class=\"meta\">",
        _row("运行", report.run_id),
        _row("视频", report.video_path),
        _row(
            "画面",
            f"{report.video_width}×{report.video_height}，{_format_number(report.video_fps)} fps，"
            f"时长 {_format_number(report.video_duration_sec)} s",
        ),
        _row(
            "分析窗",
            f"起点 {_format_number(window.start_sec)} s，请求 {requested}，"
            f"有效 {_format_number(window.effective_duration_sec)} s",
        ),
        _row(
            "球场",
            "—"
            if report.pitch_length_m is None or report.pitch_width_m is None
            else f"{_format_number(report.pitch_length_m)} m × {_format_number(report.pitch_width_m)} m",
        ),
        "</section>",
        "<section class=\"totals\">",
        _card("球员", str(report.totals.player_count)),
        _card("有距离", str(report.totals.players_with_distance)),
        _card("无米制轨迹", str(report.totals.players_without_distance)),
        _card("总距离", _metric(report.totals.distance_m, "m")),
        _card("最高速度", _metric(report.totals.max_speed_mps, "m/s")),
        _card("冲刺", _metric(report.totals.sprint_count, "")),
        _card("冲刺距离", _metric(report.totals.sprint_distance_m, "m")),
        _card(
            "已标定镜头",
            f"{report.calibration.shots_calibrated} / {report.calibration.shots_evaluated}",
        ),
        _card(
            "已标定点 / 留空点",
            f"{report.calibration.points_calibrated} / {report.calibration.points_left_null}",
        ),
        "</section>",
    ]
    if report.totals.max_speed_caution:
        parts.append(f"<p class=\"caution\">{_esc(report.totals.max_speed_caution)}</p>")
    elif caution_count:
        parts.append(
            f"<p class=\"caution\">有 {caution_count} 名球员的最高速度来自较短或样本较少的标定轨迹。"
            "数值仍照实列出，但不作为可靠的比赛结论。</p>"
        )
    parts.extend(
        [
            "<section>",
            "<h2>球员</h2>",
            "<table id=\"players\">",
            "<thead><tr>",
        ]
    )
    for index, (key, label, numeric) in enumerate(_COLUMNS):
        kind = "num" if numeric else "text"
        parts.append(
            f"<th><button type=\"button\" data-col=\"{index}\" data-kind=\"{kind}\">{_esc(label)}</button></th>"
        )
    parts.append("</tr></thead><tbody>")
    for player in report.players:
        parts.append(_player_row(player))
    parts.append("</tbody></table></section>")
    parts.append("<section><h2>热力图</h2>")
    if report.heatmaps:
        parts.append("<div class=\"gallery\">")
        for heatmap in report.heatmaps:
            parts.append(_figure(heatmap))
        parts.append("</div>")
    else:
        parts.append("<p>这次运行没有可显示的热力图。</p>")
    parts.append("</section><section><h2>说明</h2><ul>")
    for note in report.notes:
        parts.append(f"<li>{_esc(note)}</li>")
    parts.append("</ul></section>")
    parts.append("<script>")
    parts.append(_SCRIPT)
    parts.append("</script></body></html>\n")
    return "\n".join(parts)


def _player_row(player: ReportPlayer) -> str:
    identity = player.player_key or (f"E{player.entity_ids[0]}" if player.entity_ids else f"T{player.track_id}")
    entities = ", ".join(str(value) for value in player.entity_ids) or "—"
    coverage = "—"
    coverage_value = ""
    if player.frames_seen is not None and player.calibration_coverage is not None:
        coverage = (
            f"{player.calibrated_frames}/{player.frames_seen}"
            f" ({_format_number(player.calibration_coverage)})"
        )
        coverage_value = _data_number(player.calibration_coverage)
    heatmap = "—"
    if player.heatmap:
        href = _esc(player.heatmap)
        heatmap = f'<a href="{href}">{href}</a>'
    cells = {
        "player": (identity, identity),
        "team": (player.team or "—", player.team or ""),
        "jersey_number": (player.jersey_number or "—", player.jersey_number or ""),
        "entity_ids": (entities, "" if entities == "—" else entities),
        "frames_seen": (_format_count(player.frames_seen), _data_number(player.frames_seen)),
        "calibration_coverage": (coverage, coverage_value),
        "distance_m": (_format_number(player.distance_m), _data_number(player.distance_m)),
        "max_speed_mps": (_format_number(player.max_speed_mps), _data_number(player.max_speed_mps)),
        "sprint_count": (_format_count(player.sprint_count), _data_number(player.sprint_count)),
        "sprint_distance_m": (
            _format_number(player.sprint_distance_m),
            _data_number(player.sprint_distance_m),
        ),
        "sprint_duration_sec": (
            _format_number(player.sprint_duration_sec),
            _data_number(player.sprint_duration_sec),
        ),
        "speed_caution": (player.speed_caution or "—", "1" if player.speed_caution else ""),
        "heatmap": (heatmap, player.heatmap or ""),
    }
    rendered = [f"<tr data-player=\"{_esc(identity)}\">"]
    for key, _label, numeric in _COLUMNS:
        text, value = cells[key]
        css = "num" if numeric else "text"
        if key == "speed_caution" and player.speed_caution:
            css += " caution"
        body = text if key == "heatmap" else _esc(text)
        rendered.append(
            f'<td class="{css}" data-field="{key}" data-value="{_esc(value)}">{body}</td>'
        )
    rendered.append("</tr>")
    return "".join(rendered)


def _figure(heatmap: ReportHeatmap) -> str:
    caption = heatmap.name
    if heatmap.player_key:
        caption = f"{caption} · {heatmap.player_key}"
    href = _esc(heatmap.path)
    return (
        "<figure>"
        f'<img src="{href}" alt="{_esc(caption)}">'
        f"<figcaption>{_esc(caption)} · {href}</figcaption>"
        "</figure>"
    )


def _row(label: str, value: str) -> str:
    return f"<p><span>{_esc(label)}</span>{_esc(value)}</p>"


def _card(label: str, value: str) -> str:
    return f"<article><span>{_esc(label)}</span><strong>{_esc(value)}</strong></article>"


def _metric(value: float | int | None, unit: str) -> str:
    if value is None:
        return "—"
    text = _format_number(value) if isinstance(value, float) else str(value)
    return f"{text} {unit}".strip()


def _format_count(value: int | None) -> str:
    if value is None:
        return "—"
    return str(value)


def _format_number(value: float | int | None) -> str:
    if value is None:
        return "—"
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text if text else "0"


def _data_number(value: float | int | None) -> str:
    if value is None:
        return ""
    return _format_number(value)


def _esc(value: str) -> str:
    return html.escape(value, quote=True)


_CSS = """
:root { color-scheme: light; }
body { margin: 0; font-family: "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif;
  background: #f4f1ea; color: #1c1917; }
header, section { margin: 0 auto; max-width: 1100px; padding: 16px 20px; }
h1 { margin: 0 0 8px; font-size: 1.6rem; }
h2 { margin: 0 0 12px; font-size: 1.15rem; }
.units, .meta p, li { line-height: 1.5; }
.meta p { margin: 4px 0; }
.meta span, article span { display: inline-block; min-width: 8rem; color: #57534e; }
.totals { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; }
article { background: #fff; border: 1px solid #e7e5e4; border-radius: 8px; padding: 10px 12px; }
article span { display: block; min-width: 0; font-size: 0.85rem; }
article strong { font-size: 1.15rem; }
table { width: 100%; border-collapse: collapse; background: #fff; }
th, td { border-bottom: 1px solid #e7e5e4; padding: 8px; vertical-align: top; text-align: left; }
th button { font: inherit; background: none; border: 0; padding: 0; cursor: pointer; color: #44403c; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.caution { color: #9a3412; }
.gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
figure { margin: 0; background: #fff; border: 1px solid #e7e5e4; border-radius: 8px; padding: 8px; }
img { width: 100%; height: auto; background: #14532d; }
figcaption { margin-top: 6px; color: #44403c; font-size: 0.9rem; }
"""

_SCRIPT = """
document.querySelectorAll("th button").forEach((button) => {
  button.addEventListener("click", () => {
    const table = document.getElementById("players");
    const body = table.tBodies[0];
    const index = Number(button.dataset.col);
    const numeric = button.dataset.kind === "num";
    const dir = table.dataset.sortCol === String(index) && table.dataset.sortDir === "asc" ? "desc" : "asc";
    const rows = Array.from(body.rows);
    rows.sort((a, b) => {
      const av = a.cells[index].dataset.value || "";
      const bv = b.cells[index].dataset.value || "";
      if ((av === "") !== (bv === "")) return av === "" ? 1 : -1;
      if (numeric) {
        const delta = Number(av) - Number(bv);
        return dir === "asc" ? delta : -delta;
      }
      return dir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
    });
    rows.forEach((row) => body.appendChild(row));
    table.dataset.sortCol = String(index);
    table.dataset.sortDir = dir;
  });
});
"""
