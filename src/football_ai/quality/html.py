"""Render ``quality_report.html`` as one local file.

The page leads with every quality rate and the warnings. It does not collapse
the match into a single score. Unknown jersey confidence and a noop recognizer
stay visible. Nothing on the page is loaded from the network.
"""

from __future__ import annotations

import html
from typing import Any, Mapping

_WARNING_LABELS = {
    "speed_caution": "速度提示",
    "short_supporting_path": "短支撑轨迹",
    "short_visible_track": "短可见轨迹",
    "calibration_invalid": "标定无效",
    "jersey_unknown": "号码未知",
}


def render_quality_html(report: Mapping[str, Any]) -> str:
    """Return a UTF-8 HTML document that can be opened from the run directory."""

    overview = report.get("overview") if isinstance(report.get("overview"), Mapping) else {}
    validity = _mapping(overview.get("calibration_validity"))
    coverage = _mapping(overview.get("coordinate_coverage"))
    jersey = _mapping(overview.get("jersey"))
    no_coord = _mapping(overview.get("no_coordinates"))
    short = _mapping(overview.get("short_track"))
    parts = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>单场数据质量报告 {_esc(_text(report.get('run_id')) or '')}</title>",
        "<style>",
        _CSS,
        "</style>",
        "</head>",
        "<body>",
        "<header>",
        "<h1>单场数据质量报告</h1>",
        "<p class=\"units\">未知留空，不会写成 0。没有米制坐标的时段是「无坐标」，不是推断轨迹，也不是画面外轨迹。</p>",
        "</header>",
        "<section class=\"meta\">",
        _row("运行", _text(report.get("run_id")) or "未知"),
        _row("分析窗", _window_text(_mapping(report.get("window")))),
        _row("坐标", _coordinate_text(_mapping(report.get("coordinate_system")))),
        _row("帧数来源", "tracks.jsonl 的记录条数，不用帧率乘时长"),
        "</section>",
        "<section>",
        "<h2>质量概览</h2>",
        "<p>下面分项列出，不合成一个总分。</p>",
        "<table>",
        "<thead><tr><th>指标</th><th>分子</th><th>分母</th><th>比值</th></tr></thead>",
        "<tbody>",
        _metric_row("标定有效率（镜头）", validity.get("shot")),
        _metric_row("标定有效率（帧）", validity.get("frame")),
        _metric_row("标定有效率（点）", validity.get("point")),
        _metric_row("真实坐标覆盖（全部）", coverage.get("overall")),
        _metric_row("真实坐标覆盖（球员）", coverage.get("players")),
        _metric_row("真实坐标覆盖（球）", coverage.get("ball")),
        _metric_row("速度提示", overview.get("speed_caution")),
        _metric_row("短支撑轨迹", short.get("short_supporting_path")),
        _metric_row("短可见轨迹", short.get("short_visible_track")),
        _metric_row("无坐标（点）", no_coord.get("point")),
        _metric_row("无坐标（帧）", no_coord.get("frame")),
        _metric_row("无坐标（球员）", no_coord.get("player")),
        "</tbody></table>",
        _jersey_block(jersey),
        "</section>",
        "<section>",
        "<h2>提示</h2>",
        _warnings_block(report.get("warnings")),
        "</section>",
        "<section>",
        "<h2>镜头与时间范围</h2>",
        "<p>镜头级有效只表示至少有一帧通过阈值。后面的无坐标时段仍然算在帧级和点级里。</p>",
        _shots_block(report.get("shots")),
        "</section>",
        "<section>",
        "<h2>球员</h2>",
        _players_block(report.get("players")),
        "</section>",
        "<section>",
        "<h2>足球</h2>",
        _balls_block(report.get("balls"), bool(report.get("project_ball"))),
        "</section>",
        "<section><h2>说明</h2><ul>",
    ]
    notes = report.get("notes") if isinstance(report.get("notes"), list) else []
    for note in notes:
        if isinstance(note, str) and note.strip():
            parts.append(f"<li>{_esc(note)}</li>")
    parts.append("</ul></section></body></html>\n")
    return "\n".join(parts)


def _jersey_block(jersey: Mapping[str, Any]) -> str:
    backend = _text(jersey.get("backend_used")) or "未知"
    average = jersey.get("average_confidence")
    status = jersey.get("status")
    if status == "not_run" or jersey.get("label"):
        body = (
            "<p class=\"unknown banner\">号码识别未运行 / 置信度未知。"
            f"后端：{_esc(backend)}。平均置信度留空，不会写成 0。"
            "jersey_votes 为 0 表示没有接受票，不是 0% 置信度。</p>"
        )
    else:
        body = (
            "<p>号码置信度已测量。"
            f"后端：{_esc(backend)}。平均置信度：{_esc(_plain_number(average))}。"
            "没有置信度的球员仍标为未知，不按 0 计入平均。</p>"
        )
    return body


def _warnings_block(warnings: Any) -> str:
    if not isinstance(warnings, list) or not warnings:
        return "<p>没有提示。</p>"
    parts = ["<ul class=\"warnings\">"]
    for warning in warnings:
        if not isinstance(warning, Mapping):
            continue
        kind = str(warning.get("type") or "")
        label = _WARNING_LABELS.get(kind, kind or "提示")
        bits = [f"<strong>{_esc(label)}</strong>"]
        player = _text(warning.get("player_key"))
        if player:
            bits.append(f"球员 {_esc(player)}")
        shot_id = warning.get("shot_id")
        if isinstance(shot_id, int) and not isinstance(shot_id, bool):
            bits.append(f"镜头 {shot_id}")
        bits.append("时间 " + _range_text(warning.get("time_range")))
        text = warning.get("text")
        if isinstance(text, str) and text.strip():
            bits.append(_esc(text))
        elif kind == "jersey_unknown":
            votes = warning.get("jersey_votes")
            vote_text = "未知" if votes is None else str(votes)
            bits.append(f"置信度未知，接受票 {vote_text}")
        css = "unknown" if kind == "jersey_unknown" else "caution"
        parts.append(f"<li class=\"{css}\">{' · '.join(bits)}</li>")
    parts.append("</ul>")
    return "".join(parts)


def _shots_block(shots: Any) -> str:
    if not isinstance(shots, list) or not shots:
        return "<p>没有镜头记录。镜头级比值未知，因为分母是 0。</p>"
    parts = ["<table>", "<thead><tr><th>镜头</th><th>有效</th><th>质量</th><th>原因</th><th>时间</th><th>坐标时段</th></tr></thead><tbody>"]
    for shot in shots:
        if not isinstance(shot, Mapping):
            continue
        valid = shot.get("valid")
        if valid is True:
            valid_text = "是"
            valid_class = ""
        elif valid is False:
            valid_text = "否"
            valid_class = "caution"
        else:
            valid_text = "未知"
            valid_class = "unknown"
        parts.append(
            "<tr>"
            f"<td>{_esc(_id_text(shot.get('shot_id')))}</td>"
            f"<td class=\"{valid_class}\">{valid_text}</td>"
            f"<td>{_esc(_plain_number(shot.get('quality')))}</td>"
            f"<td>{_esc(_text(shot.get('reason')) or '未知')}</td>"
            f"<td>{_esc(_shot_time(shot))}</td>"
            f"<td>{_spans_text(shot.get('spans'))}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")
    return "".join(parts)


def _players_block(players: Any) -> str:
    if not isinstance(players, list) or not players:
        return "<p>没有球员。</p>"
    headers = (
        "球员",
        "队伍",
        "号码",
        "号码置信度",
        "接受票",
        "出现帧",
        "标定帧",
        "标定覆盖",
        "距离 (m)",
        "最高速度 (m/s)",
        "冲刺次数",
        "无坐标",
        "短支撑",
        "速度提示",
    )
    parts = ["<table>", "<thead><tr>"]
    parts.extend(f"<th>{_esc(label)}</th>" for label in headers)
    parts.append("</tr></thead><tbody>")
    for player in players:
        if not isinstance(player, Mapping):
            continue
        parts.append(_player_row(player))
    parts.append("</tbody></table>")
    return "".join(parts)


def _player_row(player: Mapping[str, Any]) -> str:
    confidence = player.get("jersey_confidence")
    confidence_cell = (
        f'<td class="unknown">未知</td>'
        if confidence is None
        else f"<td class=\"num\">{_esc(_plain_number(confidence))}</td>"
    )
    caution = _text(player.get("speed_caution"))
    caution_cell = (
        f'<td class="caution">{_esc(caution)}</td>' if caution else "<td>未知</td>"
        if player.get("max_speed_mps") is None
        else "<td>—</td>"
    )
    team = player.get("team_id")
    team_text = "未知" if team is None else str(team)
    return (
        "<tr>"
        f"<td>{_esc(_text(player.get('player_key')) or '未知')}</td>"
        f"<td>{_esc(team_text)}</td>"
        f"<td>{_esc(_id_text(player.get('jersey_number')))}</td>"
        f"{confidence_cell}"
        f"<td class=\"num\">{_esc(_id_text(player.get('jersey_votes')))}</td>"
        f"<td class=\"num\">{_esc(_id_text(player.get('frames_seen')))}</td>"
        f"<td class=\"num\">{_esc(_id_text(player.get('calibrated_frames')))}</td>"
        f"<td class=\"num\">{_esc(_plain_number(player.get('calibration_coverage')))}</td>"
        f"<td class=\"num\">{_esc(_plain_number(player.get('distance_m')))}</td>"
        f"<td class=\"num\">{_esc(_plain_number(player.get('max_speed_mps')))}</td>"
        f"<td class=\"num\">{_esc(_id_text(player.get('sprint_count')))}</td>"
        f"<td>{_flag(player.get('no_coordinates'))}</td>"
        f"<td>{_flag(player.get('short_supporting_path'))}</td>"
        f"{caution_cell}"
        "</tr>"
    )


def _balls_block(balls: Any, project_ball: bool) -> str:
    if not project_ball:
        prefix = "<p>这次运行没有把足球投影到球场。足球不计入覆盖率；缺坐标时位置留空。</p>"
    else:
        prefix = "<p>足球没有 player_key。缺米制坐标时位置留空，不补 0。</p>"
    if not isinstance(balls, list) or not balls:
        return prefix + "<p>没有足球轨迹。</p>"
    parts = [
        prefix,
        "<table><thead><tr><th>实体</th><th>轨迹</th><th>出现帧</th><th>标定帧</th><th>覆盖</th><th>无坐标</th></tr></thead><tbody>",
    ]
    for ball in balls:
        if not isinstance(ball, Mapping):
            continue
        parts.append(
            "<tr>"
            f"<td>{_esc(_id_text(ball.get('entity_id')))}</td>"
            f"<td>{_esc(_id_text(ball.get('track_id')))}</td>"
            f"<td class=\"num\">{_esc(_id_text(ball.get('frames_seen')))}</td>"
            f"<td class=\"num\">{_esc(_id_text(ball.get('calibrated_frames')))}</td>"
            f"<td class=\"num\">{_esc(_plain_number(ball.get('calibration_coverage')))}</td>"
            f"<td>{_flag(ball.get('no_coordinates'))}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")
    return "".join(parts)


def _metric_row(label: str, block: Any) -> str:
    ratio = _mapping(block)
    value = ratio.get("ratio")
    css = "unknown" if value is None else "num"
    return (
        "<tr>"
        f"<td>{_esc(label)}</td>"
        f"<td class=\"num\">{_esc(_count_text(ratio.get('numerator')))}</td>"
        f"<td class=\"num\">{_esc(_count_text(ratio.get('denominator')))}</td>"
        f"<td class=\"{css}\">{_esc(_plain_number(value))}</td>"
        "</tr>"
    )


def _window_text(window: Mapping[str, Any]) -> str:
    if not window:
        return "未知"
    start = _plain_number(window.get("start_sec"))
    duration = _plain_number(window.get("effective_duration_sec"))
    return f"起点 {start} s，有效 {duration} s"


def _coordinate_text(system: Mapping[str, Any]) -> str:
    center = system.get("standard_center_m")
    center_text = "(52.5, 34)"
    if isinstance(center, list) and len(center) == 2:
        center_text = f"({_plain_number(center[0])}, {_plain_number(center[1])})"
    return (
        "原点是近端边线与左侧球门线的交点。105 × 68 m 的 FIFA 风格球场中心是 "
        f"{center_text}。这不是 SkillCorner 的球场中心原点，本阶段不转换坐标。"
    )


def _shot_time(shot: Mapping[str, Any]) -> str:
    start = shot.get("start_timestamp_sec")
    end = shot.get("end_timestamp_sec")
    frame_start = shot.get("frame_start")
    frame_end = shot.get("frame_end")
    if start is None and frame_start is None:
        return "未知"
    return (
        f"{_plain_number(start)}–{_plain_number(end)} s"
        f"（帧 {_id_text(frame_start)}–{_id_text(frame_end)}）"
    )


def _spans_text(spans: Any) -> str:
    if not isinstance(spans, list) or not spans:
        return "未知"
    parts: list[str] = []
    for span in spans:
        if not isinstance(span, Mapping):
            continue
        kind = "有坐标" if span.get("kind") == "with_meter_coordinates" else "无坐标"
        parts.append(
            f"{kind} {_plain_number(span.get('start_timestamp_sec'))}–"
            f"{_plain_number(span.get('end_timestamp_sec'))} s"
            f"（帧 {_id_text(span.get('frame_start'))}–{_id_text(span.get('frame_end'))}）"
        )
    return "<br>".join(_esc(part) for part in parts) if parts else "未知"


def _range_text(value: Any) -> str:
    if not isinstance(value, Mapping):
        return "未知"
    start = value.get("start_timestamp_sec")
    end = value.get("end_timestamp_sec")
    if start is None and end is None and value.get("frame_start") is None:
        return "未知"
    return f"{_plain_number(start)}–{_plain_number(end)} s"


def _flag(value: Any) -> str:
    if value is True:
        return "是"
    if value is False:
        return "否"
    return "<span class=\"unknown\">未知</span>"


def _count_text(value: Any) -> str:
    if value is None:
        return "未知"
    if isinstance(value, bool):
        return "未知"
    if isinstance(value, int):
        return str(value)
    return "未知"


def _id_text(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "未知"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "未知"


def _plain_number(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "未知"
    if isinstance(value, str):
        return "未知"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = f"{value:.6f}".rstrip("0").rstrip(".")
        return text if text else "0"
    return "未知"


def _text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    return {}


def _row(label: str, value: str) -> str:
    return f"<p><span>{_esc(label)}</span>{_esc(value)}</p>"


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
.meta span { display: inline-block; min-width: 8rem; color: #57534e; }
table { width: 100%; border-collapse: collapse; background: #fff; }
th, td { border-bottom: 1px solid #e7e5e4; padding: 8px; vertical-align: top; text-align: left; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.caution { color: #9a3412; }
.unknown { background: #fef3c7; color: #92400e; }
.banner { border: 1px solid #f59e0b; border-radius: 8px; padding: 12px 14px; }
.warnings { padding-left: 1.2rem; }
"""
