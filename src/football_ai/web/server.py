"""Local workbench HTTP app.

Starlette and Jinja2 are imported here, not from the analysis pipeline.
The pages list finished runs. They do not start a job or rewrite artifacts.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from football_ai.errors import MissingWebDependencyError
from football_ai.web.discovery import (
    RunRecord,
    WorkspaceScan,
    discover_runs,
    export_label,
    find_run,
    quality_label,
    sampling_label,
    stage_status_label,
    video_fps_label,
    window_label,
)
from football_ai.web.files import resolve_download
from football_ai.web.quality_view import load_quality_report

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

NAV: tuple[dict[str, object], ...] = (
    {"key": "home", "href": "/", "label": "首页", "later": False},
    {"key": "library", "href": "/library", "label": "比赛库", "later": False},
    {"key": "analyze", "href": "/analyze", "label": "分析工作台", "later": True},
    {"key": "jobs", "href": "/jobs", "label": "任务", "later": True},
    {"key": "results", "href": "/results", "label": "比赛结果", "later": True},
    {"key": "quality", "href": "/quality", "label": "数据质量", "later": False},
    {"key": "export", "href": "/export", "label": "数据导出", "later": False},
    {"key": "clubs", "href": "/clubs", "label": "俱乐部", "later": True},
)

PLACEHOLDERS: dict[str, dict[str, str]] = {
    "analyze": {
        "title": "分析工作台",
        "eyebrow": "即将推出",
        "lead": "选择一部转播视频，设置参数，然后启动这台电脑上已有的分析引擎。",
    },
    "jobs": {
        "title": "任务",
        "eyebrow": "即将推出",
        "lead": "查看分析进度、日志和失败原因。",
    },
    "results": {
        "title": "比赛结果",
        "eyebrow": "即将推出",
        "lead": "查看球场轨迹、跑动数据、热力图和标注视频。",
    },
    "clubs": {
        "title": "俱乐部",
        "eyebrow": "即将推出",
        "lead": "管理俱乐部、球队和名单。",
    },
}


def create_app(workspace: Path):
    """Build the Starlette app for one workspace directory."""

    from starlette.applications import Starlette
    from starlette.exceptions import HTTPException
    from starlette.requests import Request
    from starlette.routing import Route
    from starlette.templating import Jinja2Templates

    templates = Jinja2Templates(directory=str(TEMPLATE_DIR))
    root = workspace.expanduser()

    def render(request: Request, name: str, active: str, status_code: int = 200, **context):
        context["active"] = active
        context["nav"] = NAV
        return templates.TemplateResponse(request, name, context, status_code=status_code)

    async def homepage(request: Request):
        scan = discover_runs(root)
        recent = [run_view(run) for run in scan.runs[:5]]
        return render(
            request,
            "home.html",
            "home",
            title="比赛工作台",
            eyebrow="本机",
            workspace=str(scan.root),
            problem=_problem(scan),
            summary=_summary(scan),
            recent=recent,
            hidden_runs=max(len(scan.runs) - len(recent), 0),
        )

    async def library(request: Request):
        scan = discover_runs(root)
        return render(
            request,
            "library.html",
            "library",
            title="比赛库",
            eyebrow="比赛库",
            workspace=str(scan.root),
            problem=_problem(scan),
            runs=[run_view(run) for run in scan.runs],
        )

    async def quality(request: Request):
        scan = discover_runs(root)
        return render(
            request,
            "quality.html",
            "quality",
            title="数据质量",
            eyebrow="已有报告",
            workspace=str(scan.root),
            problem=_problem(scan),
            runs=[run_view(run) for run in scan.runs],
        )

    async def quality_detail(request: Request):
        scan = discover_runs(root)
        run = find_run(scan, request.query_params.get("path"))
        if run is None:
            raise HTTPException(status_code=404)
        view = run_view(run)
        report = load_quality_report(run_directory(scan.root, run) / "quality_report.json")
        return render(
            request,
            "quality_run.html",
            "quality",
            title=view["run_id"],
            eyebrow="数据质量",
            workspace=str(scan.root),
            run=view,
            report=report,
        )

    async def export_page(request: Request):
        scan = discover_runs(root)
        return render(
            request,
            "export.html",
            "export",
            title="数据导出",
            eyebrow="已有文件",
            workspace=str(scan.root),
            problem=_problem(scan),
            runs=[run_view(run) for run in scan.runs],
        )

    async def download(request: Request):
        from starlette.responses import FileResponse

        scan = discover_runs(root)
        run = find_run(scan, request.query_params.get("path"))
        if run is None:
            raise HTTPException(status_code=404)
        resolved = resolve_download(run_directory(scan.root, run), request.query_params.get("name") or "")
        if resolved is None:
            raise HTTPException(status_code=404)
        path, media_type, disposition = resolved
        return FileResponse(
            path,
            media_type=media_type,
            filename=path.name,
            content_disposition_type=disposition,
        )

    async def run_detail(request: Request):
        scan = discover_runs(root)
        run = find_run(scan, request.query_params.get("path"))
        if run is None:
            raise HTTPException(status_code=404)
        return render(
            request,
            "run.html",
            "library",
            title=run.run_id or "运行",
            eyebrow="运行",
            workspace=str(scan.root),
            run=run_view(run),
        )

    def placeholder(key: str):
        page = PLACEHOLDERS[key]

        async def endpoint(request: Request):
            return render(request, "placeholder.html", key, **page)

        return endpoint

    async def not_found(request: Request, exc: HTTPException):
        kind = _not_found_kind(request.url.path)
        titles = {"run": "没有这场运行", "file": "没有这个文件", "page": "没有这个页面"}
        return render(
            request,
            "not_found.html",
            "",
            status_code=exc.status_code,
            title=titles[kind],
            eyebrow="404",
            missing_kind=kind,
        )

    routes = [
        Route("/", homepage),
        Route("/library", library),
        Route("/library/view", run_detail),
        Route("/analyze", placeholder("analyze")),
        Route("/jobs", placeholder("jobs")),
        Route("/results", placeholder("results")),
        Route("/quality", quality),
        Route("/quality/view", quality_detail),
        Route("/export", export_page),
        Route("/files", download),
        Route("/clubs", placeholder("clubs")),
    ]
    app = Starlette(routes=routes, exception_handlers={404: not_found})
    app.state.workspace = root
    return app


def serve_local_site(workspace: Path, host: str, port: int) -> None:
    """Bind the workbench until the process is stopped."""

    try:
        import uvicorn
    except ImportError as exc:
        raise MissingWebDependencyError() from exc
    try:
        app = create_app(workspace)
    except ImportError as exc:
        raise MissingWebDependencyError() from exc
    uvicorn.run(app, host=host, port=port, log_level="info")


def run_href(relative_path: str) -> str:
    return "/library/view?path=" + quote(relative_path, safe="")


def quality_href(relative_path: str) -> str:
    return "/quality/view?path=" + quote(relative_path, safe="")


def file_href(relative_path: str, name: str) -> str:
    return "/files?path=" + quote(relative_path, safe="") + "&name=" + quote(name, safe="")


def run_directory(workspace: Path, run: RunRecord) -> Path:
    if run.relative_path == ".":
        return workspace
    return workspace / Path(run.relative_path)


def run_view(run: RunRecord) -> dict[str, object]:
    """Template fields. Missing text is already the word 未知, never a fake zero."""

    flags = run.artifacts
    checklist = (
        ("quality_report.json", flags.quality_json),
        ("quality_report.html", flags.quality_html),
        ("standard_tracks.jsonl", flags.standard_tracks_jsonl),
        ("standard_tracks_meta.json", flags.standard_tracks_meta),
        ("standard_tracks.csv", flags.standard_tracks_csv),
        ("report.json", flags.report_json),
        ("report.html", flags.report_html),
        ("tracks.jsonl", flags.tracks_jsonl),
        ("video_meta.json", flags.video_meta),
        ("metrics_summary.json", flags.metrics_summary),
        ("players_summary.csv", flags.players_summary),
        ("heatmaps/index.json", flags.heatmaps_index),
    )
    return {
        "href": run_href(run.relative_path),
        "relative_path": run.relative_path,
        "directory_name": run.directory_name,
        "manifest_readable": run.manifest_readable,
        "run_id": run.run_id or "未知",
        "created_at": run.created_at or "未知",
        "version": run.football_ai_version or "未知",
        "video_filename": run.video_filename or "未知",
        "window": window_label(run),
        "sampling": sampling_label(run),
        "quality": quality_label(flags),
        "quality_kind": _pill_kind(quality_label(flags)),
        "quality_href": quality_href(run.relative_path) if flags.quality_json else None,
        "quality_files": _named_files(
            run.relative_path,
            (
                ("quality_report.json", "下载 JSON", flags.quality_json),
                ("quality_report.html", "打开 HTML", flags.quality_html),
            ),
        ),
        "export": export_label(flags),
        "export_kind": _pill_kind(export_label(flags)),
        "has_openable": bool(
            flags.quality_json
            or flags.quality_html
            or flags.standard_tracks_jsonl
            or flags.standard_tracks_meta
            or flags.standard_tracks_csv
        ),
        "export_files": _named_files(
            run.relative_path,
            (
                ("standard_tracks.jsonl", "下载 JSONL", flags.standard_tracks_jsonl),
                ("standard_tracks_meta.json", "下载元数据", flags.standard_tracks_meta),
                ("standard_tracks.csv", "下载 CSV", flags.standard_tracks_csv),
            ),
            keep_missing=True,
        ),
        "video_fps": video_fps_label(run),
        "stages": [
            {"name": name, "status": stage_status_label(status)}
            for name, status in run.stages
        ],
        "checklist": [
            {"name": name, "present": "已有" if present else "未生成", "kind": "ok" if present else "no"}
            for name, present in checklist
        ],
        "annotated": list(flags.annotated),
    }


def _summary(scan: WorkspaceScan) -> dict[str, int | None]:
    if not scan.exists or not scan.is_directory:
        return {"runs": None, "quality": None, "export": None}
    return {
        "runs": len(scan.runs),
        "quality": sum(1 for run in scan.runs if run.artifacts.quality_present),
        "export": sum(1 for run in scan.runs if run.artifacts.export_complete),
    }


def _problem(scan: WorkspaceScan) -> str | None:
    if not scan.exists:
        return "missing"
    if not scan.is_directory:
        return "not_directory"
    return None


def _named_files(
    relative_path: str,
    specs: tuple[tuple[str, str, bool], ...],
    *,
    keep_missing: bool = False,
) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = []
    for name, label, present in specs:
        if not present and not keep_missing:
            continue
        rows.append(
            {
                "name": name,
                "label": label,
                "href": file_href(relative_path, name) if present else None,
            }
        )
    return rows


def _not_found_kind(path: str) -> str:
    cleaned = path.rstrip("/") or "/"
    if cleaned == "/files":
        return "file"
    if cleaned in {"/library/view", "/quality/view"}:
        return "run"
    return "page"


def _pill_kind(label: str) -> str:
    if label == "已有":
        return "ok"
    if label == "部分文件已有":
        return "part"
    return "no"
