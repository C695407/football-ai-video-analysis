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

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

NAV: tuple[dict[str, object], ...] = (
    {"key": "home", "href": "/", "label": "首页", "later": False},
    {"key": "library", "href": "/library", "label": "比赛库", "later": False},
    {"key": "analyze", "href": "/analyze", "label": "分析工作台", "later": True},
    {"key": "jobs", "href": "/jobs", "label": "任务", "later": True},
    {"key": "results", "href": "/results", "label": "比赛结果", "later": True},
    {"key": "quality", "href": "/quality", "label": "数据质量", "later": True},
    {"key": "export", "href": "/export", "label": "数据导出", "later": True},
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
    "quality": {
        "title": "数据质量",
        "eyebrow": "即将推出",
        "lead": "在页面里打开已经生成的质量报告。",
    },
    "export": {
        "title": "数据导出",
        "eyebrow": "即将推出",
        "lead": "下载 JSONL、CSV 和元数据。",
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
        missing_run = request.url.path.rstrip("/") == "/library/view"
        return render(
            request,
            "not_found.html",
            "",
            status_code=exc.status_code,
            title="没有这场运行" if missing_run else "没有这个页面",
            eyebrow="404",
            missing_run=missing_run,
        )

    routes = [
        Route("/", homepage),
        Route("/library", library),
        Route("/library/view", run_detail),
        Route("/analyze", placeholder("analyze")),
        Route("/jobs", placeholder("jobs")),
        Route("/results", placeholder("results")),
        Route("/quality", placeholder("quality")),
        Route("/export", placeholder("export")),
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
        "export": export_label(flags),
        "export_kind": _pill_kind(export_label(flags)),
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


def _pill_kind(label: str) -> str:
    if label == "已有":
        return "ok"
    if label == "部分文件已有":
        return "part"
    return "no"
