"""Local workbench HTTP app.

Starlette and Jinja2 are imported here, not from the analysis pipeline.
The match library lists finished runs and does not rewrite artifacts.
The analysis page starts the existing CLI and does not accept a video upload.
The jobs page shows progress, the log, and failures for those starts.
The results page reads tracks, physical data, heatmaps, and an annotated
video when one was already written. The quality page reads quality_report.json
and quality_report.html when those files were already written. Neither page
rewrites a run directory or runs a stage because someone opened it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

from football_ai.errors import MissingWebDependencyError
from football_ai.web.discovery import (
    ArtifactFlags,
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
from football_ai.web.jobs import job_detail, list_job_views, record_process_exit
from football_ai.web.quality import (
    load_quality,
    quality_href,
    quality_link_for_directory,
    resolve_quality_html,
)
from football_ai.web.results import (
    has_result_artifacts,
    load_result,
    media_type_for,
    resolve_media,
    results_href,
    results_link_for_directory,
    run_directory,
)
from football_ai.web.workbench import (
    MAX_FORM_BYTES,
    BrowseView,
    CliRunner,
    FormValues,
    WorkbenchStartError,
    browse_shortcuts,
    fields_from_urlencoded,
    list_directory,
    load_job,
    parse_start_form,
    prepare_launch,
    started_view,
    values_from_mapping,
    write_job,
)

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

NAV: tuple[dict[str, object], ...] = (
    {"key": "home", "href": "/", "label": "首页", "later": False},
    {"key": "library", "href": "/library", "label": "比赛库", "later": False},
    {"key": "analyze", "href": "/analyze", "label": "分析工作台", "later": False},
    {"key": "jobs", "href": "/jobs", "label": "任务", "later": False},
    {"key": "results", "href": "/results", "label": "比赛结果", "later": False},
    {"key": "quality", "href": "/quality", "label": "数据质量", "later": False},
    {"key": "export", "href": "/export", "label": "数据导出", "later": True},
    {"key": "clubs", "href": "/clubs", "label": "俱乐部", "later": True},
)

PLACEHOLDERS: dict[str, dict[str, str]] = {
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


def create_app(workspace: Path, *, runner: object | None = None, cwd: Path | None = None):
    """Build the Starlette app for one workspace directory.

    ``runner`` defaults to the real CLI process. Tests pass a stub that does
    not open a video or a GPU. ``cwd`` is the directory the CLI child uses
    when a config path is left blank.
    """

    from starlette.applications import Starlette
    from starlette.exceptions import HTTPException
    from starlette.requests import Request
    from starlette.responses import RedirectResponse
    from starlette.routing import Route
    from starlette.templating import Jinja2Templates

    templates = Jinja2Templates(directory=str(TEMPLATE_DIR))
    root = _absolute(workspace)
    work_cwd = _absolute(Path.cwd() if cwd is None else cwd)
    engine = CliRunner() if runner is None else runner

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

    def show_analyze(
        request: Request,
        values: FormValues,
        errors: tuple[str, ...],
        status_code: int = 200,
    ):
        browse: BrowseView | None = None
        if values.browse.strip():
            browse = list_directory(values.browse, cwd=work_cwd, values=values)
            if browse.use_as_video and not values.video.strip():
                values = replace(values, video=browse.use_as_video)
                browse = list_directory(values.browse, cwd=work_cwd, values=values)
        return render(
            request,
            "analyze.html",
            "analyze",
            status_code=status_code,
            title="分析工作台",
            eyebrow="本机",
            workspace=str(root),
            values=values,
            errors=errors,
            browse=browse,
            shortcuts=browse_shortcuts(values),
        )

    async def analyze(request: Request):
        if request.method == "GET":
            return show_analyze(request, values_from_mapping(request.query_params), ())
        posted = await _read_post(request)
        if posted is None:
            return show_analyze(
                request,
                FormValues(),
                ("不能通过浏览器上传视频。请填写这台电脑上的文件路径。",),
                status_code=400,
            )
        if posted == "too_big":
            return show_analyze(
                request,
                FormValues(),
                ("表单太大。请只填写路径和参数，不要把视频内容贴进来。",),
                status_code=400,
            )
        spec, values, errors = parse_start_form(posted, workspace=root, cwd=work_cwd)
        if spec is None:
            return show_analyze(request, values, errors, status_code=400)
        try:
            launch = prepare_launch(spec, workspace=root, cwd=work_cwd)
        except WorkbenchStartError as exc:
            return show_analyze(request, values, (str(exc),), status_code=400)
        try:
            pid = engine.start(launch)
        except WorkbenchStartError as exc:
            _record_error(root, launch, str(exc))
            return show_analyze(request, values, (str(exc),), status_code=400)
        try:
            write_job(root, launch, status="started", pid=pid, error=None)
        except OSError as exc:
            message = (
                f"分析进程已启动（运行编号 {launch.run_id}，输出目录 {launch.output_dir}），"
                f"但没能写下启动记录。（{exc}）"
            )
            _watch_job(engine, root, launch.run_id)
            return show_analyze(request, values, (message,), status_code=400)
        _watch_job(engine, root, launch.run_id)
        location = "/analyze/started?id=" + quote(launch.run_id, safe="")
        return RedirectResponse(location, status_code=303)

    async def analyze_started(request: Request):
        payload = load_job(root, request.query_params.get("id"))
        if payload is None:
            return render(
                request,
                "not_found.html",
                "analyze",
                status_code=404,
                title="没有这次启动记录",
                eyebrow="404",
                missing_run=False,
                detail="没有找到这次启动记录。回到分析工作台可以重新填写。",
            )
        job = started_view(payload)
        if job["status"] == "succeeded":
            title = "分析已完成"
        elif job["status"] == "failed":
            title = "分析失败"
        elif job["started"]:
            title = "分析已启动"
        else:
            title = "未能启动"
        scan = discover_runs(root)
        return render(
            request,
            "started.html",
            "analyze",
            title=title,
            eyebrow="本机",
            workspace=str(root),
            job=job,
            results_href=results_link_for_directory(scan, job.get("output_dir")),
            quality_href=quality_link_for_directory(scan, job.get("output_dir")),
        )

    async def jobs_page(request: Request):
        scan = discover_runs(root)
        jobs = []
        for job in list_job_views(root, engine):
            row = dict(job)
            row["results_href"] = results_link_for_directory(scan, job.get("output_dir"))
            row["quality_href"] = quality_link_for_directory(scan, job.get("output_dir"))
            jobs.append(row)
        return render(
            request,
            "jobs.html",
            "jobs",
            title="任务",
            eyebrow="本机",
            workspace=str(root),
            jobs=jobs,
        )

    async def job_page(request: Request):
        job = job_detail(root, engine, request.query_params.get("id"))
        if job is None:
            return render(
                request,
                "not_found.html",
                "jobs",
                status_code=404,
                title="没有这个任务",
                eyebrow="404",
                missing_run=False,
                detail="没有找到这个任务。任务列表只包含从分析工作台启动的分析。",
            )
        title = job["run_id"] if isinstance(job.get("run_id"), str) else "任务"
        scan = discover_runs(root)
        return render(
            request,
            "job.html",
            "jobs",
            title=title,
            eyebrow="任务",
            workspace=str(root),
            job=job,
            results_href=results_link_for_directory(scan, job.get("output_dir")),
            quality_href=quality_link_for_directory(scan, job.get("output_dir")),
        )

    async def results_page(request: Request):
        scan = discover_runs(root)
        return render(
            request,
            "results.html",
            "results",
            title="比赛结果",
            eyebrow="本机",
            workspace=str(scan.root),
            problem=_problem(scan),
            runs=[_result_row(run) for run in scan.runs],
        )

    async def results_detail(request: Request):
        scan = discover_runs(root)
        run = find_run(scan, request.query_params.get("path"))
        if run is None:
            raise HTTPException(status_code=404)
        directory = run_directory(scan, run.relative_path)
        if directory is None:
            raise HTTPException(status_code=404)
        selected = request.query_params.get("video")
        loaded = load_result(
            directory,
            relative_path=run.relative_path,
            video=selected if isinstance(selected, str) else None,
        )
        return render(
            request,
            "result.html",
            "results",
            title=run.run_id or "比赛结果",
            eyebrow="比赛结果",
            workspace=str(scan.root),
            run=run_view(run),
            result=loaded,
        )

    async def results_media(request: Request):
        from starlette.responses import FileResponse

        scan = discover_runs(root)
        run = find_run(scan, request.query_params.get("path"))
        if run is None:
            raise HTTPException(status_code=404)
        directory = run_directory(scan, run.relative_path)
        if directory is None:
            raise HTTPException(status_code=404)
        target = resolve_media(directory, request.query_params.get("name"))
        if target is None:
            raise HTTPException(status_code=404)
        return FileResponse(target, media_type=media_type_for(target))

    async def quality_page(request: Request):
        scan = discover_runs(root)
        return render(
            request,
            "quality.html",
            "quality",
            title="数据质量",
            eyebrow="本机",
            workspace=str(scan.root),
            problem=_problem(scan),
            runs=[_quality_row(run) for run in scan.runs],
        )

    async def quality_detail(request: Request):
        scan = discover_runs(root)
        run = find_run(scan, request.query_params.get("path"))
        if run is None:
            raise HTTPException(status_code=404)
        directory = run_directory(scan, run.relative_path)
        if directory is None:
            raise HTTPException(status_code=404)
        loaded = load_quality(directory, relative_path=run.relative_path)
        return render(
            request,
            "quality_view.html",
            "quality",
            title=run.run_id or "数据质量",
            eyebrow="数据质量",
            workspace=str(scan.root),
            run=run_view(run),
            quality=loaded,
        )

    async def quality_file(request: Request):
        from starlette.responses import FileResponse

        scan = discover_runs(root)
        run = find_run(scan, request.query_params.get("path"))
        if run is None:
            raise HTTPException(status_code=404)
        directory = run_directory(scan, run.relative_path)
        if directory is None:
            raise HTTPException(status_code=404)
        target = resolve_quality_html(directory, request.query_params.get("name"))
        if target is None:
            raise HTTPException(status_code=404)
        return FileResponse(target, media_type="text/html; charset=utf-8")

    def placeholder(key: str):
        page = PLACEHOLDERS[key]

        async def endpoint(request: Request):
            return render(request, "placeholder.html", key, **page)

        return endpoint

    async def not_found(request: Request, exc: HTTPException):
        path = request.url.path.rstrip("/")
        missing_run = path in {"/library/view", "/results/view", "/quality/view"}
        detail = None
        if path == "/results/media":
            title = "没有这个文件"
            detail = "这个地址只能打开运行目录里已经写好的热力图或标注视频。"
        elif path == "/quality/file":
            title = "没有这个文件"
            detail = "这个地址只能打开运行目录里已经写好的 quality_report.html。"
        elif missing_run:
            title = "没有这场运行"
        else:
            title = "没有这个页面"
        return render(
            request,
            "not_found.html",
            "",
            status_code=exc.status_code,
            title=title,
            eyebrow="404",
            missing_run=missing_run,
            detail=detail,
        )

    routes = [
        Route("/", homepage),
        Route("/library", library),
        Route("/library/view", run_detail),
        Route("/analyze", analyze, methods=["GET", "POST"]),
        Route("/analyze/started", analyze_started),
        Route("/jobs", jobs_page),
        Route("/jobs/view", job_page),
        Route("/results", results_page),
        Route("/results/view", results_detail),
        Route("/results/media", results_media),
        Route("/quality", quality_page),
        Route("/quality/view", quality_detail),
        Route("/quality/file", quality_file),
        Route("/export", placeholder("export")),
        Route("/clubs", placeholder("clubs")),
    ]
    app = Starlette(routes=routes, exception_handlers={404: not_found})
    app.state.workspace = root
    app.state.runner = engine
    app.state.cwd = work_cwd
    return app


def _absolute(path: Path) -> Path:
    candidate = path.expanduser()
    try:
        return candidate.resolve()
    except OSError:
        return candidate.absolute()


async def _read_post(request) -> dict[str, str] | None | str:
    """Return posted text fields, ``None`` for an upload, or ``too_big``.

    A multipart body is refused before it is read, so a broadcast file is not
    buffered into the workbench process.
    """

    content_type = request.headers.get("content-type", "")
    media = content_type.split(";", 1)[0].strip().lower()
    if media.startswith("multipart/") or media == "application/octet-stream":
        return None
    if media not in {"", "application/x-www-form-urlencoded"}:
        return None
    raw_length = request.headers.get("content-length", "").strip()
    if raw_length.isdigit() and int(raw_length) > MAX_FORM_BYTES:
        return "too_big"
    body = await request.body()
    if len(body) > MAX_FORM_BYTES:
        return "too_big"
    try:
        text = body.decode("utf-8")
    except UnicodeError:
        return None
    return fields_from_urlencoded(text)


def _watch_job(engine: object, workspace: Path, run_id: str) -> None:
    """Reap a started child once its record exists. A missing record is left alone."""

    watch = getattr(engine, "watch", None)
    if not callable(watch):
        return
    watch(run_id, lambda watched_id, code: record_process_exit(workspace, watched_id, code))


def _record_error(workspace: Path, launch, message: str) -> None:
    try:
        write_job(workspace, launch, status="error", pid=None, error=message)
    except OSError:
        return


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
        "results_href": results_href(run.relative_path) if has_result_artifacts(flags) else None,
        "quality_href": quality_href(run.relative_path) if flags.quality_present else None,
        "result_tracks": "已有" if flags.tracks_jsonl else "未生成",
        "result_tracks_kind": "ok" if flags.tracks_jsonl else "no",
        "result_physical": "已有" if _physical_present(flags) else "未生成",
        "result_physical_kind": "ok" if _physical_present(flags) else "no",
        "result_heatmaps": "已有" if flags.heatmaps_index else "未生成",
        "result_heatmaps_kind": "ok" if flags.heatmaps_index else "no",
        "result_video": "已有" if flags.annotated else "未生成",
        "result_video_kind": "ok" if flags.annotated else "no",
    }


def _quality_row(run: RunRecord) -> dict[str, object]:
    view = run_view(run)
    view["view_href"] = quality_href(run.relative_path)
    view["json_label"] = "已有" if run.artifacts.quality_json else "未生成"
    view["json_kind"] = "ok" if run.artifacts.quality_json else "no"
    view["html_label"] = "已有" if run.artifacts.quality_html else "未生成"
    view["html_kind"] = "ok" if run.artifacts.quality_html else "no"
    return view


def _result_row(run: RunRecord) -> dict[str, object]:
    view = run_view(run)
    view["results_href"] = results_href(run.relative_path)
    return view


def _physical_present(flags: ArtifactFlags) -> bool:
    return bool(flags.metrics_summary or flags.players_summary or flags.report_json)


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
