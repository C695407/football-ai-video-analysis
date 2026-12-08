"""Local workbench HTTP app.

Starlette and Jinja2 are imported here, not from the analysis pipeline.
The match library lists finished runs and does not rewrite artifacts.
The analysis page starts the existing CLI and does not accept a video upload.
The jobs page shows progress, the log, and failures for those starts.
The results page reads tracks, physical data, heatmaps, and an annotated
video when one was already written. It does not rewrite a run directory.

The Zhecheng shell adds product navigation around those pages. Tracking,
pitch, analytics, and reports only point at artifacts already on disk.
Settings reports the process bind, the workspace, pairing for this
browser, a local GPU probe, and a read-only runtime check. The probe
does not change analysis defaults. The runtime check does not install
packages or start a run. Pairing is added around this same host.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

from football_ai.errors import MissingWebDependencyError, WebError
from football_ai.web.brand import BRAND_NAME, BRAND_NAME_EN, BRAND_PRODUCT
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
from football_ai.web.results import (
    has_result_artifacts,
    load_result,
    media_type_for,
    resolve_media,
    results_href,
    results_link_for_directory,
    run_directory,
)
from football_ai.web.environment import (
    EnvironmentReport,
    check_environment,
    unavailable_environment,
)
from football_ai.web.gpu import GpuStatus, probe_local_gpu, unavailable_gpu
from football_ai.web.host_guard import HostGuardMiddleware
from football_ai.web.local_auth import WorkspaceLock
from football_ai.web.local_auth import (
    COOKIE_NAME,
    HTTP_STATUS,
    MESSAGES,
    PAIRING_LABELS,
    LocalAuthStore,
    SessionTicket,
    request_origin_allowed,
)
from football_ai.web.settings import DEFAULT_HOST, DEFAULT_PORT, require_loopback_bind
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
    {"key": "home", "href": "/", "label": "仪表盘", "en": "Dashboard", "group": "product"},
    {"key": "analyze", "href": "/analyze", "label": "比赛分析", "en": "Match Analysis", "group": "product"},
    {"key": "tracking", "href": "/tracking", "label": "球员追踪", "en": "Player Tracking", "group": "product"},
    {"key": "pitch", "href": "/pitch", "label": "球场可视化", "en": "Pitch Visualization", "group": "product"},
    {"key": "analytics", "href": "/analytics", "label": "数据分析", "en": "Data Analytics", "group": "product"},
    {"key": "reports", "href": "/reports", "label": "比赛报告", "en": "Match Reports", "group": "product"},
    {"key": "settings", "href": "/settings", "label": "设置", "en": "Settings", "group": "product"},
    {"key": "library", "href": "/library", "label": "比赛库", "en": "Library", "group": "workbench"},
    {"key": "jobs", "href": "/jobs", "label": "任务", "en": "Jobs", "group": "workbench"},
    {"key": "results", "href": "/results", "label": "比赛结果", "en": "Results", "group": "workbench"},
    {"key": "quality", "href": "/quality", "label": "数据质量", "en": "Quality", "group": "later"},
    {"key": "export", "href": "/export", "label": "数据导出", "en": "Export", "group": "later"},
    {"key": "clubs", "href": "/clubs", "label": "俱乐部", "en": "Clubs", "group": "later"},
)

PLACEHOLDERS: dict[str, dict[str, str]] = {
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


def create_app(
    workspace: Path,
    *,
    runner: object | None = None,
    cwd: Path | None = None,
    host: str | None = None,
    port: int | None = None,
    gpu_status: GpuStatus | None = None,
    environment: EnvironmentReport | None = None,
):
    """Build the Starlette app for one workspace directory.

    ``runner`` defaults to the real CLI process. Tests pass a stub that does
    not open a video or a GPU. ``cwd`` is the directory the CLI child uses
    when a config path is left blank.

    ``host`` and ``port`` are the address this process binds. They default to
    ``127.0.0.1:8765``. Only loopback addresses are accepted. The Host header
    check is defense in depth against DNS rebinding; it does not make a
    public bind safe, and a public bind is refused before the app is built.

    ``gpu_status`` is an already finished local probe. Tests pass one so the
    page can show a CUDA device without a real GPU. The default reads this
    machine through torch and reports unavailable when torch is missing.
    That result does not change the device chosen on the analysis page.

    ``environment`` is an already finished read-only runtime check. Tests
    pass one so the page can show readiness without optional packages or
    ffmpeg. The default checks this process and the workspace. It does not
    install packages, change PATH, download a model, or start a run.
    ``/api/local/status`` stays the bind, pairing, and GPU payload.
    """

    listen_host = require_loopback_bind(DEFAULT_HOST if host is None else host)
    listen_port = DEFAULT_PORT if port is None else port

    from starlette.applications import Starlette
    from starlette.exceptions import HTTPException
    from starlette.middleware import Middleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse, RedirectResponse
    from starlette.routing import Route
    from starlette.templating import Jinja2Templates

    templates = Jinja2Templates(directory=str(TEMPLATE_DIR))
    root = _absolute(workspace)
    work_cwd = _absolute(Path.cwd() if cwd is None else cwd)
    engine = CliRunner() if runner is None else runner
    store = LocalAuthStore(root)

    def render(request: Request, name: str, active: str, status_code: int = 200, **context):
        context["active"] = active
        context["nav"] = NAV
        context["brand_name"] = BRAND_NAME
        context["brand_name_en"] = BRAND_NAME_EN
        context["brand_product"] = BRAND_PRODUCT
        return templates.TemplateResponse(request, name, context, status_code=status_code)

    async def homepage(request: Request):
        scan = discover_runs(root)
        recent = [run_view(run) for run in scan.runs[:5]]
        return render(
            request,
            "home.html",
            "home",
            title="仪表盘",
            eyebrow="Dashboard",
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
        auth_error: str | None = None,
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
            eyebrow="Match Analysis",
            workspace=str(root),
            values=values,
            errors=errors,
            browse=browse,
            shortcuts=browse_shortcuts(values),
            session_csrf=store.session_csrf(request.cookies.get(COOKIE_NAME)) or "",
            needs_pairing=not store.view(request.cookies.get(COOKIE_NAME)).session,
            auth_error=auth_error,
            auth_message=MESSAGES[auth_error] if auth_error else "",
        )

    async def analyze(request: Request):
        if request.method == "GET":
            return show_analyze(request, values_from_mapping(request.query_params), ())
        # Mutations require a loopback Origin, a paired session, and the session CSRF.
        # Reading the library and this form does not. A multipart body is still refused
        # before it is parsed, so it cannot start a run even after those checks pass.
        if not _origin_ok(request):
            return show_analyze(request, FormValues(), (), status_code=403, auth_error="bad_origin")
        view = store.view(request.cookies.get(COOKIE_NAME))
        if view.pairing_state == "error":
            return show_analyze(request, FormValues(), (), status_code=500, auth_error="state_unreadable")
        if not view.session:
            return show_analyze(request, FormValues(), (), status_code=401, auth_error="unauthorized")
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
        if not store.session_csrf_matches(request.cookies.get(COOKIE_NAME), posted.get("csrf", "")):
            return show_analyze(request, values_from_mapping(posted), (), status_code=403, auth_error="bad_csrf")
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
        )

    async def jobs_page(request: Request):
        scan = discover_runs(root)
        jobs = []
        for job in list_job_views(root, engine):
            row = dict(job)
            row["results_href"] = results_link_for_directory(scan, job.get("output_dir"))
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

    def product_page(request: Request, template: str, active: str, title: str, eyebrow: str):
        scan = discover_runs(root)
        return render(
            request,
            template,
            active,
            title=title,
            eyebrow=eyebrow,
            workspace=str(scan.root),
            problem=_problem(scan),
            summary=_summary(scan),
            runs=[run_view(run) for run in scan.runs],
        )

    async def tracking(request: Request):
        return product_page(request, "tracking.html", "tracking", "球员追踪", "Player Tracking")

    async def pitch(request: Request):
        return product_page(request, "pitch.html", "pitch", "球场可视化", "Pitch Visualization")

    async def analytics(request: Request):
        return product_page(request, "analytics.html", "analytics", "数据分析", "Data Analytics")

    async def reports(request: Request):
        return product_page(request, "reports.html", "reports", "比赛报告", "Match Reports")

    def _gpu_status() -> GpuStatus:
        if gpu_status is not None:
            return gpu_status
        try:
            found = probe_local_gpu()
        except Exception:
            return unavailable_gpu("probe_failed")
        if not isinstance(found, GpuStatus):
            return unavailable_gpu("probe_failed")
        return found

    def _environment_report() -> EnvironmentReport:
        # A finished report is returned as-is. The live check ignores the
        # query string. A probe that raises still produces a report.
        if isinstance(environment, EnvironmentReport):
            return environment
        try:
            found = check_environment(root)
        except Exception:
            return unavailable_environment()
        if not isinstance(found, EnvironmentReport):
            return unavailable_environment()
        return found

    def _status_payload(request: Request) -> dict[str, object]:
        # Pairing state is this browser's record only: no token, hash, or
        # CSRF leaves this payload. GPU fields are the local probe.
        view = store.view(request.cookies.get(COOKIE_NAME))
        return {
            "ok": True,
            "listen_host": listen_host,
            "listen_port": listen_port,
            "workspace": str(root),
            "pairing_state": view.pairing_state,
            "session": view.session,
            "gpu": _gpu_status().as_dict(),
            "runtime": "local",
        }

    def _private(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def _json_error(code: str):
        response = JSONResponse(
            {"ok": False, "error": code, "message": MESSAGES[code]},
            status_code=HTTP_STATUS[code],
        )
        return _private(response)

    def _origin_ok(request: Request) -> bool:
        headers = request.headers
        return request_origin_allowed(
            headers.get("origin"),
            headers.get("referer"),
            origin_present="origin" in headers,
            referer_present="referer" in headers,
            bind_host=listen_host,
            port=listen_port,
        )

    def _stamp_session(response, ticket: SessionTicket):
        # Secure is left off because this host is plain HTTP on loopback.
        # A Secure cookie would not be stored or sent by the browser.
        # SameSite=Strict and HttpOnly still apply. The raw session id is not logged.
        response.set_cookie(
            COOKIE_NAME,
            ticket.session_id,
            max_age=ticket.max_age,
            path="/",
            secure=False,
            httponly=True,
            samesite="strict",
        )
        return response

    def _clear_session(response):
        response.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="strict")
        return response

    async def local_status(request: Request):
        return _private(JSONResponse(_status_payload(request)))

    async def local_environment(_request: Request):
        # Fixed imports and fixed ffmpeg/ffprobe argv. The URL is not a command.
        return _private(JSONResponse(_environment_report().as_dict()))

    async def pair_start(request: Request):
        if not _origin_ok(request):
            return _json_error("bad_origin")
        ticket = store.start_pairing(request.cookies.get(COOKIE_NAME))
        if isinstance(ticket, str):
            return _json_error(ticket)
        # The token is in this JSON body only. Do not print it.
        print(
            "pairing: a one-time token is in the pairing response. It is not written here.",
            flush=True,
        )
        return _private(
            JSONResponse(
                {
                    "ok": True,
                    "pairing_state": "pending_auth",
                    "expires_at": ticket.expires_at,
                    "token": ticket.token,
                    "csrf": ticket.csrf,
                }
            )
        )

    async def pair_authorize(request: Request):
        if not _origin_ok(request):
            return _json_error("bad_origin")
        posted = await _read_post(request)
        if not isinstance(posted, dict):
            return _json_error("bad_token")
        # Query parameters are ignored. The token must be in the body.
        result = store.authorize(posted.get("token", ""), posted.get("csrf", ""))
        if isinstance(result, str):
            return _json_error(result)
        response = JSONResponse(
            {"ok": True, "pairing_state": "paired", "session": True, "csrf": result.csrf}
        )
        return _stamp_session(_private(response), result)

    async def pair_revoke(request: Request):
        if not _origin_ok(request):
            return _json_error("bad_origin")
        posted = await _read_post(request)
        if not isinstance(posted, dict):
            return _json_error("unauthorized")
        outcome = store.revoke(request.cookies.get(COOKIE_NAME), posted.get("csrf", ""))
        if outcome is not None:
            return _json_error(outcome)
        view = store.view(None)
        response = JSONResponse(
            {"ok": True, "pairing_state": view.pairing_state, "session": False}
        )
        return _clear_session(_private(response))

    def _settings_page(
        request: Request,
        *,
        pairing_token: str = "",
        pairing_csrf: str = "",
        error_code: str | None = None,
        status_code: int = 200,
    ):
        view = store.view(request.cookies.get(COOKIE_NAME))
        notice_code = request.query_params.get("notice", "")
        # Only fixed notices are shown, and only when they match this browser's state.
        # The query value itself is never copied into the page.
        notice = ""
        if not pairing_token and not error_code and notice_code == "authorized" and view.session:
            notice = "已授权这台浏览器。"
        elif not pairing_token and not error_code and notice_code == "revoked" and not view.session:
            notice = "已撤销本机配对。"
        response = render(
            request,
            "settings.html",
            "settings",
            status_code=status_code,
            title="设置",
            eyebrow="Settings",
            workspace=str(root),
            listen_host=listen_host,
            listen_port=listen_port,
            pairing_state=view.pairing_state,
            pairing_label=PAIRING_LABELS[view.pairing_state],
            runtime="local",
            pairing_token=pairing_token,
            pairing_csrf=pairing_csrf,
            session_csrf=store.session_csrf(request.cookies.get(COOKIE_NAME)) or "",
            error_code=error_code or "",
            error_message=MESSAGES[error_code] if error_code else "",
            notice=notice,
            gpu=_gpu_status(),
            environment=_environment_report(),
        )
        response.headers["Referrer-Policy"] = "same-origin"
        return _private(response)

    async def settings_page(request: Request):
        return _settings_page(request)

    async def settings_pair_start(request: Request):
        if not _origin_ok(request):
            return _settings_page(request, error_code="bad_origin", status_code=403)
        ticket = store.start_pairing(request.cookies.get(COOKIE_NAME))
        if isinstance(ticket, str):
            return _settings_page(request, error_code=ticket, status_code=HTTP_STATUS[ticket])
        print(
            "pairing: a one-time token is on the settings page. It is not written here.",
            flush=True,
        )
        return _settings_page(request, pairing_token=ticket.token, pairing_csrf=ticket.csrf)

    async def settings_pair_authorize(request: Request):
        if not _origin_ok(request):
            return _settings_page(request, error_code="bad_origin", status_code=403)
        posted = await _read_post(request)
        if not isinstance(posted, dict):
            return _settings_page(request, error_code="bad_token", status_code=HTTP_STATUS["bad_token"])
        result = store.authorize(posted.get("token", ""), posted.get("csrf", ""))
        if isinstance(result, str):
            # Do not render the submitted token again.
            return _settings_page(request, error_code=result, status_code=HTTP_STATUS[result])
        response = RedirectResponse("/settings?notice=authorized", status_code=303)
        response.headers["Referrer-Policy"] = "same-origin"
        return _stamp_session(_private(response), result)

    async def settings_pair_revoke(request: Request):
        if not _origin_ok(request):
            return _settings_page(request, error_code="bad_origin", status_code=403)
        posted = await _read_post(request)
        if not isinstance(posted, dict):
            return _settings_page(request, error_code="unauthorized", status_code=401)
        outcome = store.revoke(request.cookies.get(COOKIE_NAME), posted.get("csrf", ""))
        if outcome is not None:
            return _settings_page(request, error_code=outcome, status_code=HTTP_STATUS[outcome])
        response = RedirectResponse("/settings?notice=revoked", status_code=303)
        response.headers["Referrer-Policy"] = "same-origin"
        return _clear_session(_private(response))

    def placeholder(key: str):
        page = PLACEHOLDERS[key]

        async def endpoint(request: Request):
            return render(request, "placeholder.html", key, **page)

        return endpoint

    async def not_found(request: Request, exc: HTTPException):
        path = request.url.path.rstrip("/")
        missing_run = path in {"/library/view", "/results/view"}
        detail = None
        if path == "/results/media":
            title = "没有这个文件"
            detail = "这个地址只能打开运行目录里已经写好的热力图或标注视频。"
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
        Route("/dashboard", homepage),
        Route("/library", library),
        Route("/library/view", run_detail),
        Route("/analyze", analyze, methods=["GET", "POST"]),
        Route("/match-analysis", analyze, methods=["GET", "POST"]),
        Route("/analyze/started", analyze_started),
        Route("/jobs", jobs_page),
        Route("/jobs/view", job_page),
        Route("/results", results_page),
        Route("/results/view", results_detail),
        Route("/results/media", results_media),
        Route("/tracking", tracking),
        Route("/player-tracking", tracking),
        Route("/pitch", pitch),
        Route("/pitch-visualization", pitch),
        Route("/analytics", analytics),
        Route("/data-analytics", analytics),
        Route("/reports", reports),
        Route("/match-reports", reports),
        Route("/settings", settings_page),
        Route("/settings/pair/start", settings_pair_start, methods=["POST"]),
        Route("/settings/pair/authorize", settings_pair_authorize, methods=["POST"]),
        Route("/settings/pair/revoke", settings_pair_revoke, methods=["POST"]),
        Route("/api/local/status", local_status),
        Route("/api/local/environment", local_environment),
        Route("/api/local/pair/start", pair_start, methods=["POST"]),
        Route("/api/local/pair/authorize", pair_authorize, methods=["POST"]),
        Route("/api/local/pair/revoke", pair_revoke, methods=["POST"]),
        Route("/quality", placeholder("quality")),
        Route("/export", placeholder("export")),
        Route("/clubs", placeholder("clubs")),
    ]
    app = Starlette(
        routes=routes,
        middleware=[Middleware(HostGuardMiddleware, bind_host=listen_host, port=listen_port)],
        exception_handlers={404: not_found},
    )
    app.state.workspace = root
    app.state.runner = engine
    app.state.cwd = work_cwd
    app.state.listen_host = listen_host
    app.state.listen_port = listen_port
    app.state.auth = store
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
    """Bind the workbench on loopback until the process is stopped.

    A non-loopback address is rejected before a socket is opened. One process
    holds the workspace lock for the whole listen, so a second process cannot
    start or write the pairing file.
    """

    bound = require_loopback_bind(host)
    lock = WorkspaceLock(workspace)
    if not lock.try_acquire():
        raise WebError(
            "Another local workbench is already using this workspace. "
            "Stop that process before starting a second one. "
            "Two processes must not write the pairing state at the same time."
        )
    try:
        try:
            import uvicorn
        except ImportError as exc:
            raise MissingWebDependencyError() from exc
        try:
            app = create_app(workspace, host=bound, port=port)
        except ImportError as exc:
            raise MissingWebDependencyError() from exc
        uvicorn.run(app, host=bound, port=port, log_level="info")
    finally:
        lock.release()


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
        "result_tracks": "已有" if flags.tracks_jsonl else "未生成",
        "result_tracks_kind": "ok" if flags.tracks_jsonl else "no",
        "result_physical": "已有" if _physical_present(flags) else "未生成",
        "result_physical_kind": "ok" if _physical_present(flags) else "no",
        "result_heatmaps": "已有" if flags.heatmaps_index else "未生成",
        "result_heatmaps_kind": "ok" if flags.heatmaps_index else "no",
        "result_video": "已有" if flags.annotated else "未生成",
        "result_video_kind": "ok" if flags.annotated else "no",
        "report_json": "已有" if flags.report_json else "未生成",
        "report_json_kind": "ok" if flags.report_json else "no",
        "report_html": "已有" if flags.report_html else "未生成",
        "report_html_kind": "ok" if flags.report_html else "no",
    }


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
