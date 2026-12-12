"""HTTP API + web UI.

    POST   /v1/jobs                     multipart: diag_ct (.zip), planning_ct (.zip), report (.pdf/.txt), options (JSON)
    POST   /v1/demo-jobs                {"case": "lung"|"liver"} - synthetic patient, no uploads needed
    GET    /v1/jobs                     recent jobs
    GET    /v1/jobs/{id}                status / stage / result status
    GET    /v1/jobs/{id}/files/{name}   RTSTRUCT_DAMU_DRAFT.dcm, qa_report.json, summary.md, evaluation.json, overlays/*.png
    DELETE /v1/jobs/{id}                cancel and delete all data
    GET    /v1/info  /healthz  /readyz  /metrics  /docs
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import shutil
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from damu import __version__
from damu.config import Settings, get_settings, load_env_file
from damu.logging_utils import configure_logging, request_id_var
from damu.service.jobs import JobStore
from damu.service.runner import Runner
from damu.service.worker import ALLOWED_OPTIONS

log = logging.getLogger("damu.api")
STATIC = Path(__file__).parent / "static"
_FILE_RE = re.compile(r"^(RTSTRUCT_DAMU_DRAFT\.dcm|qa_report\.json|summary\.md|evaluation\.json|"
                      r"overlays/[A-Za-z0-9_\-]{1,80}\.png)$")
_MEDIA = {".dcm": "application/dicom", ".json": "application/json", ".md": "text/markdown; charset=utf-8",
          ".png": "image/png"}


class DemoRequest(BaseModel):
    case: Literal["lung", "liver"] = "lung"
    seed: int = Field(7, ge=0, le=10_000)
    flip_diag: bool = False
    deformable: bool = False


class RateLimiter:
    def __init__(self, per_hour: int):
        self.per_hour = per_hour
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.time()
        q = self.hits[key]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= self.per_hour:
            raise HTTPException(429, "rate limit exceeded; try again later", headers={"Retry-After": "600"})
        q.append(now)


def _provider_mode(s: Settings) -> dict:
    has_c = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_g = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    live_c = s.mode == "live" or (s.mode == "auto" and has_c)
    live_g = s.mode == "live" or (s.mode == "auto" and has_g)
    return {"reasoner": f"claude:{s.claude_model}" if live_c else "offline:rule-based",
            "localizer": f"gemini:{s.gemini_model}" if live_g else "offline:classical-cad"}


def create_app(settings: Settings | None = None, *, start_runner: bool = True) -> FastAPI:
    load_env_file()  # API keys kept in .env
    s = settings or get_settings()
    configure_logging(s.log_level, s.log_json)
    store = JobStore(s.data_dir)
    runner = Runner(store, s)
    limiter = RateLimiter(s.rate_limit_per_hour)
    metrics: dict[str, defaultdict[int, int]] = {"http": defaultdict(int)}
    if not s.auth_disabled and not s.api_key_set:
        log.warning("no DAMU_API_KEYS configured and auth enabled: all job endpoints will refuse requests")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_runner:
            runner.start()
        log.info("damu %s started (data_dir=%s, auth=%s, uploads=%s)", __version__, s.data_dir,
                 "off" if s.auth_disabled else "on", s.allow_uploads)
        yield
        runner.stop()

    app = FastAPI(title="Damu", version=__version__, lifespan=lifespan,
                  description="Draft radiotherapy GTV contours from diagnostic CT + radiology report "
                              "(Claude + Gemini fusion). Research prototype: outputs are UNAPPROVED drafts.")
    app.state.store, app.state.runner, app.state.settings = store, runner, s
    if s.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in s.cors_origins.split(",")],
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["X-API-Key", "Content-Type"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        t0 = time.time()
        try:
            if request.method == "POST" and request.url.path == "/v1/jobs":
                cl = request.headers.get("content-length")
                if cl and int(cl) > s.max_upload_mb * 1024**2 * 3:
                    return JSONResponse({"detail": "upload too large"}, status_code=413)
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error")
            response = JSONResponse({"detail": "internal server error", "request_id": rid}, status_code=500)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; "
                                                       "style-src 'self' 'unsafe-inline'; script-src 'self' "
                                                       "'unsafe-inline'; connect-src 'self'")
        metrics["http"][response.status_code] += 1
        if request.url.path not in ("/healthz", "/readyz", "/metrics"):
            log.info("%s %s %s %.0fms", request.method, request.url.path, response.status_code,
                     (time.time() - t0) * 1000)
        request_id_var.reset(token)
        return response

    def require_key(request: Request) -> None:
        if s.auth_disabled:
            return
        keys = s.api_key_set
        if not keys:
            raise HTTPException(503, "server has no API keys configured")
        given = request.headers.get("x-api-key", "")
        if not any(hmac.compare_digest(given.encode(), k.encode()) for k in keys):
            raise HTTPException(401, "missing or invalid X-API-Key", headers={"WWW-Authenticate": "ApiKey"})

    def client_key(request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for", "")
        return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")

    def admit(request: Request) -> None:
        limiter.check(client_key(request))
        if store.count("queued") >= s.max_queued_jobs:
            raise HTTPException(503, "job queue is full; try again later", headers={"Retry-After": "120"})

    def get_job_or_404(job_id: str):
        try:
            store.job_dir(job_id)
        except ValueError:
            raise HTTPException(404, "job not found") from None
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    auth = [Depends(require_key)]  # declared per route (not via a local Annotated alias, which FastAPI cannot
    # resolve under postponed annotations)

    # -- UI / ops ---------------------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    def readyz():
        problems = []
        try:
            store.counts_by_state()
        except Exception as e:
            problems.append(f"job store: {e}")
        if start_runner and not runner.alive:
            problems.append("dispatcher not running")
        free_gb = shutil.disk_usage(s.data_dir).free / 1024**3
        if free_gb < 1.0:
            problems.append(f"low disk space ({free_gb:.1f} GB)")
        if problems:
            return JSONResponse({"status": "not ready", "problems": problems}, status_code=503)
        return {"status": "ready"}

    @app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
    def prom_metrics():
        lines = ["# TYPE damu_jobs gauge"]
        lines += [f'damu_jobs{{state="{k}"}} {v}' for k, v in store.counts_by_state().items()]
        lines += ["# TYPE damu_running_jobs gauge", f"damu_running_jobs {runner.running}"]
        d = runner.durations
        lines += ["# TYPE damu_job_duration_seconds summary",
                  f"damu_job_duration_seconds_count {len(d)}", f"damu_job_duration_seconds_sum {sum(d):.1f}"]
        lines += ["# TYPE damu_http_responses_total counter"]
        lines += [f'damu_http_responses_total{{code="{c}"}} {n}' for c, n in sorted(metrics["http"].items())]
        return "\n".join(lines) + "\n"

    @app.get("/v1/info")
    def info():
        return {"version": __version__, "providers": _provider_mode(s), "auth_required": not s.auth_disabled,
                "uploads_enabled": s.allow_uploads, "max_upload_mb": s.max_upload_mb,
                "job_ttl_hours": s.job_ttl_hours, "demo_cases": ["lung", "liver"],
                "disclaimer": "Research prototype. Contours are UNAPPROVED drafts for physician review."}

    # -- jobs -------------------------------------------------------------------------------------
    async def _save(upload: UploadFile, dest: Path, limit: int, magic: tuple[bytes, ...] | None) -> int:
        n = 0
        head = b""
        with open(dest, "wb") as f:
            while chunk := await upload.read(1 << 20):
                if not head:
                    head = chunk[:8]
                n += len(chunk)
                if n > limit:
                    raise HTTPException(413, f"{upload.filename}: exceeds {limit // 1024**2} MB")
                f.write(chunk)
        if n == 0:
            raise HTTPException(422, f"{upload.filename or dest.name}: empty file")
        if magic and not head.startswith(magic):
            raise HTTPException(422, f"{upload.filename or dest.name}: unexpected file type")
        return n

    @app.post("/v1/jobs", status_code=202, dependencies=auth)
    async def submit(request: Request,
                     diag_ct: Annotated[UploadFile, File(description="zip of the diagnostic CT series")],
                     planning_ct: Annotated[UploadFile, File(description="zip of the RT planning CT series")],
                     report: Annotated[UploadFile, File(description="radiology report (.pdf or .txt)")],
                     options: Annotated[str, Form(description='JSON, e.g. {"deformable": false}')] = "{}"):
        if not s.allow_uploads:
            raise HTTPException(403, "uploads are disabled on this server (demo cases only)")
        admit(request)
        try:
            opts = json.loads(options or "{}")
            assert isinstance(opts, dict)
        except (ValueError, AssertionError):
            raise HTTPException(422, "options must be a JSON object") from None
        unknown = set(opts) - set(ALLOWED_OPTIONS)
        if unknown:
            raise HTTPException(422, f"unknown options: {sorted(unknown)}")
        suffix = Path(report.filename or "").suffix.lower()
        if suffix not in (".pdf", ".txt"):
            raise HTTPException(422, "report must be .pdf or .txt")
        job_id = uuid.uuid4().hex
        inputs = store.jobs_dir / job_id / "inputs"
        inputs.mkdir(parents=True)
        limit = s.max_upload_mb * 1024**2
        try:
            await _save(diag_ct, inputs / "diag_ct.zip", limit, (b"PK\x03\x04",))
            await _save(planning_ct, inputs / "planning_ct.zip", limit, (b"PK\x03\x04",))
            await _save(report, inputs / f"report{suffix}", 20 * 1024**2, (b"%PDF",) if suffix == ".pdf" else None)
        except HTTPException:
            shutil.rmtree(store.jobs_dir / job_id, ignore_errors=True)
            raise
        job = store.create("upload", opts, job_id=job_id)
        return {"job_id": job.id, "state": job.state, "status_url": f"/v1/jobs/{job.id}"}

    @app.post("/v1/demo-jobs", status_code=202, dependencies=auth)
    def submit_demo(req: DemoRequest, request: Request):
        admit(request)
        job = store.create("demo", req.model_dump())
        return {"job_id": job.id, "state": job.state, "status_url": f"/v1/jobs/{job.id}"}

    @app.get("/v1/jobs", dependencies=auth)
    def list_jobs(limit: int = 20):
        return [j.public() for j in store.recent(min(max(limit, 1), 100))]

    @app.get("/v1/jobs/{job_id}", dependencies=auth)
    def job_status(job_id: str):
        job = get_job_or_404(job_id)
        out = job.public()
        if job.state == "succeeded":
            od = store.job_dir(job_id) / "output"
            out["files"] = sorted(str(p.relative_to(od)) for p in od.rglob("*")
                                  if p.is_file() and _FILE_RE.match(str(p.relative_to(od))))
            ev = od / "evaluation.json"
            if ev.exists():
                out["evaluation"] = json.loads(ev.read_text())
        return out

    @app.get("/v1/jobs/{job_id}/files/{name:path}", dependencies=auth)
    def job_file(job_id: str, name: str):
        job = get_job_or_404(job_id)
        if job.state != "succeeded" or not _FILE_RE.match(name):
            raise HTTPException(404, "file not found")
        path = store.job_dir(job_id) / "output" / name
        if not path.is_file():
            raise HTTPException(404, "file not found")
        disp = "attachment" if name.endswith(".dcm") else "inline"
        return FileResponse(path, media_type=_MEDIA[path.suffix], content_disposition_type=disp,
                            filename=Path(name).name)

    @app.delete("/v1/jobs/{job_id}", status_code=204, dependencies=auth)
    def delete_job(job_id: str):
        get_job_or_404(job_id)
        runner.cancel(job_id)
        store.delete(job_id)

    return app


def app_factory() -> FastAPI:  # for `uvicorn --factory damu.service.app:app_factory`
    return create_app()
