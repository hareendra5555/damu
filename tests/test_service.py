import io
import json
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from damu.config import Settings
from damu.service.app import create_app
from damu.service.jobs import JobStore
from damu.service.runner import Runner

KEY = {"X-API-Key": "k-123"}


def make(tmp_path, start_runner=False, **kw):
    s = Settings(data_dir=tmp_path / "var", api_keys="k-123,other", log_json=False, mode="offline", **kw)
    return s, create_app(s, start_runner=start_runner)


def small_zip(n_bytes=10):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.dcm", b"x" * n_bytes)
    return buf.getvalue()


def files(report=b"%PDF-1.4 report", name="report.pdf", diag=None):
    z = small_zip()
    return {"diag_ct": ("d.zip", diag if diag is not None else z), "planning_ct": ("p.zip", z),
            "report": (name, report)}


def test_ops_endpoints(tmp_path):
    _, app = make(tmp_path)
    with TestClient(app) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").status_code == 200
        info = c.get("/v1/info").json()
        assert info["auth_required"] and info["uploads_enabled"]
        assert info["providers"]["localizer"] == "offline:classical-cad"
        r = c.get("/")
        assert r.status_code == 200 and "Damu" in r.text
        assert r.headers["x-content-type-options"] == "nosniff" and "x-request-id" in r.headers
        assert 'damu_jobs{state="queued"} 0' in c.get("/metrics").text
        assert "/v1/jobs" in c.get("/openapi.json").json()["paths"]


def test_auth(tmp_path):
    _, app = make(tmp_path)
    with TestClient(app) as c:
        assert c.get("/v1/jobs").status_code == 401
        assert c.get("/v1/jobs", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/v1/jobs", headers=KEY).status_code == 200
        assert c.get("/v1/jobs", headers={"X-API-Key": "other"}).status_code == 200
    s = Settings(data_dir=tmp_path / "v2", api_keys="", log_json=False)
    with TestClient(create_app(s, start_runner=False)) as c:  # fail closed when no keys are configured
        assert c.get("/v1/jobs", headers=KEY).status_code == 503
    s = Settings(data_dir=tmp_path / "v3", auth_disabled=True, log_json=False)
    with TestClient(create_app(s, start_runner=False)) as c:
        assert c.get("/v1/jobs").status_code == 200


def test_upload_validation(tmp_path):
    _, app = make(tmp_path, max_upload_mb=1)
    with TestClient(app) as c:
        post = lambda **kw: c.post("/v1/jobs", headers=KEY, **kw)  # noqa: E731
        assert post(files=files(), data={"options": '{"bogus": 1}'}).status_code == 422
        assert post(files=files(), data={"options": "[1]"}).status_code == 422
        assert post(files=files(name="report.docx")).status_code == 422
        r = post(files=files(report=b"not a pdf"))
        assert r.status_code == 422 and "unexpected file type" in r.json()["detail"]
        assert post(files=files(diag=b"plain bytes")).status_code == 422
        assert post(files=files(diag=b"")).status_code == 422
        r = post(files=files(diag=small_zip(0) + b"\0" * (2 * 1024**2)))
        assert r.status_code == 413
        ok = post(files=files(), data={"options": '{"deformable": true}'})
        assert ok.status_code == 202
        job = c.get(f"/v1/jobs/{ok.json()['job_id']}", headers=KEY).json()
        assert job["state"] == "queued" and job["options"] == {"deformable": True}
        # rejected uploads leave nothing behind
        assert len(list((tmp_path / "var" / "jobs").iterdir())) == 1


def test_uploads_disabled_and_demo_allowed(tmp_path):
    _, app = make(tmp_path, allow_uploads=False)
    with TestClient(app) as c:
        assert c.post("/v1/jobs", headers=KEY, files=files()).status_code == 403
        r = c.post("/v1/demo-jobs", headers=KEY, json={"case": "liver"})
        assert r.status_code == 202
        assert c.post("/v1/demo-jobs", headers=KEY, json={"case": "brain"}).status_code == 422


def test_queue_limit_and_rate_limit(tmp_path):
    _, app = make(tmp_path, max_queued_jobs=2, rate_limit_per_hour=3)
    with TestClient(app) as c:
        codes = [c.post("/v1/demo-jobs", headers=KEY, json={}).status_code for _ in range(3)]
        assert codes == [202, 202, 503]  # queue full (counts against the rate limit too)
        r = c.post("/v1/demo-jobs", headers=KEY, json={})
        assert r.status_code == 429 and "retry-after" in r.headers


def test_files_and_ids_are_locked_down(tmp_path):
    _, app = make(tmp_path)
    with TestClient(app) as c:
        jid = c.post("/v1/demo-jobs", headers=KEY, json={}).json()["job_id"]
        assert c.get("/v1/jobs/not-a-hex-id", headers=KEY).status_code == 404
        assert c.get("/v1/jobs/" + "0" * 32, headers=KEY).status_code == 404
        for name in ("../jobs.sqlite3", "inputs/report.pdf", "overlays/../../x.png", "qa_report.json"):
            assert c.get(f"/v1/jobs/{jid}/files/{name}", headers=KEY).status_code == 404  # not finished / not allowed
        assert c.delete(f"/v1/jobs/{jid}", headers=KEY).status_code == 204
        assert c.get(f"/v1/jobs/{jid}", headers=KEY).status_code == 404


def test_job_store_state_machine(tmp_path):
    st = JobStore(tmp_path)
    a, b = st.create("demo"), st.create("demo")
    assert st.claim_next().id == a.id and st.claim_next().id == b.id and st.claim_next() is None
    st.finish(a.id, "cancelled", error="by user")
    st.finish(a.id, "succeeded", result_status="X")  # must not overwrite a terminal state
    assert st.get(a.id).state == "cancelled"
    assert st.recover_interrupted() == 1 and st.get(b.id).error == "interrupted by server restart"
    st.update(b.id, finished_at=time.time() - 7200)
    (st.job_dir(b.id) / "output").mkdir()
    assert st.expire(3600) == [b.id]
    assert st.get(b.id).state == "expired" and not st.job_dir(b.id).exists()
    with pytest.raises(ValueError):
        st.job_dir("../../etc")


def _wait(store, jid, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = store.get(jid)
        if j and j.terminal:
            return j
        time.sleep(0.5)
    raise AssertionError("job did not finish")


@pytest.mark.slow
def test_runner_timeout_and_cancel(tmp_path):
    s = Settings(data_dir=tmp_path, log_json=False, mode="offline", max_concurrent_jobs=2)
    st = JobStore(tmp_path)
    r = Runner(st, s, poll_s=0.2, job_timeout_s=3)
    r.start()
    try:
        slow = st.create("demo", {"case": "lung"})
        j = _wait(st, slow.id, 60)
        assert j.state == "failed" and "timed out" in j.error
        r.job_timeout_s = 600
        other = st.create("demo", {"case": "lung"})
        while st.get(other.id).state != "running":
            time.sleep(0.2)
        assert r.cancel(other.id)
        assert st.get(other.id).state == "cancelled" and r.running == 0
    finally:
        r.stop()


@pytest.mark.slow
def test_demo_job_end_to_end_through_api(tmp_path):
    _, app = make(tmp_path, start_runner=True)
    with TestClient(app) as c:
        jid = c.post("/v1/demo-jobs", headers=KEY, json={"case": "liver", "flip_diag": True}).json()["job_id"]
        j = _wait(app.state.store, jid)
        assert j.state == "succeeded", j.error
        status = c.get(f"/v1/jobs/{jid}", headers=KEY).json()
        assert status["result_status"] == "DRAFT_READY_FOR_PHYSICIAN_REVIEW"
        assert status["evaluation"]["dice"] > 0.93
        r = c.get(f"/v1/jobs/{jid}/files/RTSTRUCT_DAMU_DRAFT.dcm", headers=KEY)
        assert r.status_code == 200 and r.content[128:132] == b"DICM"
        assert "attachment" in r.headers["content-disposition"]
        png = c.get(f"/v1/jobs/{jid}/files/overlays/DRAFT_GTV1_planning.png", headers=KEY)
        assert png.headers["content-type"] == "image/png"
        qa = c.get(f"/v1/jobs/{jid}/files/qa_report.json", headers=KEY).json()
        assert qa["schema_version"] == "1.3" and json.dumps(qa)


def test_worker_failure_paths_in_process(tmp_path):
    """Corrupt upload -> job fails with a clear message and uploaded data is removed."""
    from damu.service.worker import run_job

    s = Settings(data_dir=tmp_path, log_json=False, mode="offline")
    st = JobStore(tmp_path)
    job = st.create("upload", {})
    inputs = st.job_dir(job.id) / "inputs"
    inputs.mkdir()
    (inputs / "diag_ct.zip").write_bytes(b"PK\x03\x04 truncated")
    (inputs / "planning_ct.zip").write_bytes(small_zip())
    (inputs / "report.txt").write_text("FINDINGS: none")
    st.claim_next()
    run_job(job.id, s.model_dump(mode="json"))
    j = st.get(job.id)
    assert j.state == "failed" and "zip" in j.error
    assert not inputs.exists()

    job2 = st.create("upload", {})
    inputs2 = st.job_dir(job2.id) / "inputs"
    inputs2.mkdir()
    for n in ("diag_ct.zip", "planning_ct.zip"):
        (inputs2 / n).write_bytes(small_zip())  # valid zip, but not DICOM
    (inputs2 / "report.txt").write_text("FINDINGS: none")
    st.claim_next()
    run_job(job2.id, s.model_dump(mode="json"))
    assert "no usable CT image series" in st.get(job2.id).error


@pytest.mark.slow
def test_worker_demo_in_process(tmp_path):
    from damu.service.worker import run_job

    s = Settings(data_dir=tmp_path, log_json=False, mode="offline")
    st = JobStore(tmp_path)
    job = st.create("demo", {"case": "lung", "deformable": False})
    st.claim_next()
    run_job(job.id, s.model_dump(mode="json"))
    j = st.get(job.id)
    assert j.state == "succeeded" and j.result_status == "DRAFT_READY_FOR_PHYSICIAN_REVIEW"
    ev = json.loads((st.job_dir(job.id) / "output" / "evaluation.json").read_text())
    assert ev["dice"] > 0.93
