"""Job execution, run in a separate (spawned) process per job.

Isolation means a crash, memory blow-up or hung native call in one job cannot take down the API, and the
dispatcher can enforce a hard timeout by terminating the process.
"""
from __future__ import annotations

import json
import logging
import shutil
import traceback

from damu.config import Settings
from damu.io.archive import ArchiveError, safe_extract_zip
from damu.io.dicom_io import DicomError
from damu.logging_utils import configure_logging, job_id_var
from damu.pipeline import PipelineConfig, PipelineError, run_pipeline
from damu.service.jobs import JobStore

log = logging.getLogger("damu.worker")

# options a client may set per job (everything else comes from server settings)
ALLOWED_OPTIONS = {"deformable": bool, "visual_review": bool}


def _overrides(options: dict) -> dict:
    return {k: t(options[k]) for k, t in ALLOWED_OPTIONS.items() if k in options}


def run_job(job_id: str, settings_dict: dict) -> None:
    settings = Settings(**settings_dict)
    configure_logging(settings.log_level, settings.log_json)
    job_id_var.set(job_id)
    store = JobStore(settings.data_dir)
    job = store.get(job_id)
    if job is None:
        return
    jd = store.job_dir(job_id)
    inputs, out = jd / "inputs", jd / "output"
    limits = {"max_total_bytes": settings.max_upload_mb * 4 * 1024**2}
    log.info("job started", extra={"extra_fields": {"kind": job.kind}})
    try:
        if job.kind == "demo":
            from damu.phantom import make_phantom

            store.update(job_id, stage="generating synthetic patient")
            case = job.options.get("case", "lung")
            make_phantom(inputs / "phantom", case, seed=int(job.options.get("seed", 7)),
                         flip_diag=bool(job.options.get("flip_diag", False)))
            diag, plan, report = (inputs / "phantom" / "diag_ct", inputs / "phantom" / "planning_ct",
                                  inputs / "phantom" / "report.pdf")
        else:
            store.update(job_id, stage="unpacking uploads")
            for name in ("diag_ct", "planning_ct"):  # service uploads are always zips: extract strictly
                try:
                    safe_extract_zip(inputs / f"{name}.zip", inputs / name, **limits)
                except ArchiveError as e:
                    label = "diagnostic CT" if name == "diag_ct" else "planning CT"
                    raise ArchiveError(f"{label} upload: {e}") from e
            diag, plan = inputs / "diag_ct", inputs / "planning_ct"
            report = next(p for p in inputs.iterdir() if p.name.startswith("report."))

        cfg = PipelineConfig.from_settings(settings, **_overrides(job.options))
        qa = run_pipeline(diag, report, plan, out, cfg, progress=lambda stage: store.update(job_id, stage=stage))

        if job.kind == "demo" and qa.get("rtstruct"):
            from damu.qa.evaluate import evaluate_rtstruct

            ev = evaluate_rtstruct(qa["rtstruct"], plan, inputs / "phantom" / "ground_truth" / "gtv_planning.nii.gz")
            (out / "evaluation.json").write_text(json.dumps(ev, indent=2))
        store.finish(job_id, "succeeded", result_status=qa["status"])
        log.info("job finished", extra={"extra_fields": {"result_status": qa["status"]}})
    except (PipelineError, ArchiveError, DicomError, FileNotFoundError, StopIteration) as e:
        msg = str(e) or type(e).__name__
        log.warning("job failed: %s", msg)
        store.finish(job_id, "failed", error=msg)
    except Exception as e:  # bug: keep details in server logs, give the client a stable message
        log.error("job crashed: %s\n%s", e, traceback.format_exc())
        store.finish(job_id, "failed", error=f"internal error ({type(e).__name__}); see server logs")
    finally:
        if job.kind != "demo":  # data minimisation: uploaded images/report are not kept after processing
            shutil.rmtree(inputs, ignore_errors=True)
