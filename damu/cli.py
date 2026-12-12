"""Command line interface.

  damu phantom  --case lung --out data/lung
  damu run      --diag-ct data/lung/diag_ct --report data/lung/report.pdf --planning-ct data/lung/planning_ct --out out/lung
  damu evaluate --rtstruct out/lung/RTSTRUCT_DAMU_DRAFT.dcm --planning-ct data/lung/planning_ct \
                --reference data/lung/ground_truth/gtv_planning.nii.gz
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from damu import __version__


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="damu", description="Draft GTV contours from radiology CT + report onto a "
                                                         "radiotherapy planning CT (Claude + Gemini fusion).")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    ph = sub.add_parser("phantom", help="generate a synthetic test patient")
    ph.add_argument("--case", choices=["lung", "liver"], default="lung")
    ph.add_argument("--out", required=True)
    ph.add_argument("--seed", type=int, default=7)

    r = sub.add_parser("run", help="run the contouring pipeline")
    r.add_argument("--diag-ct", required=True, help="folder with the diagnostic (radiology) CT series")
    r.add_argument("--report", required=True, help="radiology report (.pdf or .txt)")
    r.add_argument("--planning-ct", required=True, help="folder with the RT planning CT series")
    r.add_argument("--out", required=True)
    r.add_argument("--mode", choices=["auto", "live", "offline"], default=None,
                   help="auto: use Claude/Gemini when API keys are set, offline stand-ins otherwise")
    r.add_argument("--claude-model", default=None)
    r.add_argument("--gemini-model", default=None)
    r.add_argument("--send-pdf", action="store_true", help="send the raw PDF to Claude (contains PHI; BAA required)")
    r.add_argument("--deformable", action="store_true", help="add B-spline deformable registration")
    r.add_argument("--lesion-model", choices=["auto", "off", "required"], default=None,
                   help="free local 3D lung-lesion network (pip install 'damu[local]'): second finder and second "
                        "delineation. auto = use it when installed")
    r.add_argument("--lesion-device", choices=["auto", "cpu", "cuda", "mps"], default=None,
                   help="where the lesion network runs. auto = NVIDIA GPU if present, else CPU; mps = the GPU of an "
                        "Apple-silicon Mac (much faster than its CPU)")
    r.add_argument("--coarse-slices", type=int, default=None)
    r.add_argument("--no-visual-review", action="store_true")
    r.add_argument("--allow-patient-mismatch", action="store_true")

    e = sub.add_parser("evaluate", help="compare an RTSTRUCT ROI with a reference mask")
    e.add_argument("--rtstruct", required=True)
    e.add_argument("--planning-ct", required=True)
    e.add_argument("--reference", required=True, help="reference mask (NIfTI/MHA) in planning CT space")
    e.add_argument("--roi", default=None)

    rp = sub.add_parser("rider-prepare", help="turn downloaded RIDER Lung CT test/retest data into Damu cases")
    rp.add_argument("--raw", required=True, help="folder the RIDER data was downloaded into")
    rp.add_argument("--out", required=True)

    sv = sub.add_parser("serve", help="run the HTTP API + web UI")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.cmd == "phantom":
        from damu.phantom import make_phantom

        print(json.dumps(make_phantom(a.out, a.case, a.seed), indent=2))
        return 0
    if a.cmd == "run":
        from damu.config import get_settings
        from damu.fusion.localize import SearchConfig
        from damu.pipeline import PipelineConfig, PipelineError, run_pipeline

        overrides = {"mode": a.mode or get_settings().mode, "visual_review": not a.no_visual_review,
                     "allow_patient_mismatch": a.allow_patient_mismatch}
        if a.claude_model:
            overrides["claude_model"] = a.claude_model
        if a.gemini_model:
            overrides["gemini_model"] = a.gemini_model
        if a.send_pdf:
            overrides["send_pdf"] = True
        if a.deformable:
            overrides["deformable"] = True
        if a.lesion_model:
            overrides["lesion_model"] = a.lesion_model
        if a.lesion_device:
            overrides["lesion_device"] = a.lesion_device
        cfg = PipelineConfig.from_settings(get_settings(), **overrides)
        if a.coarse_slices is not None:
            cfg.search = SearchConfig(coarse_slices=a.coarse_slices, workers=cfg.search.workers)
        try:
            qa = run_pipeline(a.diag_ct, a.report, a.planning_ct, a.out, cfg)
        except PipelineError as err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 2
        print(f"status: {qa['status']}")
        for t in qa["targets"]:
            print(f"  {t['roi_name']}: {t['status']}" + (f" - {'; '.join(t['blocking_issues'])}" if t["blocking_issues"] else ""))
        if qa.get("rtstruct"):
            print(f"RTSTRUCT: {qa['rtstruct']}")
        print(f"report:   {a.out}/summary.md")
        return 0 if qa.get("rtstruct") else 1
    if a.cmd == "rider-prepare":
        from damu.datasets.rider import prepare_all

        for info in prepare_all(a.raw, a.out):
            print(json.dumps({k: info[k] for k in ("patient_id", "report_facts", "gtv_volume_cc_planning")}))
        return 0
    if a.cmd == "serve":
        import uvicorn

        uvicorn.run("damu.service.app:app_factory", factory=True, host=a.host, port=a.port, proxy_headers=True,
                    forwarded_allow_ips="*", log_config=None, access_log=False)
        return 0
    if a.cmd == "evaluate":
        from damu.qa.evaluate import evaluate_rtstruct

        print(json.dumps(evaluate_rtstruct(a.rtstruct, a.planning_ct, a.reference, a.roi), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
