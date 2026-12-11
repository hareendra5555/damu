"""Run Damu on prepared RIDER cases and grade each draft against the radiation oncologist's retest outline.

Also reports a yardstick: the oncologist's own test outline carried onto the retest scan with the same alignment.
Usage: python scripts/rider/evaluate_rider.py CASES_DIR OUT_DIR   (cases from `damu rider-prepare`)
Models are chosen as in `damu run` (DAMU_MODE, API keys, DAMU_LESION_MODEL).
"""
import json
import logging
import sys
import time
from pathlib import Path

from damu.config import get_settings
from damu.imaging.registration import refine_locally, register, transfer_mask
from damu.io.dicom_io import load_ct_series
from damu.pipeline import PipelineConfig, run_pipeline
from damu.qa.evaluate import compare, evaluate_rtstruct, reference_on_grid

logging.disable(logging.WARNING)
res = []
for cd in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "cases").iterdir()):
    info = json.loads((cd / "case.json").read_text())
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out") / cd.name
    t0 = time.time()
    # settings come from the environment / .env: with ANTHROPIC_API_KEY set Claude reads the report and adjudicates;
    # with `pip install "damu[local]"` the free lesion network is the second finder and second outline
    qa = run_pipeline(info["diag_ct"], cd / "report.txt", info["planning_ct"], out,
                      PipelineConfig.from_settings(get_settings()))
    dt = time.time() - t0
    t = qa["targets"][0] if qa["targets"] else {}
    ev = evaluate_rtstruct(qa["rtstruct"], info["planning_ct"], cd / "ground_truth/gtv_planning.nii.gz") if qa.get("rtstruct") else None
    # yardstick: oncologist's own test outline, aligned onto the retest scan, vs their retest outline
    d, p = load_ct_series(info["diag_ct"]), load_ct_series(info["planning_ct"])
    reg = register(p, d)
    gd = reference_on_grid(d, cd / "ground_truth/gtv_diag.nii.gz")
    reg = refine_locally(p, d, reg, transfer_mask(gd, d, p, reg)).result
    doc = compare(transfer_mask(gd, d, p, reg),
                  reference_on_grid(p, cd / "ground_truth/gtv_planning.nii.gz"), p.spacing)
    r = {"patient": cd.name, "status": qa["status"], "seconds": round(dt), "damu": ev, "doctor_vs_doctor": doc,
         "chosen": t.get("decision", {}).get("selected_candidate_id"), "rationale": t.get("decision", {}).get("rationale"),
         "blocking": t.get("blocking_issues"), "notes": t.get("notes"), "metrics": t.get("metrics"),
         "n_candidates": len(t.get("candidates", [])), "slices_sent": t.get("localisation", {}).get("slices_sent"),
         "seg": t.get("diag_segmentation"), "tumour_match": t.get("tumour_match"), "candidates": [(c["candidate_id"], c["score"], c["extent_mm"], c["hard_violations"]) for c in t.get("candidates", [])[:5]], "refine": t.get("planning_refinement"), "reg_ncc": qa.get("registration", {}).get("ncc_body")}
    res.append(r)
    print(json.dumps({k: r[k] for k in ("patient", "status", "seconds", "chosen", "blocking", "reg_ncc")}))
    print("   damu:", ev and {k: ev[k] for k in ("dice", "hd95_mm", "centroid_error_mm", "volume_pred_cc", "volume_ref_cc")})
    print("   doctor vs doctor:", {k: doc[k] for k in ("dice", "hd95_mm", "centroid_error_mm")})
Path("real_results.json").write_text(json.dumps(res, indent=1, default=str))
