"""Run Damu on prepared RIDER cases and grade each draft against the radiation oncologist's retest outline.

Also reports a yardstick: the oncologist's own test outline carried onto the retest scan with the same alignment.
Usage: python scripts/rider/evaluate_rider.py CASES_DIR OUT_DIR [PATIENT ...] [--rerun]
  cases come from `damu rider-prepare`; name patients to run only those.
  Results are saved to real_results.json after every patient, and patients already in it are skipped, so an
  interrupted run can simply be started again. --rerun repeats them.
Models are chosen as in `damu run` (DAMU_MODE, API keys in .env, DAMU_LESION_MODEL, DAMU_LESION_DEVICE).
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
args = [a for a in sys.argv[1:] if a != "--rerun"]
rerun = "--rerun" in sys.argv[1:]
cases, out_root, only = Path(args[0] if args else "cases"), Path(args[1] if len(args) > 1 else "out"), set(args[2:])
results_file = Path("real_results.json")
res = {r["patient"]: r for r in json.loads(results_file.read_text())} if results_file.is_file() else {}
for cd in sorted(c for c in cases.iterdir() if (c / "case.json").is_file()):
    if only and cd.name not in only:
        continue
    if cd.name in res and not rerun:
        print(f"{cd.name}: already in {results_file} (add --rerun to repeat)")
        continue
    info = json.loads((cd / "case.json").read_text())
    out = out_root / cd.name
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
    r = {"patient": cd.name, "status": qa["status"], "seconds": round(dt), "reasoner": qa["providers"]["reasoner"],
         "lesion_device": qa.get("lesion_device"), "damu": ev, "doctor_vs_doctor": doc,
         "chosen": t.get("decision", {}).get("selected_candidate_id"), "rationale": t.get("decision", {}).get("rationale"),
         "blocking": t.get("blocking_issues"), "notes": t.get("notes"), "metrics": t.get("metrics"),
         "n_candidates": len(t.get("candidates", [])), "slices_sent": t.get("localisation", {}).get("slices_sent"),
         "seg": t.get("diag_segmentation"), "tumour_match": t.get("tumour_match"), "candidates": [(c["candidate_id"], c["score"], c["extent_mm"], c["hard_violations"]) for c in t.get("candidates", [])[:5]], "refine": t.get("planning_refinement"), "reg_ncc": qa.get("registration", {}).get("ncc_body")}
    res[cd.name] = r
    results_file.write_text(json.dumps(list(res.values()), indent=1, default=str))
    print(json.dumps({k: r[k] for k in ("patient", "status", "seconds", "reasoner", "lesion_device", "chosen",
                                        "blocking", "reg_ncc")}))
    keys = ("dice", "hd95_mm", "mda_mm", "centroid_error_mm", "volume_ratio")
    print("   damu:", ev and {k: ev[k] for k in (*keys, "volume_pred_cc", "volume_ref_cc")})
    print("   doctor vs doctor:", {k: doc[k] for k in keys})
