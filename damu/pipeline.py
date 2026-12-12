"""End-to-end orchestration: report + diagnostic CT + planning CT -> DRAFT RTSTRUCT on the planning CT."""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from damu import __version__
from damu.config import Settings
from damu.fusion import learned_finder
from damu.fusion.localize import SearchConfig, search
from damu.imaging import nodule_net
from damu.imaging.anatomy import Anatomy, compute_anatomy, laterality_at, lung_hull
from damu.imaging.registration import refine_locally, register, transfer_mask
from damu.imaging.render import overlay_montage, window_for
from damu.imaging.segmentation import (
    fuse_with_learned_core,
    mask_extent_mm,
    max_axial_diameter_mm,
    refine_on_planning,
    segment_lesion,
)
from damu.io.dicom_io import CTSeries, DicomError, load_ct_series
from damu.io.report import load_report
from damu.io.rtstruct import RoiSpec, write_rtstruct
from damu.llm.base import AuditLog, CallBudget, ImageLocalizer, LLMError, ReportReasoner
from damu.llm.schemas import Finding, FusionDecision, Laterality, QAReview

log = logging.getLogger("damu")

ROI_COLORS = [(255, 0, 0), (255, 128, 0), (255, 0, 255), (0, 200, 255)]


class PipelineError(RuntimeError):
    pass


QA_SCHEMA_VERSION = "1.3"
ProgressFn = Callable[[str], None]


@dataclass
class PipelineConfig:
    mode: str = "auto"  # auto | live | offline
    claude_model: str | None = None
    gemini_model: str | None = None
    send_pdf: bool = False  # send the raw PDF (contains PHI) to Claude instead of redacted text
    deformable: bool = False
    lesion_model: str = "auto"  # auto | off | required: free local lung-lesion network (damu[local])
    lesion_device: str = "auto"  # auto | cpu | cuda | mps: where that network runs (mps = Apple-silicon GPU)
    min_cnr: float = 3.0
    allow_patient_mismatch: bool = False
    visual_review: bool = True
    llm_timeout_s: float = 120.0
    llm_max_attempts: int = 3
    max_model_calls: int | None = 200
    max_localizer_failure_rate: float = 0.25
    min_replan_dice: float = 0.6  # planning re-delineation must overlap the carried contour at least this much
    search: SearchConfig = field(default_factory=SearchConfig)

    @classmethod
    def from_settings(cls, s: Settings, **overrides) -> PipelineConfig:
        cfg = cls(mode=s.mode, claude_model=s.claude_model, gemini_model=s.gemini_model, send_pdf=s.send_pdf,
                  deformable=s.deformable, lesion_model=s.lesion_model, lesion_device=s.lesion_device,
                  min_cnr=s.min_cnr, llm_timeout_s=s.llm_timeout_s, llm_max_attempts=s.llm_max_attempts, max_model_calls=s.max_model_calls_per_job,
                  search=SearchConfig(coarse_slices=s.coarse_slices, workers=s.localizer_workers))
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


def make_providers(cfg: PipelineConfig, audit: AuditLog,
                   budget: CallBudget | None = None) -> tuple[ReportReasoner, ImageLocalizer]:
    from damu.config import load_env_file
    from damu.llm.offline import ClassicalLocalizer, RuleBasedReasoner

    load_env_file()  # API keys kept in .env
    has_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_gemini = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if cfg.mode == "live" and not (has_claude and has_gemini):
        raise PipelineError("mode=live needs ANTHROPIC_API_KEY and GEMINI_API_KEY (or GOOGLE_API_KEY)")
    use_claude = cfg.mode == "live" or (cfg.mode == "auto" and has_claude)
    use_gemini = cfg.mode == "live" or (cfg.mode == "auto" and has_gemini)
    reasoner: ReportReasoner
    localizer: ImageLocalizer
    if use_claude:
        from damu.llm.claude import DEFAULT_CLAUDE_MODEL, ClaudeReasoner

        reasoner = ClaudeReasoner(model=cfg.claude_model or DEFAULT_CLAUDE_MODEL, audit=audit, send_pdf=cfg.send_pdf,
                                  timeout_s=cfg.llm_timeout_s, max_attempts=cfg.llm_max_attempts, budget=budget)
    else:
        reasoner = RuleBasedReasoner()
    if use_gemini:
        from damu.llm.gemini import DEFAULT_GEMINI_MODEL, GeminiLocalizer

        localizer = GeminiLocalizer(model=cfg.gemini_model or DEFAULT_GEMINI_MODEL, audit=audit,
                                    timeout_s=cfg.llm_timeout_s, max_attempts=cfg.llm_max_attempts, budget=budget)
    else:
        localizer = ClassicalLocalizer()
    return reasoner, localizer


def _laterality(ct: CTSeries, anat: Anatomy, mask: np.ndarray) -> Laterality:
    k, r, c = np.nonzero(mask)
    return laterality_at(ct, anat, ct.physical(k.mean(), r.mean(), c.mean()))


def _save_mask(ct: CTSeries, mask: np.ndarray, path: Path) -> None:
    sitk.WriteImage(ct.mask_image(mask), str(path), useCompression=True)


def _check_same_patient(diag: CTSeries, plan: CTSeries, allow: bool) -> list[str]:
    a, b = str(getattr(diag.header, "PatientID", "")), str(getattr(plan.header, "PatientID", ""))
    if a and b and a != b:
        msg = f"PatientID differs between diagnostic ({a}) and planning ({b}) CT"
        if not allow:
            raise PipelineError(msg + " - refusing to run (use --allow-patient-mismatch only if IDs are "
                                      "known aliases of the same patient)")
        return [msg]
    return []


def run_pipeline(diag_dir, report_path, planning_dir, out_dir, cfg: PipelineConfig | None = None, *,
                 reasoner: ReportReasoner | None = None, localizer: ImageLocalizer | None = None,
                 progress: ProgressFn | None = None) -> dict:
    """Run the full workflow. Raises PipelineError for input/infrastructure failures that prevent any
    result; per-target problems are reported in the returned QA dict instead."""
    cfg = cfg or PipelineConfig()
    if cfg.lesion_model == "required" and not nodule_net.available():
        raise PipelineError("lesion_model=required but the local lesion model is not installed "
                            "(pip install 'damu[local]')")
    say: ProgressFn = progress or (lambda stage: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    audit = AuditLog(out / "audit" / "model_calls.jsonl")
    budget = CallBudget(cfg.max_model_calls)
    own_providers = reasoner is None or localizer is None
    if reasoner is None or localizer is None:
        r_default, l_default = make_providers(cfg, audit, budget)
        reasoner = reasoner or r_default
        localizer = localizer or l_default
    if cfg.search.debug_dir is None:
        cfg.search.debug_dir = out / "debug_localisation"
    timings: dict[str, float] = {}
    t0 = time.time()

    def lap(name):
        nonlocal t0
        timings[name] = round(time.time() - t0, 2)
        t0 = time.time()

    say("loading inputs")
    try:
        report = load_report(report_path)
        diag = load_ct_series(diag_dir)
        plan = load_ct_series(planning_dir)
    except (DicomError, OSError, ValueError) as e:
        raise PipelineError(f"input error: {e}") from e
    global_warnings = _check_same_patient(diag, plan, cfg.allow_patient_mismatch)
    if diag.series_uid == plan.series_uid:
        global_warnings.append("diagnostic and planning inputs are the same CT series")
    lap("load")

    say("reading report")
    try:
        parsed = reasoner.parse_report(report)
    except LLMError as e:
        raise PipelineError(f"report parsing failed: {e}") from e
    targets = [f for f in parsed.findings if f.is_target]
    lap("report_parse")
    log.info("report: %d findings, %d target(s)", len(parsed.findings), len(targets))

    qa: dict = {
        "schema_version": QA_SCHEMA_VERSION, "damu_version": __version__, "status": None, "providers": {"reasoner": reasoner.name, "localizer": localizer.name},
        "inputs": {"diagnostic_ct": str(diag_dir), "report": str(report_path), "planning_ct": str(planning_dir),
                   "diag_series_uid": diag.series_uid, "planning_series_uid": plan.series_uid,
                   "planning_frame_of_reference": plan.frame_of_reference_uid,
                   "series_selection_notes": {"diagnostic": diag.notes, "planning": plan.notes}},
        "lesion_model": ("lung nodule network (local)" if cfg.lesion_model != "off" and nodule_net.available()
                         else "not used"),
        "report": parsed.model_dump(), "targets": [], "warnings": global_warnings, "timings_s": timings,
        "disclaimer": "DRAFT contours for physician review only. Not approved for clinical use.",
    }
    if not targets:
        qa["status"] = "NO_TARGET_IN_REPORT"
        _finish(out, qa)
        return qa

    if cfg.lesion_model != "off" and any(f.organ == "lung" for f in targets):
        nodule_net.set_device(cfg.lesion_device)
        nodule_net.warm_up()  # load the local lesion network before the heavy imaging steps fill memory
    say("segmenting anatomy")
    anat_d = compute_anatomy(diag)
    anat_p = compute_anatomy(plan)
    lap("anatomy")
    say("registering diagnostic CT to planning CT")
    reg = register(plan, diag, anat_p.body, deformable=cfg.deformable)
    qa["registration"] = {"kind": reg.kind, "ncc_body": round(reg.ncc_body, 3), "metric": round(reg.metric_value, 4),
                          "optimizer": reg.stop_condition}
    lap("registration")

    rois: list[RoiSpec] = []
    if reg.ncc_body < 0.5:
        global_warnings.append(f"poor diagnostic-to-planning registration (NCC {reg.ncc_body:.2f})")
    for i, finding in enumerate(targets, start=1):
        say(f"target {i}/{len(targets)}: locating, adjudicating and contouring")
        entry = _process_target(i, finding, diag, plan, anat_d, anat_p, reg, reasoner, localizer, cfg, out)
        qa["targets"].append(entry)
        if entry.get("_mask") is not None:
            rois.append(RoiSpec(name=entry["roi_name"], mask=entry.pop("_mask"), color=ROI_COLORS[(i - 1) % 4],
                                interpreted_type="GTV", description=f"{finding.organ} {finding.laterality} DRAFT"))
        entry.pop("_mask", None)
        lap(f"target_{finding.finding_id}")

    qa["model_calls_used"] = budget.used if own_providers else None
    if rois:
        say("writing RTSTRUCT")
        path = write_rtstruct(plan, rois, out / "RTSTRUCT_DAMU_DRAFT.dcm")
        qa["rtstruct"] = str(path)
    statuses = [t["status"] for t in qa["targets"]]
    if not rois:
        qa["status"] = "NO_CONTOUR_PRODUCED"
    elif all(s == "DRAFT_READY" for s in statuses) and not global_warnings:
        qa["status"] = "DRAFT_READY_FOR_PHYSICIAN_REVIEW"
    else:
        qa["status"] = "DRAFT_NEEDS_ATTENTION"
    qa["lesion_device"] = nodule_net.device_name()  # cpu | cuda | mps; None when the network was not used
    _finish(out, qa)
    return qa


def _learned_fusion(ct: CTSeries, mask: np.ndarray, f: Finding, cfg: PipelineConfig) -> tuple[np.ndarray, dict]:
    """Cross-check `mask` against the free local lung-lesion network and fuse the two (see
    segmentation.fuse_with_learned_core). Returns (mask to use, info). info["used"] says whether the fused mask
    replaced the input; info["no_lesion"] is True when the network saw no lesion there."""
    info: dict = {"used": False}
    if cfg.lesion_model == "off" or f.organ != "lung" or not nodule_net.available():
        info["reason"] = "not applicable" if f.organ != "lung" else "local lesion model not enabled/installed"
        return mask, info
    k, r, c = np.nonzero(mask)
    try:
        cp = nodule_net.lesion_probability(ct, (k.mean(), r.mean(), c.mean()), mask_extent_mm(mask, ct) / 2)
    except Exception as e:  # optional component: never take the case down, but say so
        log.warning("local lesion model failed: %s", e)
        info["reason"] = f"local lesion model failed: {type(e).__name__}: {e}"
        return mask, info
    res = fuse_with_learned_core(ct, mask, cp.prob, cp.lo, cp.hi)
    info.update({"used": bool(res.ok), "stats": res.stats, "warnings": res.warnings,
                 "no_lesion": (not res.ok) and "learned_core_cc" in res.stats and not res.stats.get("weak_support")})
    return (res.mask if res.ok else mask), info


def _process_target(i: int, f: Finding, diag: CTSeries, plan: CTSeries, anat_d: Anatomy, anat_p: Anatomy, reg,
                     reasoner: ReportReasoner, localizer: ImageLocalizer, cfg: PipelineConfig, out: Path) -> dict:
    entry: dict = {"finding": f.model_dump(), "roi_name": f"DRAFT_GTV{i}", "status": None, "blocking_issues": [],
                   "notes": []}
    # 1. image-model search on the diagnostic CT (the better image: contrast, thin slices, radiologist's own)
    try:
        sr = search(diag, anat_d, f, localizer, cfg.search)
    except LLMError as e:
        entry["status"] = "NOT_CONTOURED"
        entry["blocking_issues"].append(f"image model unavailable: {e}")
        return entry
    entry["localisation"] = {"slices_sent": sr.calls, "window": sr.window, "referenced_slices": sr.referenced_k,
                             "n_boxes": len(sr.boxes), "failed_calls": len(sr.errors), "errors": sr.errors[:5]}
    if sr.failure_rate > cfg.max_localizer_failure_rate:
        entry["status"] = "NOT_CONTOURED"
        entry["blocking_issues"].append(f"image model failed on {len(sr.errors)}/{sr.attempted} slices; "
                                        "evidence incomplete, not guessing")
        return entry
    # 1b. the free local 3D network sweeps the reported lung as a second, independent finder
    if cfg.lesion_model != "off" and f.organ == "lung" and nodule_net.available():
        try:
            net_cands, entry["learned_finder"] = learned_finder.find_candidates(diag, anat_d, f, sr.referenced_k)
            sr.candidates = learned_finder.merge_candidates(sr.candidates, net_cands)
        except Exception as e:  # optional component: report and carry on with the image model's candidates
            log.warning("local lesion finder failed: %s", e)
            entry["learned_finder"] = {"used": False, "reason": f"{type(e).__name__}: {e}"}
    entry["candidates"] = [c.model_dump() for c in sr.candidates[:8]]
    if not sr.candidates:
        entry["status"] = "NOT_CONTOURED"
        entry["blocking_issues"].append("image model found no lesion candidates")
        return entry

    # 2. constrained adjudication (Claude): pick a candidate id or abstain
    context = {"diagnostic_ct": {"slices": int(diag.array.shape[0]), "slice_spacing_mm": round(diag.spacing[2], 2),
                                 "pixel_mm": round(diag.spacing[0], 3)},
               "referenced_slice_indices": sr.referenced_k, "slices_examined": sr.calls,
               "coordinate_note": "center_mm in DICOM patient coordinates (LPS) of the diagnostic CT; laterality "
                                  "measured from the body midline"}
    shortlist = sr.candidates[:8]
    try:
        decision = reasoner.adjudicate(f, shortlist, context)
    except LLMError as e:
        decision = FusionDecision(finding_id=f.finding_id, selected_candidate_id=None, confidence=0.0,
                                  rationale=f"adjudication failed: {e}", concerns=["adjudicator error"])
    entry["decision"] = decision.model_dump()
    chosen = next((c for c in shortlist if c.candidate_id == decision.selected_candidate_id), None)
    if decision.selected_candidate_id and chosen is None:
        entry["blocking_issues"].append(f"adjudicator returned unknown candidate {decision.selected_candidate_id}")
    if chosen is None:
        entry["status"] = "NOT_CONTOURED"
        entry["blocking_issues"].append("no candidate selected: " + decision.rationale)
        return entry
    if chosen.hard_violations:
        entry["status"] = "NOT_CONTOURED"
        entry["blocking_issues"].append("selected candidate violates hard constraints: " + "; ".join(chosen.hard_violations))
        return entry
    if chosen.candidate_id != shortlist[0].candidate_id:
        entry["notes"].append(f"adjudicator chose {chosen.candidate_id} over heuristic top {shortlist[0].candidate_id}")

    # 3. deterministic delineation on the diagnostic CT
    allowed = lung_hull(anat_d) if f.organ == "lung" and anat_d.lungs.any() else None  # keep out of chest wall
    seg = segment_lesion(diag, chosen.center_mm, chosen.extent_mm, reported_size_mm=f.size_mm or None,
                         allowed=allowed)
    entry["diag_segmentation"] = {"stats": seg.stats, "warnings": seg.warnings}
    if not seg.ok:
        entry["status"] = "NOT_CONTOURED"
        entry["blocking_issues"].append("delineation on diagnostic CT failed: " + "; ".join(seg.warnings))
        return entry
    # 3b. independent second delineation (free local lesion network), fused with the first
    diag_mask, learned_d = _learned_fusion(diag, seg.mask, f, cfg)
    entry["diag_learned_model"] = learned_d
    entry["notes"].extend(learned_d.get("warnings", []))
    if learned_d.get("no_lesion"):
        entry["blocking_issues"].append("the independent lesion model sees no tumour at the chosen location on the "
                                        "diagnostic CT; the contour comes from intensity rules alone")
    _save_mask(diag, diag_mask, out / "masks" / f"{entry['roi_name']}_diagnostic.nii.gz")

    # 4. carry the contour to the planning CT
    prior = transfer_mask(diag_mask, diag, plan, reg)
    if not prior.any():
        entry["status"] = "NOT_CONTOURED"
        entry["blocking_issues"].append("contour falls outside the planning CT after registration")
        return entry
    # tumour-centred match: breathing can move the tumour relative to the bones between the two scans
    local = refine_locally(plan, diag, reg, prior)
    entry["tumour_match"] = {"used": local.used, "shift_mm": local.shift_mm, "score_before": round(local.ncc_before, 3),
                             "score_after": round(local.ncc_after, 3), "reason": local.reason}
    if local.used:
        prior = transfer_mask(diag_mask, diag, plan, local.result)
        entry["notes"].append(f"tumour re-located on the planning CT by a tumour-centred match (shift "
                              f"{local.shift_mm} mm, likely breathing); correlation {local.ncc_before:.2f} -> "
                              f"{local.ncc_after:.2f}")

    # 4b. re-draw the edge on the planning CT itself (that is the scan the contour is used on). The carried
    # contour says where the lesion is; the planning image says where its edge is today.
    final, learned_p = _learned_fusion(plan, prior, f, cfg)
    if learned_p["used"]:
        inter = float((final & prior).sum())
        d = 2 * inter / max(1.0, float(final.sum() + prior.sum()))
        ratio = float(final.sum() / max(1, prior.sum()))
        learned_p["dice_vs_carried"] = round(d, 3)
        learned_p["volume_ratio_vs_carried"] = round(ratio, 3)
        if d < cfg.min_replan_dice or not (0.6 <= ratio <= 1.6):
            learned_p["used"] = False
            final = prior
            entry["notes"].append(f"planning-CT re-delineation disagrees with the carried contour (overlap {d:.2f}, "
                                  f"volume ratio {ratio:.2f}); carried contour kept - check for breathing motion "
                                  "or change between the scans")
    elif learned_p.get("no_lesion"):
        entry["blocking_issues"].append("the independent lesion model sees no tumour under the carried contour on "
                                        "the planning CT; check the alignment of the two scans")
    entry["planning_learned_model"] = learned_p
    if learned_p["used"]:
        entry["notes"].extend(learned_p.get("warnings", []))
        ref_used = True
        entry["planning_refinement"] = {"used": True, "method": "local lesion network + carried contour"}
    else:
        ref = refine_on_planning(plan, prior, min_cnr=cfg.min_cnr)
        final = ref.mask if ref.ok else prior
        ref_used = bool(ref.ok)
        entry["planning_refinement"] = {"used": ref_used, "method": "intensity rules", "stats": ref.stats,
                                        "warnings": ref.warnings}
        entry["notes"].extend(ref.warnings)
    _save_mask(plan, final, out / "masks" / f"{entry['roi_name']}_planning.nii.gz")

    # 5. metrics + reviews
    k, r, c = np.nonzero(final)
    centroid = plan.physical(k.mean(), r.mean(), c.mean())
    vol_cc = float(final.sum() * np.prod(plan.spacing) / 1000)
    ext = mask_extent_mm(final, plan)
    rep_max = max(f.size_mm) if f.size_mm else None
    metrics = {
        "volume_cc": round(vol_cc, 2), "extent_mm_xyz": [round(float(v), 1) for v in ext],
        "max_axial_diameter_mm": round(max_axial_diameter_mm(final, plan), 1),
        "reported_size_mm": f.size_mm, "size_ratio_vs_report": round(float(ext.max() / rep_max), 2) if rep_max else None,
        "centroid_planning_mm": [round(float(v), 1) for v in centroid],
        "laterality_measured": _laterality(plan, anat_p, final), "registration_ncc": round(reg.ncc_body, 3),
        "registration_kind": reg.kind, "refined_on_planning_ct": ref_used,
        "second_method_agreement": {"diagnostic": learned_d.get("stats", {}).get("agreement_dice"),
                                    "planning_vs_carried": learned_p.get("dice_vs_carried")},
        "candidate_score": chosen.score, "adjudication_confidence": decision.confidence,
    }
    entry["metrics"] = metrics
    w = window_for(f.organ, f.attenuation)
    plan_png = overlay_montage(plan, final, w, title=f"{entry['roi_name']} on planning CT (DRAFT)")
    diag_png = overlay_montage(diag, diag_mask, w, title=f"{entry['roi_name']} on diagnostic CT")
    (out / "overlays" / f"{entry['roi_name']}_planning.png").write_bytes(plan_png)
    (out / "overlays" / f"{entry['roi_name']}_diagnostic.png").write_bytes(diag_png)

    reviews: list[QAReview] = []
    for fn in (lambda: reasoner.final_review(f, metrics, plan_png),
               (lambda: localizer.review_overlay(plan_png, f, metrics)) if cfg.visual_review else None):
        if fn is None:
            continue
        try:
            reviews.append(fn())
        except LLMError as e:
            reviews.append(QAReview(acceptable=None, issues=[f"review failed: {e}"], confidence=0.0, reviewer="error"))
            entry["blocking_issues"].append(f"automated review could not run: {e}")
    entry["reviews"] = [rv.model_dump() for rv in reviews]
    for rv in reviews:
        if rv.acceptable is False:
            entry["blocking_issues"].extend(f"[{rv.reviewer}] {x}" for x in rv.issues)
    if f.laterality in ("left", "right") and metrics["laterality_measured"] not in (f.laterality,):
        entry["blocking_issues"].append(f"measured laterality {metrics['laterality_measured']} != report {f.laterality}")
    entry["_mask"] = final
    entry["status"] = "DRAFT_READY" if not entry["blocking_issues"] else "DRAFT_NEEDS_ATTENTION"
    return entry


def _finish(out: Path, qa: dict) -> None:
    (out / "qa_report.json").write_text(json.dumps(qa, indent=2, default=str))
    (out / "summary.md").write_text(render_summary(qa))


def render_summary(qa: dict) -> str:
    L = ["# Damu draft contour report\n", f"**Status:** `{qa['status']}`  ", f"**Providers:** reasoner "
         f"`{qa['providers']['reasoner']}`, localiser `{qa['providers']['localizer']}`\n",
         f"> {qa['disclaimer']}\n"]
    if qa.get("registration"):
        r = qa["registration"]
        L.append(f"Registration: {r['kind']}, NCC(body) {r['ncc_body']}\n")
    for w in qa.get("warnings", []):
        L.append(f"- WARNING: {w}")
    L.append("## Report findings\n")
    L.append("| id | target | organ | side | sub-site | size (mm) |\n|---|---|---|---|---|---|")
    for f in qa["report"]["findings"]:
        L.append(f"| {f['finding_id']} | {'yes' if f['is_target'] else 'no'} | {f['organ']} | {f['laterality']} | "
                 f"{f['sublocation'] or ''} | {' x '.join(f'{s:g}' for s in f['size_mm'])} |")
    for t in qa["targets"]:
        L.append(f"\n## {t['roi_name']} - {t['status']}\n")
        L.append(f"Finding: {t['finding']['description']}\n")
        if "decision" in t:
            d = t["decision"]
            L.append(f"Adjudication: candidate `{d['selected_candidate_id']}` (confidence {d['confidence']}): "
                     f"{d['rationale']}\n")
        if "metrics" in t:
            m = t["metrics"]
            L.append(f"Volume {m['volume_cc']} cc; extent {m['extent_mm_xyz']} mm; max axial diameter "
                     f"{m['max_axial_diameter_mm']} mm; reported {m['reported_size_mm']} mm; side {m['laterality_measured']}; "
                     f"refined on planning CT: {m['refined_on_planning_ct']}\n")
        for b in t["blocking_issues"]:
            L.append(f"- BLOCKING: {b}")
        for n in t["notes"]:
            L.append(f"- note: {n}")
        for rv in t.get("reviews", []):
            L.append(f"- review by {rv['reviewer']}: acceptable={rv['acceptable']} {'; '.join(rv['issues'])}")
    L.append(f"\nTimings (s): {qa['timings_s']}")
    return "\n".join(L) + "\n"
