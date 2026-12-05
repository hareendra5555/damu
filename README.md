# Project Damu — Gula's assistant

Drafts **tumour (GTV) contours on the radiation-oncology planning CT** from the radiologist's diagnostic
CT and report, by fusing **Claude** (language + clinical reasoning) and **Gemini** (visual lesion
detection), with deterministic imaging code doing everything that must be exact.

```
INPUT   radiologist CT (DICOM) + radiology report (PDF/text) + radiation-oncology planning CT (DICOM)
OUTPUT  RTSTRUCT_DAMU_DRAFT.dcm  - DICOM RT Structure Set on the planning CT (ApprovalStatus UNAPPROVED)
        qa_report.json / summary.md, overlay PNGs, NIfTI masks, full model-call audit log
```

> **Research prototype — not a medical device.** Every contour is an unapproved draft that the treating
> radiation oncologist must review, edit and approve in the TPS.

---

## 1. The fusion problem and how Damu solves it

No single model can do this task reliably. A radiologist's report says *what* and roughly *where*
("3.2 cm spiculated mass, right lower lobe, posterior basal segment, series 2 image 57"). The image shows
*exactly where*, but it also shows benign nodules, cysts, vessels and bowel. The planning CT is a different
scan: different day, couch, pose, field of view, slice spacing, and often no contrast.

Damu gives each component the job it is best at, and **no LLM ever outputs a coordinate that goes straight
into the RTSTRUCT**:

| Step | Who | What | Why this split |
|---|---|---|---|
| 1. Read report | **Claude** | Report → typed lesion records: organ, side, sub-site, size (mm), image refs, attenuation, *is this a treatment target?* (primary/suspicious vs benign/incidental) | Language understanding and clinical judgement about which lesion is the target |
| 2. Find lesions | **Gemini** | Boxes (`box_2d`, 0–1000) for **every** focal lesion on rendered axial slices, flagging ones matching the description. Coarse survey → native-resolution pass through plausible candidates | Gemini's native object detection |
| 3. Ground the boxes | deterministic | Boxes → 3D candidates; measured from the CT: true patient side (body midline in DICOM LPS), lung/abdomen context, core/shell HU, size, distance to the referenced image | LLM statements become verifiable numbers |
| 4. Adjudicate | **Claude** | Picks one `candidate_id` **or abstains**; cannot invent coordinates | Reasoning over conflicting evidence. Abstaining costs a human review; a wrong pick risks a geographic miss |
| 5. Guard | deterministic | Hard-constraint check (wrong side, air/bone density, opposite attenuation, size ×2.5, lung vs abdomen) overrides any selection | Defence in depth against model error |
| 6. Delineate | deterministic | Seeded 3D two-class segmentation on the **diagnostic** CT (contrast, thin slices), search region sized from box ∪ reported size | Millimetre-accurate boundaries; LLMs are not reliable at this |
| 7. Map | deterministic | Rigid (optional B-spline) MI registration diagnostic → planning CT; contour resampled | Different frame of reference and pose |
| 8. Refine | deterministic | Re-delineate on the planning CT **only if** the lesion is conspicuous there (CNR ≥ 3) and agrees with the mapped prior | e.g. liver lesion on a non-contrast planning CT: keep the contrast CT boundary |
| 9. QA | **Claude** (+ vision) & **Gemini** | Both review the overlay montage and measurements (size vs report, side, registration NCC) | Two independent reviewers catch different errors |
| 10. Write | deterministic | RTSTRUCT bound to planning CT study, frame of reference and every slice SOP UID; `DRAFT_GTV1…` | TPS-importable |

```mermaid
flowchart LR
  R[Report PDF] -->|redacted text| C1[Claude: parse findings]
  D[Diagnostic CT] --> S[Render slices] --> G[Gemini: box lesions]
  C1 -->|target findings| G
  G --> F[3D candidates + CT-measured features]
  C1 --> A[Claude: adjudicate / abstain]
  F --> A --> H{hard-constraint guard}
  H -->|pass| SEG[3D segmentation on diagnostic CT]
  D --> REG[Registration]
  P[Planning CT] --> REG
  SEG --> REG --> REF[Refine on planning CT if CNR allows]
  REF --> QA[Claude + Gemini overlay QA] --> RT[RTSTRUCT DRAFT, UNAPPROVED]
```

## 2. Quick start

```bash
pip install -e ".[live,dev]"            # Python >= 3.10

# synthetic test patient (diagnostic CT, planning CT in a different pose, PDF report, ground truth)
damu phantom --case lung --out data/lung          # or --case liver

# offline (no keys): deterministic stand-ins for Claude/Gemini
damu run --mode offline --diag-ct data/lung/diag_ct --report data/lung/report.pdf \
         --planning-ct data/lung/planning_ct --out out/lung

# live: Claude + Gemini
export ANTHROPIC_API_KEY=...  GEMINI_API_KEY=...
damu run --mode live --diag-ct ... --report ... --planning-ct ... --out out/lung \
         [--claude-model claude-opus-5-5] [--gemini-model gemini-4-carbon] [--deformable]

# score against a reference contour (phantom ground truth or an expert's mask)
damu evaluate --rtstruct out/lung/RTSTRUCT_DAMU_DRAFT.dcm --planning-ct data/lung/planning_ct \
              --reference data/lung/ground_truth/gtv_planning.nii.gz
```

`--mode auto` (default) uses each live model whose API key is present and the offline stand-in otherwise.
Exit code 0 means an RTSTRUCT was written; check `status` in `qa_report.json`:
`DRAFT_READY_FOR_PHYSICIAN_REVIEW`, `DRAFT_NEEDS_ATTENTION`, `NO_CONTOUR_PRODUCED`, `NO_TARGET_IN_REPORT`.

### Outputs (`--out`)
```
RTSTRUCT_DAMU_DRAFT.dcm         import into the TPS with the planning CT
qa_report.json, summary.md      findings, candidates, decision + rationale, metrics, reviews, blocking issues
overlays/DRAFT_GTV1_{planning,diagnostic}.png
masks/*.nii.gz                  diagnostic- and planning-space masks
debug_localisation/*.png        every slice sent to the image model with returned boxes
audit/model_calls.jsonl         every prompt/response, model id, latency, image hashes
```

## 3. Validation (synthetic phantoms)

Each phantom has a target and a benign distractor. The planning CT is a separate study and frame of
reference, rotated (2°, −1.5°, 4°), shifted, with a different FOV and slice spacing, no IV contrast and more
noise. Ground truth is analytic.

| Case | Target / distractor | Dice | HD95 | Centroid err. | Status |
|---|---|---|---|---|---|
| Lung | 3.2 cm spiculated RLL mass / 7 mm LUL granuloma | 0.983 | 1.25 mm | 0.03 mm | DRAFT_READY |
| Liver | 4.4 cm hypodense seg-7 mass / 1.2 cm seg-3 cyst; non-contrast planning CT | 0.973 | 1.25 mm | 0.11 mm | DRAFT_READY |
| 3 noise seeds × both cases | — | 0.973–0.983 | 1.25 mm | ≤ 0.1 mm | all READY |
| Report laterality falsified (“left”) | — | — | — | — | **abstained**, no RTSTRUCT |

Registration target error: < 0.05 mm. HD95 of 1.25 mm is one planning-CT pixel. These numbers are from
`damu evaluate` in offline mode; the same pipeline runs through the live Claude/Gemini adapters in the test
suite via fake SDK clients.

`pytest` (19 tests, ~2.5 min) covers: report parsing and PHI redaction; DICOM geometry and instance mapping;
registration accuracy; segmentation; RTSTRUCT round trip **cross-checked with rt-utils**, an independent
reader; both full pipelines against ground truth; the live Claude/Gemini code paths through fake SDK
clients (forced tool calls, `$ref`-free schemas, fenced-JSON handling, retry on malformed output, audit log
free of MRN); and the safety behaviours (abstention, guard overriding a reckless adjudicator,
benign-only report, patient-ID mismatch refusal, live mode without keys).

## 4. Safety design

* **Draft only**: ROI names `DRAFT_GTVn`, `ApprovalStatus = UNAPPROVED`, `ROIGenerationAlgorithm = AUTOMATIC`, series "NOT APPROVED".
* **Constrained LLMs**: every output is validated against a pydantic schema. Claude can only choose among
  measured candidates or abstain, and a deterministic guard can veto it.
* **Abstain over guess**: contradictions (side, organ, density, size) yield `NOT_CONTOURED` with reasons, not a contour.
* **Wrong-patient guard**: refuses to run if diagnostic and planning PatientIDs differ (`--allow-patient-mismatch` to override aliases).
* **PHI**: only rendered PNG pixels (no DICOM headers) go to Gemini. Claude gets regex-redacted report text
  unless `--send-pdf` is given (needed for scanned reports). The redactor is a safety net, not certified
  de-identification. Use BAA/zero-retention endpoints or the institution's de-identification service.
* **Auditability**: every model call is logged with prompt, response, model id and image hash.

## 5. Model choices

* Claude: `claude-opus-5-5` (default). Structured output via forced tool use.
* Gemini: `gemini-4-carbon` (Google's "multimodal precision" tier as of Nov 2026; `gemini-4-hydrogen` is
  cheaper and faster). Uses `response_json_schema`, `media_resolution=HIGH`, and the documented
  `box_2d = [ymin, xmin, ymax, xmax]` 0–1000 convention.
* Cost per target: about 30–50 single-slice Gemini calls (16 coarse + 7 around the referenced image + up to
  12 per plausible candidate) plus 3 Claude calls. Tune with `--coarse-slices` / `SearchConfig`.

## 6. Limitations and next steps (honest list)

1. **Validated on phantoms only.** Before any clinical use: retrospective validation on institutional cases
   (radiologist CT + report + approved clinical GTV), stratified by site, with Dice/HD95, geographic-miss
   rate and abstention rate as endpoints; then regulatory pathway (SaMD).
2. **Boundary engine.** The classical two-class segmenter is accurate for well-demarcated lesions, but it
   can leak where the tumour abuts tissue of similar density (chest wall, mediastinum, unenhanced organs).
   `segment_lesion` is the plug-in point for a promptable medical segmenter (MedSAM-2 / nnU-Net-based),
   prompted with the same fused box.
3. **Live-model performance on real CT is unmeasured here** (no API access from the build sandbox). The
   adapters are exercised end to end with fake clients. Measure Gemini box recall on your data first.
4. **Interval change** between the diagnostic and planning scans (growth, response, atelectasis) is handled
   only partially (planning-CT refinement + agreement check). Large changes are flagged, not solved.
5. Not yet supported: MR inputs, multiphase CT, nodal GTVn from station descriptions, multiple series
   selection heuristics, scanned reports without `--send-pdf`/OCR.
6. Deformable registration (`--deformable`) is available but off by default. On rigidly displaced anatomy it
   slightly lowered liver accuracy (Dice 0.95 vs 0.97), so enable it only when anatomy changed between scans.

## 7. Layout

```
damu/
  cli.py, pipeline.py          orchestration, provider selection, QA status, summary
  io/      dicom_io.py         CT series loading with slice/SOP bookkeeping
           report.py           PDF/text ingestion + PHI redaction
           rtstruct.py         RTSTRUCT writer/reader
  llm/     schemas.py          typed contracts (Finding, SliceBox, Candidate, FusionDecision, QAReview)
           prompts.py          all prompt text (reviewable by clinical/safety staff)
           claude.py, gemini.py live adapters;  offline.py  deterministic stand-ins
  fusion/  localize.py         coarse-to-fine slice search;  candidates.py  3D grounding + scoring + guard
  imaging/ anatomy.py, registration.py, segmentation.py, render.py
  qa/      evaluate.py         Dice / HD95 / centroid error
  phantom.py                   synthetic patients with ground truth
tests/                         pytest suite (fakes.py = fake Anthropic / google-genai clients)
```
