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
git clone https://github.com/hareendra5555/damu.git && cd damu
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[live,service,dev]"     # Python >= 3.10;  or: make install
pytest -q                                # optional: 63 tests, no keys or network needed

# web app + API on http://localhost:8000  (synthetic demo patients + your own uploads)
DAMU_API_KEYS=$(python -c "import secrets;print(secrets.token_urlsafe(24))") damu serve --port 8000

# or the command line
damu phantom --case lung --out data/lung          # synthetic patient with ground truth (or --case liver)
damu run --diag-ct data/lung/diag_ct --report data/lung/report.pdf \
         --planning-ct data/lung/planning_ct --out out/lung
damu evaluate --rtstruct out/lung/RTSTRUCT_DAMU_DRAFT.dcm --planning-ct data/lung/planning_ct \
              --reference data/lung/ground_truth/gtv_planning.nii.gz
```

Models: set `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` to use Claude and Gemini. Without them (or with
`--mode offline`) deterministic stand-ins run, so everything works without keys. All settings are
environment variables; see [`.env.example`](.env.example).

Low-cost setup: `DAMU_GEMINI_MODEL=gemini-4-hydrogen` (has a free tier on the Gemini API; free-tier
prompts may be used by Google, so use it only with public, anonymised data such as RIDER) and
`DAMU_CLAUDE_MODEL=claude-haiku-5-5`. `DAMU_MAX_MODEL_CALLS_PER_JOB` caps model calls per patient.

To update a local copy later: `git pull && pip install -e ".[live,service,dev]"`.

`qa_report.json` → `status`: `DRAFT_READY_FOR_PHYSICIAN_REVIEW`, `DRAFT_NEEDS_ATTENTION`,
`NO_CONTOUR_PRODUCED`, `NO_TARGET_IN_REPORT`.

### Outputs
```
RTSTRUCT_DAMU_DRAFT.dcm         import into the TPS with the planning CT
qa_report.json, summary.md      findings, candidates, decision + rationale, metrics, reviews, blocking issues
overlays/DRAFT_GTV1_{planning,diagnostic}.png
masks/*.nii.gz                  diagnostic- and planning-space masks
debug_localisation/*.png        every slice sent to the image model with the boxes it returned
audit/model_calls.jsonl         every prompt/response, model id, latency, image hashes
```

## 3. Web service and API

`damu serve` (or the Docker image) serves the web UI at `/`, interactive API docs at `/docs`, and:

| Method | Path | |
|---|---|---|
| POST | `/v1/jobs` | multipart `diag_ct` (.zip), `planning_ct` (.zip), `report` (.pdf/.txt), `options` (JSON: `deformable`, `visual_review`) → `202 {job_id}` |
| POST | `/v1/demo-jobs` | `{"case": "lung" \| "liver", "flip_diag": false}`: synthetic patient, scored against ground truth |
| GET | `/v1/jobs/{id}` | state, current stage, result status, file list, evaluation |
| GET | `/v1/jobs/{id}/files/{name}` | `RTSTRUCT_DAMU_DRAFT.dcm`, `qa_report.json`, `summary.md`, `overlays/*.png` |
| DELETE | `/v1/jobs/{id}` | cancel and delete all data |
| GET | `/healthz` `/readyz` `/metrics` `/v1/info` | liveness, readiness (DB, dispatcher, disk), Prometheus metrics |

```bash
curl -H "X-API-Key: $KEY" -F diag_ct=@diag.zip -F planning_ct=@plan.zip -F report=@report.pdf \
     https://<host>/v1/jobs
```

Jobs run one per process (spawned) with a concurrency limit, a hard timeout and a durable SQLite job
store. A crashed or hung job cannot affect the API, and jobs interrupted by a restart are marked failed,
never silently re-run.

## 4. Deploy

| Target | How |
|---|---|
| **Hugging Face Spaces** (free, public demo) | Add repo secret `HF_TOKEN` (write token) and variable `HF_SPACE` (`user/damu`). Every green CI run on `main` deploys via `.github/workflows/deploy-hf.yml`, which creates the Space and configures it as a public demo (synthetic patients only, no uploads). |
| **Docker anywhere** | `docker build -t damu . && docker run -p 7860:7860 -e DAMU_API_KEYS=... damu` |
| **Self-hosted / hospital** | `deploy/docker-compose.yml`: non-root, read-only filesystem, all capabilities dropped, bound to localhost behind your TLS proxy |
| **Render** | `render.yaml` blueprint (standard plan or larger) |
| **GHCR image** | CI pushes `ghcr.io/<owner>/<repo>:latest` on every green `main` build |

CI (`.github/workflows/ci.yml`) runs ruff, mypy and the full test suite on Python 3.11 and 3.12, then
builds the image and smoke-tests it: health check, a demo job, Dice > 0.9.

## 5. Production hardening

* **Inputs**: picks the right series in messy folders (skips scouts, multi-frame, duplicates, non-axial),
  decodes compressed DICOM (JPEG 2000 and RLE tested; JPEG via pylibjpeg), handles any pixel storage orientation (head/feet first,
  supine/prone): laterality is computed in patient coordinates and slices are always shown to the model in
  radiological convention. Clear errors for anything unsupported.
* **Model calls**: transient errors (429/5xx/timeouts) are retried with jitter and `Retry-After`; auth and
  bad-request errors fail fast; per-call timeouts; a per-job call budget caps cost. If the image model is
  down or fails on more than 25% of slices, Damu abstains instead of contouring from partial evidence.
* **Service**: API keys (fail closed), streamed upload limits, rate limiting, bounded queue, zip-slip/bomb
  protection, data deletion (inputs after processing, results after a TTL), security headers, JSON logs
  with request/job ids, health/readiness/metrics. See [SECURITY.md](SECURITY.md).
* **Code**: ruff (incl. security rules) and mypy clean; typed, versioned QA report (`schema_version`).

## 6. Validation (synthetic phantoms)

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

The test suite (63 tests; `make check`) covers: report parsing and PHI redaction; DICOM
ingestion (multi-series folders, scouts, multi-frame, RLE-compressed, non-axial, flipped/prone storage);
malicious zips; registration accuracy; segmentation; RTSTRUCT round trip **cross-checked with rt-utils**;
both full pipelines against ground truth; the live Claude/Gemini code paths through fake SDK clients;
model-failure handling (auth errors fail fast, 429/5xx retried, outages and exhausted budgets lead to
abstention); the safety behaviours (abstention, guard overriding a reckless adjudicator, benign-only report,
patient-ID mismatch); and the service (auth, limits, job state machine, real worker processes killed on
timeout and cancel, full demo run through the API).

### Real patients: RIDER Lung CT (public, CC BY 3.0)

Damu was also run on **real lung-cancer CT scans** from the public RIDER Lung CT collection (The Cancer
Imaging Archive, via NCI Imaging Data Commons). Each patient was scanned twice, minutes apart (off and back on
the table), and **a radiation oncologist hand-drew the tumour (GTV) on both scans**.

| Role in Damu | RIDER data |
|---|---|
| Radiologist's CT | first ("test") scan |
| Planning CT | second ("retest") scan |
| Report | **constructed**: the dataset has no reports, so one is written from the oncologist's outline on the *first* scan only (side, lung zone, size, image number), the way a radiologist describes a measured lesion |
| Answer key | the oncologist's **manual** outline on the second scan (never seen by the pipeline) |

```bash
bash scripts/rider/get_data.sh                 # 3 patients, ~715 MB, into scripts/rider/raw (needs S3 access)
damu rider-prepare --raw scripts/rider/raw --out data/rider
python scripts/rider/evaluate_rider.py data/rider out/rider
```

| Patient | Tumour | Damu vs oncologist (Dice) | 95% boundary | Oncologist vs themselves* |
|---|---|---|---|---|
| RIDER-1825099523 | 4.9 cm, left upper lobe | **0.91** | 3.4 mm | 0.92 |
| RIDER-2357766186 | 5.7 cm spiculated, right upper lobe, touches chest wall | **0.75** | 7.6 mm | 0.86 |
| RIDER-1129164940 | 6.9 cm, right upper lobe, forms the lung's back edge | **0.66** | 17.0 mm | 0.86 |
| Mean | | **0.77** | | 0.88 |

*The oncologist's own first-scan outline carried onto the second scan with the same alignment: how far a doctor's
outline of the same tumour moves between two scans. Each case ran in about 70 s (offline stand-ins for Claude
and Gemini).

Real scans exposed problems the synthetic patients could not, each fixed at its root and covered by tests:
memory (each CT now held once, ~2x less), alignment (low-resolution multi-start search for the table shift:
378 s and failing, down to about 20 s), **breathing** (a tumour-centred match after the whole-body alignment
found patient 2's tumour 12 mm higher on the second scan, lifting the doctor-vs-doctor yardstick from 0.41 to
0.92), outlines leaking into the chest wall (lung-hull limit), a thread-safety bug, and the converter
accidentally grading against the dataset's *automatic* outline instead of the oncologist's.

**Caveats.** Three patients, and the fixes were developed while looking at them: these numbers are not a
validation. `scripts/rider/get_more_data.sh` fetches 5 further patients for a held-out test. The weakest part
on real CT is the offline stand-in for Gemini (a classical detector); the remaining errors on patients 1 and 3
are at tumours pressed against the chest wall, where the boundary engine (section 9.2) is the next upgrade.

## 7. Safety design

* **Draft only**: ROI names `DRAFT_GTVn`, `ApprovalStatus = UNAPPROVED`, `ROIGenerationAlgorithm = AUTOMATIC`, series "NOT APPROVED".
* **Constrained LLMs**: every output is validated against a pydantic schema. Claude can only choose among
  measured candidates or abstain, and a deterministic guard can veto it.
* **Abstain over guess**: contradictions (side, organ, density, size) yield `NOT_CONTOURED` with reasons, not a contour.
* **Wrong-patient guard**: refuses to run if diagnostic and planning PatientIDs differ (`--allow-patient-mismatch` to override aliases).
* **PHI**: only rendered PNG pixels (no DICOM headers) go to Gemini. Claude gets regex-redacted report text
  unless `--send-pdf` is given (needed for scanned reports). The redactor is a safety net, not certified
  de-identification. Use BAA/zero-retention endpoints or the institution's de-identification service.
* **Auditability**: every model call is logged with prompt, response, model id and image hash.

## 8. Model choices

* Claude: `claude-opus-5-5` (default). Structured output via forced tool use.
* Gemini: `gemini-4-carbon` (Google's "multimodal precision" tier as of Nov 2026; `gemini-4-hydrogen` is
  cheaper and faster). Uses `response_json_schema`, `media_resolution=HIGH`, and the documented
  `box_2d = [ymin, xmin, ymax, xmax]` 0–1000 convention.
* Cost per target: about 30–50 single-slice Gemini calls (16 coarse + 7 around the referenced image + up to
  12 per plausible candidate) plus 3 Claude calls. Tune with `--coarse-slices` / `SearchConfig`.

## 9. Limitations and next steps (honest list)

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
5. Not yet supported: MR inputs, multiphase CT, nodal GTVn from station descriptions, Enhanced (multi-frame)
   CT objects, scanned reports without `--send-pdf`/OCR.
7. The service scales vertically (one machine, N worker processes). Multi-node scale-out would swap the
   SQLite store for Postgres and the dispatcher for a queue (e.g. Redis/Celery); the job interface is the same.
6. Deformable registration (`--deformable`) is available but off by default. On rigidly displaced anatomy it
   slightly lowered liver accuracy (Dice 0.95 vs 0.97), so enable it only when anatomy changed between scans.

## 10. Layout

```
damu/
  cli.py, pipeline.py, config.py   orchestration, provider selection, QA status, settings (DAMU_* env)
  io/       dicom_io.py            series selection + CT loading with slice/SOP bookkeeping
            archive.py             safe zip extraction;  report.py  PDF/text ingestion + PHI redaction
            rtstruct.py            RTSTRUCT writer/reader
  llm/      schemas.py             typed contracts (Finding, SliceBox, Candidate, FusionDecision, QAReview)
            prompts.py             all prompt text (reviewable by clinical/safety staff)
            base.py                retries, error classification, call budget, audit log
            claude.py, gemini.py   live adapters;  offline.py  deterministic stand-ins
  fusion/   localize.py            coarse-to-fine slice search;  candidates.py  3D grounding + scoring + guard
  imaging/  anatomy.py, registration.py, segmentation.py, render.py
  service/  app.py (API + UI), jobs.py (SQLite store), runner.py (dispatcher), worker.py, static/index.html
  qa/       evaluate.py            Dice / HD95 / centroid error
  phantom.py                       synthetic patients with ground truth
deploy/                            docker-compose.yml, huggingface/deploy.py;   render.yaml, Dockerfile
tests/                             pytest suite (fakes.py = fake Anthropic / google-genai clients)
```
