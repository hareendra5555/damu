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
| 2. Find lesions | **Gemini** + **local 3D network** | Gemini: boxes (`box_2d`, 0–1000) for **every** focal lesion on rendered axial slices. For lung targets a free on-device 3D lesion network (section 8) also sweeps the lung the report names; its blobs become candidates `N1…` next to Gemini's `C1…` | Two independent finders: a slice-based one that reads the description, and a volumetric one that is specific for lung masses. On unseen real scans the second one found a tumour the first missed |
| 3. Ground the boxes | deterministic | Boxes → 3D candidates; measured from the CT: true patient side (body midline in DICOM LPS), lung/abdomen context, core/shell HU, size, distance to the referenced image | LLM statements become verifiable numbers |
| 4. Adjudicate | **Claude** | Picks one `candidate_id` **or abstains**; cannot invent coordinates | Reasoning over conflicting evidence. Abstaining costs a human review; a wrong pick risks a geographic miss |
| 5. Guard | deterministic | Hard-constraint check (wrong side, air/bone density, opposite attenuation, size ×2.5, lung vs abdomen) overrides any selection | Defence in depth against model error |
| 6. Delineate | deterministic + **local 3D network** | Two independent outlines on the **diagnostic** CT, then fused: intensity rules (complete, but leak into vessels and chest wall) and the network's core (very specific, but conservative). The rules' outline is trusted only within 4 mm of the core; the partial-volume rim within 2 mm is added. If the network sees no tumour there the case is flagged; if it sees only a fragment the rules' outline is kept | Millimetre-accurate boundaries; LLMs are not reliable at this, and each method fails differently |
| 7. Map | deterministic | Rigid (optional B-spline) MI registration diagnostic → planning CT; contour resampled | Different frame of reference and pose |
| 8. Re-draw on the planning CT | **local 3D network** / deterministic | The carried contour says *where*; the planning image says where the edge is *today*. Lung: the network outlines the lesion under the carried contour and the two are fused as in step 6, accepted only if they overlap (Dice ≥ 0.6). Otherwise (or other organs): intensity re-delineation **only if** the lesion is conspicuous (CNR ≥ 3) and agrees with the carried contour | The contour is used on the planning CT. e.g. liver lesion on a non-contrast planning CT: keep the contrast CT boundary |
| 9. QA | **Claude** (+ vision) & **Gemini** | Both review the overlay montage and measurements (size vs report, side, registration NCC) | Two independent reviewers catch different errors |
| 10. Write | deterministic | RTSTRUCT bound to planning CT study, frame of reference and every slice SOP UID; `DRAFT_GTV1…` | TPS-importable |

```mermaid
flowchart LR
  R[Report PDF] -->|redacted text| C1[Claude: parse findings]
  D[Diagnostic CT] --> S[Render slices] --> G[Gemini: box lesions]
  C1 -->|target findings| G
  D --> N[Local 3D lesion network: sweep reported lung]
  G --> F[3D candidates + CT-measured features]
  N --> F
  C1 --> A[Claude: adjudicate / abstain]
  F --> A --> H{hard-constraint guard}
  H -->|pass| SEG[Two outlines on diagnostic CT: rules + network, fused]
  D --> REG[Registration]
  P[Planning CT] --> REG
  SEG --> REG --> REF[Re-draw edge on planning CT, cross-checked with carried contour]
  REF --> QA[Claude + Gemini overlay QA] --> RT[RTSTRUCT DRAFT, UNAPPROVED]
```

## 2. Quick start

```bash
git clone https://github.com/hareendra5555/damu.git && cd damu
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[live,service,dev]"     # Python >= 3.10;  or: make install
pip install -e ".[local]"                # optional, recommended for lung: free on-device lesion network
                                         # (PyTorch; first run downloads ~765 MB of weights; ~6 GB RAM per case)
pytest -q                                # optional: 85 tests, no keys or network needed

# web app + API on http://localhost:8000  (synthetic demo patients + your own uploads)
DAMU_API_KEYS=$(python -c "import secrets;print(secrets.token_urlsafe(24))") damu serve --port 8000

# or the command line
damu phantom --case lung --out data/lung          # synthetic patient with ground truth (or --case liver)
damu run --diag-ct data/lung/diag_ct --report data/lung/report.pdf \
         --planning-ct data/lung/planning_ct --out out/lung
damu evaluate --rtstruct out/lung/RTSTRUCT_DAMU_DRAFT.dcm --planning-ct data/lung/planning_ct \
              --reference data/lung/ground_truth/gtv_planning.nii.gz
```

Models: set `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` to use Claude and Gemini, either as environment
variables or as lines in a `.env` file in the folder you run Damu from. Without them (or with
`--mode offline`) deterministic stand-ins run, so everything works without keys. All settings are
environment variables; see [`.env.example`](.env.example). `qa_report.json` records which models ran
(`providers`) and where the lesion network ran (`lesion_device`).

Apple-silicon Macs: PyTorch has no fast CPU path for 3D convolutions there, so the lesion network takes
15 to 30 minutes per patient on the CPU (about 5 minutes on a 2-core x86 machine). Set
`DAMU_LESION_DEVICE=mps` (or `--lesion-device mps`) to run it on the Mac's GPU; this needs PyTorch 2.8 or
newer and is opt-in because it has not been validated against the CPU results yet. If the GPU run fails,
Damu continues on the CPU.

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

The test suite (85 tests; `make check`) covers: report parsing and PHI redaction; DICOM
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
bash scripts/rider/get_data.sh                 # 3 development patients, ~715 MB (needs S3 access)
bash scripts/rider/get_more_data.sh            # 5 held-out patients, ~1.3 GB
damu rider-prepare --raw scripts/rider/raw --out data/rider
damu rider-prepare --raw scripts/rider/raw_heldout --out data/rider_heldout
python scripts/rider/evaluate_rider.py data/rider out/rider
python scripts/rider/evaluate_rider.py data/rider_heldout out/rider_heldout
```

Dice = overlap with the oncologist's outline on the second scan (1.0 = identical); 95% boundary = distance
within which 95% of the two edges agree. "Before" is the previous version (image-model stand-in + intensity
rules only); "now" adds the free local 3D lesion network as second finder and second outline (section 8), with
Claude Fable 5.2 reading the report, choosing the candidate and reviewing the result.

| Patient | Set | Before: Dice | **Now: Dice** | Now: 95% boundary | Oncologist vs themselves*: Dice / 95% boundary |
|---|---|---|---|---|---|
| RIDER-1825099523 | development | 0.91 | **0.92** | 2.0 mm | 0.92 / 1.7 mm |
| RIDER-2357766186 (spiculated, cavitated) | development | 0.75 | **0.76** | 18.1 mm | 0.86 / 3.6 mm |
| RIDER-1129164940 (on the chest wall) | development | 0.66 | **0.91** | 2.8 mm | 0.86 / 8.7 mm |
| RIDER-1332496276 | held-out† | 0.00 (wrong object) | **0.89** | 3.0 mm | 0.88 / 2.9 mm |
| RIDER-1346917136 | held-out | 0.93 | **0.95** | 2.1 mm | 0.95 / 1.7 mm |
| RIDER-1532432635 | held-out | 0.52 | **0.88** | 4.7 mm | 0.91 / 3.0 mm |
| RIDER-2151469008 | held-out | no contour (abstained) | **0.84** | 8.9 mm | 0.85 / 5.1 mm |
| RIDER-3023568408 (5 cc) | held-out | no contour (abstained) | **0.84** | 2.2 mm | 0.79 / 4.4 mm |
| Mean, 5 held-out | | | **0.88** | median 3.0 mm | 0.88 / median 3.0 mm |
| Mean, all 8 | | | **0.87** | median 2.9 mm | 0.88 / median 3.3 mm |

**Five scores and a paired test.** `damu evaluate` and the RIDER script report the five scores commonly used for
radiotherapy auto-segmentation: Dice (DSC), 95th-percentile Hausdorff distance (HD95), mean distance to agreement
(MDA), centre-of-mass error (COME) and volume ratio (VR = predicted / reference volume).
`python scripts/rider/compare_stats.py real_results.json` compares Damu with the oncologist's repeat outline on each
score (Wilcoxon signed-rank, paired by patient, Holm-corrected across the five scores). On the 8 patients:

| Score | Damu mean / median | Oncologist repeat mean / median | p | p (Holm) |
|---|---|---|---|---|
| DSC | 0.874 / 0.888 | 0.879 / 0.874 | 0.95 | 1.00 |
| HD95 (mm) | 5.47 / 2.88 | 3.89 / 3.30 | 0.46 | 1.00 |
| MDA (mm) | 1.36 / 1.05 | 1.07 / 1.02 | 0.45 | 1.00 |
| COME (mm) | 1.41 / 0.78 | 1.90 / 1.41 | 0.38 | 1.00 |
| VR | 1.07 / 1.12 | 1.03 / 0.99 | 0.38 | 1.00 |

No score differs significantly, but with 8 patients the test has little power. Damu's outline is larger than the
oncologist's in 6 of 8 patients (median VR 1.12). The mean HD95 is pulled up by one patient (18.2 mm, the cavitated
tumour).

*The oncologist's own first-scan outline carried onto the second scan with Damu's alignment: how far a doctor's
outline of the same tumour moves between two scans. It is a yardstick, not a ceiling: it includes alignment
error, which Damu avoids by re-drawing the edge on the second scan.
†Method frozen on the 3 development patients, then run on the held-out set. The first held-out patient exposed
that the image-model stand-in can pick the wrong object (the new cross-check flagged it, but the contour was
wrong), which led to adding the network as a second *finder*. The other four held-out patients were run once,
after that change, and were never used for tuning.

Each case takes about 5–6.5 minutes on two CPU cores (about 3.5 of them in the lesion network; seconds on a
GPU) and peaks near 6 GB RAM.

What the real scans taught, each fixed at its root and covered by tests:

* **Where the error was.** Per-stage scoring showed the loss was in drawing the edge on the *first* scan
  (0.68 and 0.74 on two patients), not in carrying it across. That pointed at the boundary engine.
* **Two outlines beat one.** The network's outline is almost never wrong where it marks tumour (98–100% inside the
  oncologist's outline on the development patients) but it is conservative; the intensity rules are complete but leak. Fusing them
  (step 6) took the chest-wall patient from 0.66 to 0.91.
* **The finder matters more than the edge.** On unseen patients the stand-in finder chose a wrong object once
  and could not decide twice. The network's sweep of the reported lung found one clean candidate in every case.
* **A learned model needs its context.** With a smaller input tile the network found *nothing* in the cavitated
  tumour; Damu therefore always gives it a full tile and skips it, loudly, when memory does not allow that.
* Earlier lessons still hold: single-copy CT memory, multi-start alignment, the tumour-centred match for
  **breathing**, the lung-hull limit, and grading only against the oncologist's *manual* outlines.

**Caveats.** Eight patients from one public collection: this is evidence, not a validation. Reports were
constructed from the outlines (real reports are messier). The network's training data (1353 scans, partly
LIDC-IDRI) is not fully documented, so overlap with RIDER cannot be excluded. Gemini itself was not run
(section 9.3). The remaining weak case is the spiculated, cavitated tumour: the draft covers its bulk but
misses a medial arm (95% boundary 18 mm), and the reviewers did not flag it.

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

* Claude: `claude-fable-5-2` (default). Structured output via the API's JSON outputs (`output_config`).
* **Free on-device lesion network** (`pip install "damu[local]"`, `--lesion-model auto|off|required`): the open
  lung-nodule nnU-Net distributed with TotalSegmentator (ResEnc-L, 100 M parameters, trained on 1353 CT scans).
  Damu runs it itself, tile by tile (`damu/imaging/nodule_net.py`): no scan leaves the machine, no key, no quota.
  One tile needs about 4 GB RAM and 30 s on two CPU cores (a second or two on a GPU); a lung case makes one sweep
  (2–4 tiles) plus one tile per scan. If memory is short the model is skipped and the QA report says so. It
  replaces Gemini as the *finder* for lung targets when no Gemini key is set, and adds the second outline either
  way. Lung only: other organs use Gemini (or the offline stand-in) and the intensity rules.
* Gemini: `gemini-4-carbon` (Google's "multimodal precision" tier as of Nov 2026; `gemini-4-hydrogen` is
  cheaper and faster). Uses `response_json_schema`, `media_resolution=HIGH`, and the documented
  `box_2d = [ymin, xmin, ymax, xmax]` 0–1000 convention.
* Cost per target: about 30–50 single-slice Gemini calls (16 coarse + 7 around the referenced image + up to
  12 per plausible candidate) plus 3 Claude calls. Tune with `--coarse-slices` / `SearchConfig`.

## 9. Limitations and next steps (honest list)

1. **Not clinically validated** (phantoms plus eight public patients). Before any clinical use: retrospective validation on institutional cases
   (radiologist CT + report + approved clinical GTV), stratified by site, with Dice/HD95, geographic-miss
   rate and abstention rate as endpoints; then regulatory pathway (SaMD).
2. **Boundary engine.** Lung targets now get a second, learned outline (section 8). Other organs still rely on
   the classical two-class segmenter, which can leak where a tumour abuts tissue of similar density.
   `_learned_fusion` in `damu/pipeline.py` is the plug-in point for further organ-specific or promptable models
   (e.g. MedSAM-2 prompted with the fused box); the fusion and cross-check logic is model-agnostic.
   The lung network is unstable on spiculated, cavitated tumours (it needs a full 14 cm tile of context and
   still outlines only part of such a mass): that case is the lowest score in the table above.
3. **Gemini on real CT is unmeasured here.** Claude was run live on the RIDER patients; Gemini's free tier
   (20 requests a day) cannot finish one patient, so the slice-based finder in the results above is the offline
   stand-in. Measure Gemini box recall on your data before relying on it.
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
  qa/       evaluate.py            Dice, HD95, MDA, centre-of-mass error, volume ratio
  phantom.py                       synthetic patients with ground truth
deploy/                            docker-compose.yml, huggingface/deploy.py;   render.yaml, Dockerfile
tests/                             pytest suite (fakes.py = fake Anthropic / google-genai clients)
```
