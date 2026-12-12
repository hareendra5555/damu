import json
import shutil

import pydicom
import pytest

from damu.cli import main
from damu.llm.base import AuditLog
from damu.llm.claude import ClaudeReasoner
from damu.llm.gemini import GeminiLocalizer
from damu.llm.offline import ClassicalLocalizer, RuleBasedReasoner
from damu.llm.schemas import FusionDecision
from damu.pipeline import PipelineConfig, PipelineError, run_pipeline
from damu.qa.evaluate import evaluate_rtstruct

from .fakes import FakeAnthropic, FakeGenai


def _run(ph, out, **kw):
    return run_pipeline(ph / "diag_ct", kw.pop("report", ph / "report.pdf"), ph / "planning_ct", out,
                        PipelineConfig(mode="offline"), **kw)


@pytest.mark.parametrize("case", ["lung", "liver"])
def test_offline_pipeline_accuracy(phantoms, truth, tmp_path, case):
    ph = phantoms[case]
    qa = _run(ph, tmp_path)
    assert qa["status"] == "DRAFT_READY_FOR_PHYSICIAN_REVIEW", qa["targets"][0]["blocking_issues"]
    t = qa["targets"][0]
    assert t["status"] == "DRAFT_READY" and t["metrics"]["laterality_measured"] == "right"
    ev = evaluate_rtstruct(qa["rtstruct"], ph / "planning_ct", ph / "ground_truth/gtv_planning.nii.gz")
    assert ev["dice"] > 0.93 and ev["hd95_mm"] < 3.0 and ev["centroid_error_mm"] < 1.5, ev
    # distractor (benign nodule / cyst) was parsed but never contoured
    assert len(qa["report"]["findings"]) == 2 and len(qa["targets"]) == 1
    for f in ("qa_report.json", "summary.md", "overlays/DRAFT_GTV1_planning.png",
              "masks/DRAFT_GTV1_planning.nii.gz"):
        assert (tmp_path / f).exists()
    if case == "liver":  # non-contrast planning CT: contrast-enhanced diagnostic contour must be kept
        assert t["metrics"]["refined_on_planning_ct"] is False


def test_live_adapters_with_fake_clients(phantoms, truth, tmp_path):
    ph = phantoms["lung"]
    audit = AuditLog(tmp_path / "audit.jsonl")
    fa, fg = FakeAnthropic(), FakeGenai(fenced=True)
    qa = _run(ph, tmp_path, reasoner=ClaudeReasoner(client=fa, audit=audit),
              localizer=GeminiLocalizer(client=fg, audit=audit))
    assert qa["providers"] == {"reasoner": "claude:claude-fable-5-2", "localizer": "gemini:gemini-4-carbon"}
    assert qa["status"] == "DRAFT_READY_FOR_PHYSICIAN_REVIEW"
    ev = evaluate_rtstruct(qa["rtstruct"], ph / "planning_ct", ph / "ground_truth/gtv_planning.nii.gz")
    assert ev["dice"] > 0.93
    lines = [json.loads(x) for x in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert {r["task"] for r in lines if r["provider"] == "claude"} == {"report_parse", "adjudicate", "final_review"}
    assert any(c["messages"][0]["content"][0]["type"] == "image" for c in fa.calls)  # Claude saw the overlay
    assert len(fg.calls) >= 10
    assert {rec["provider"] for rec in lines} == {"claude", "gemini"}
    assert all("DAMU-0001" not in json.dumps(rec) for rec in lines)  # no MRN leaves via prompts


def test_claude_retries_malformed_output(phantoms, monkeypatch):
    import damu.llm.base as base

    monkeypatch.setattr(base.time, "sleep", lambda s: None)
    from damu.io.report import load_report

    fa = FakeAnthropic(fail_first=1)
    parsed = ClaudeReasoner(client=fa).parse_report(load_report(phantoms["lung"] / "report.pdf"))
    assert len(fa.calls) == 2 and any(f.is_target for f in parsed.findings)


def test_abstains_when_report_contradicts_images(phantoms, tmp_path):
    """Report says LEFT lower lobe; the only matching mass is on the right -> no contour, human review."""
    from damu.io.report import load_report

    txt = load_report(phantoms["lung"] / "report.pdf").text.replace("in the right lower lobe", "in the left lower lobe")
    rep = tmp_path / "report.txt"
    rep.write_text(txt)
    qa = _run(phantoms["lung"], tmp_path / "out", report=rep)
    assert qa["status"] == "NO_CONTOUR_PRODUCED"
    assert qa["targets"][0]["status"] == "NOT_CONTOURED"
    assert "rtstruct" not in qa


def test_guard_blocks_adjudicator_selecting_violating_candidate(phantoms, tmp_path):
    class Reckless(RuleBasedReasoner):
        def adjudicate(self, finding, candidates, context):
            bad = next(c for c in candidates if c.hard_violations)
            return FusionDecision(finding_id=finding.finding_id, selected_candidate_id=bad.candidate_id,
                                  confidence=0.99, rationale="trust me")

    qa = _run(phantoms["lung"], tmp_path, reasoner=Reckless(), localizer=ClassicalLocalizer())
    assert qa["targets"][0]["status"] == "NOT_CONTOURED"
    assert "violates hard constraints" in qa["targets"][0]["blocking_issues"][0]


def test_no_target_report(phantoms, tmp_path):
    rep = tmp_path / "r.txt"
    rep.write_text("FINDINGS: Incidental 7 mm nodule in the left upper lobe, likely benign. IMPRESSION: Benign.")
    qa = _run(phantoms["lung"], tmp_path / "o", report=rep)
    assert qa["status"] == "NO_TARGET_IN_REPORT" and "rtstruct" not in qa


def test_refuses_patient_mismatch(phantoms, tmp_path):
    other = tmp_path / "plan"
    shutil.copytree(phantoms["lung"] / "planning_ct", other)
    for f in other.iterdir():
        ds = pydicom.dcmread(f)
        ds.PatientID = "SOMEONE-ELSE"
        ds.save_as(f)
    with pytest.raises(PipelineError, match="PatientID differs"):
        run_pipeline(phantoms["lung"] / "diag_ct", phantoms["lung"] / "report.pdf", other, tmp_path / "o",
                     PipelineConfig(mode="offline"))


def test_cli_end_to_end(phantoms, tmp_path, capsys):
    ph = phantoms["liver"]
    rc = main(["run", "--mode", "offline", "--diag-ct", str(ph / "diag_ct"), "--report", str(ph / "report.pdf"),
               "--planning-ct", str(ph / "planning_ct"), "--out", str(tmp_path)])
    assert rc == 0 and "DRAFT_READY_FOR_PHYSICIAN_REVIEW" in capsys.readouterr().out
    rc = main(["evaluate", "--rtstruct", str(tmp_path / "RTSTRUCT_DAMU_DRAFT.dcm"), "--planning-ct",
               str(ph / "planning_ct"), "--reference", str(ph / "ground_truth/gtv_planning.nii.gz")])
    assert rc == 0 and json.loads(capsys.readouterr().out)["dice"] > 0.93


def test_live_mode_requires_keys(monkeypatch, phantoms, tmp_path):
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(PipelineError, match="needs ANTHROPIC_API_KEY"):
        run_pipeline(phantoms["lung"] / "diag_ct", phantoms["lung"] / "report.pdf", phantoms["lung"] / "planning_ct",
                     tmp_path, PipelineConfig(mode="live"))


def test_orientation_independence(phantoms, tmp_path):
    """Same anatomy stored with flipped rows/columns (prone-style IOP) must give the same contour."""
    from damu.phantom import make_phantom

    flipped = tmp_path / "flipped"
    make_phantom(flipped, "lung", flip_diag=True)
    ph = phantoms["lung"]
    a = _run(ph, tmp_path / "a")
    b = run_pipeline(flipped / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path / "b",
                     PipelineConfig(mode="offline"))
    ca, cb = a["targets"][0]["candidates"][0], b["targets"][0]["candidates"][0]
    assert cb["laterality"] == ca["laterality"] == "right"
    assert cb["center_mm"] == pytest.approx(ca["center_mm"], abs=0.5)
    ev = evaluate_rtstruct(b["rtstruct"], ph / "planning_ct", ph / "ground_truth/gtv_planning.nii.gz")
    assert ev["dice"] > 0.93


def test_api_keys_in_env_file_select_live_providers(monkeypatch, tmp_path):
    """A key kept in .env must switch the reasoner to Claude; a variable already in the environment wins."""
    import os

    from damu.pipeline import PipelineConfig, make_providers

    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=from-file\nDAMU_CLAUDE_MODEL=claude-fable-5-2  # comment\nGEMINI_API_KEY=\n")
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(k, "x")  # registered with monkeypatch so the value loaded below is undone after the test
        monkeypatch.delenv(k)
    audit = AuditLog(tmp_path / "audit")

    monkeypatch.setenv("DAMU_ENV_FILE", "")
    reasoner, localizer = make_providers(PipelineConfig(), audit)
    assert type(reasoner).__name__ == "RuleBasedReasoner"

    monkeypatch.setenv("DAMU_ENV_FILE", str(env))
    reasoner, localizer = make_providers(PipelineConfig(), audit)
    assert type(reasoner).__name__ == "ClaudeReasoner"
    assert type(localizer).__name__ == "ClassicalLocalizer"  # empty GEMINI_API_KEY= line is not a key

    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-shell")
    make_providers(PipelineConfig(), audit)
    assert os.environ["ANTHROPIC_API_KEY"] == "from-shell"
