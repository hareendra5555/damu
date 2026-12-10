"""Failure handling of the model layer: classification, retries, budgets, degradation."""
import pytest

import damu.llm.base as base
from damu.io.report import load_report
from damu.llm.base import BudgetExceeded, CallBudget, LLMError, LLMFatalError, is_retryable, with_retries
from damu.llm.claude import ClaudeReasoner
from damu.llm.gemini import GeminiLocalizer
from damu.pipeline import PipelineConfig, PipelineError, run_pipeline

from .fakes import FakeAnthropic, FakeGenai


class StatusErr(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


class APIConnectionError(Exception):
    pass


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(base.time, "sleep", lambda s: None)


@pytest.mark.parametrize("exc,expected", [
    (StatusErr(401), False), (StatusErr(403), False), (StatusErr(400), False), (StatusErr(404), False),
    (StatusErr(429), True), (StatusErr(500), True), (StatusErr(503), True), (StatusErr(529), True),
    (ValueError("bad json"), True), (TimeoutError(), True), (APIConnectionError(), True),
    (LLMFatalError("x"), False), (RuntimeError("?"), False),
])
def test_classification(exc, expected):
    assert is_retryable(exc) is expected


def test_fatal_is_not_retried():
    calls = []

    def fn():
        calls.append(1)
        raise StatusErr(401)

    with pytest.raises(LLMFatalError, match="permanently"):
        with_retries(fn, attempts=5)
    assert len(calls) == 1


def test_transient_then_success_and_budget():
    seq = [StatusErr(503), StatusErr(429), "ok"]
    budget = CallBudget(10)

    def fn():
        v = seq.pop(0)
        if isinstance(v, Exception):
            raise v
        return v

    assert with_retries(fn, attempts=3, budget=budget) == "ok" and budget.used == 3
    with pytest.raises(LLMError, match="after 2 attempts"):
        with_retries(lambda: (_ for _ in ()).throw(StatusErr(500)), attempts=2)
    tiny = CallBudget(1)
    with_retries(lambda: 1, budget=tiny)
    with pytest.raises(BudgetExceeded):
        with_retries(lambda: 1, budget=tiny)


class AuthFailingAnthropic(FakeAnthropic):
    def _create(self, **kw):
        self.calls.append(kw)
        raise StatusErr(401)


def test_claude_auth_error_fails_fast(phantoms):
    fa = AuthFailingAnthropic()
    with pytest.raises(LLMFatalError):
        ClaudeReasoner(client=fa, max_attempts=4).parse_report(load_report(phantoms["lung"] / "report.pdf"))
    assert len(fa.calls) == 1


def test_report_failure_is_pipeline_error(phantoms, tmp_path):
    ph = phantoms["lung"]
    with pytest.raises(PipelineError, match="report parsing failed"):
        run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path, PipelineConfig(mode="offline"),
                     reasoner=ClaudeReasoner(client=AuthFailingAnthropic()), localizer=GeminiLocalizer(client=FakeGenai()))


class FlakyGenai(FakeGenai):
    """Fails every other localisation call with a transient error (exhausting retries)."""

    def __init__(self, status=503, every=2):
        super().__init__()
        self.status, self.every, self.n = status, every, 0

    def _generate(self, **kw):
        self.n += 1
        if self.n % self.every == 0:
            raise StatusErr(self.status)
        return super()._generate(**kw)


def test_image_model_outage_abstains(phantoms, tmp_path):
    ph = phantoms["lung"]
    g = FlakyGenai(status=401, every=1)
    qa = run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path, PipelineConfig(mode="offline"),
                      reasoner=ClaudeReasoner(client=FakeAnthropic()), localizer=GeminiLocalizer(client=g))
    t = qa["targets"][0]
    assert qa["status"] == "NO_CONTOUR_PRODUCED" and t["status"] == "NOT_CONTOURED"
    assert "image model unavailable" in t["blocking_issues"][0]
    assert g.n <= 8  # fan-out stopped promptly (<= worker count + in-flight), not 30+ doomed calls


def test_partial_image_model_failure_abstains(phantoms, tmp_path):
    ph = phantoms["lung"]
    g = FlakyGenai(status=503, every=2)  # odd calls succeed, even calls fail -> retries succeed on next call
    qa = run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path,
                      PipelineConfig(mode="offline", llm_max_attempts=1),
                      reasoner=ClaudeReasoner(client=FakeAnthropic()), localizer=GeminiLocalizer(client=g, max_attempts=1))
    t = qa["targets"][0]
    assert t["status"] == "NOT_CONTOURED" and "evidence incomplete" in t["blocking_issues"][0]


def test_budget_exhaustion_stops_job_safely(phantoms, tmp_path):
    ph = phantoms["lung"]
    b = CallBudget(12)
    qa = run_pipeline(ph / "diag_ct", ph / "report.pdf", ph / "planning_ct", tmp_path, PipelineConfig(mode="offline"),
                      reasoner=ClaudeReasoner(client=FakeAnthropic(), budget=b),
                      localizer=GeminiLocalizer(client=FakeGenai(), budget=b))
    assert qa["targets"][0]["status"] == "NOT_CONTOURED"
    assert "budget" in qa["targets"][0]["blocking_issues"][0]
    assert b.used == 12


def test_long_quota_wait_fails_fast_without_retrying():
    class Quota(Exception):
        code = 429

    calls = []

    def fn():
        calls.append(1)
        raise Quota("429 RESOURCE_EXHAUSTED ... 'RetryInfo', 'retryDelay': '50786s'")

    with pytest.raises(LLMFatalError, match="quota exhausted"):
        with_retries(fn, attempts=6)
    assert len(calls) == 1  # a quota that resets in hours is not retried


def test_short_server_retry_delay_is_honoured(monkeypatch):
    import damu.llm.base as base

    class Busy(Exception):
        code = 429

    waits, calls = [], []
    monkeypatch.setattr(base.time, "sleep", waits.append)

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise Busy("rate limit, 'retryDelay': '12s'")
        return "ok"

    assert with_retries(fn, attempts=3) == "ok"
    assert len(waits) == 1 and 9 <= waits[0] <= 15  # 12 s +- jitter, not the default 1.5 s backoff
