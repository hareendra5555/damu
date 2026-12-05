from damu.io.report import load_report, redact_phi
from damu.llm.offline import RuleBasedReasoner


def test_redaction_removes_identifiers(phantoms):
    r = load_report(phantoms["lung"] / "report.pdf")
    assert "DAMU-0001" in r.text and "Damu Phantom" in r.text
    for phi in ("DAMU-0001", "Damu Phantom", "03/14/1962", "ACC778812", "A. Radiologist"):
        assert phi not in r.redacted_text, phi
    assert "spiculated soft tissue mass" in r.redacted_text  # clinical content survives


def test_inline_redaction():
    out = redact_phi("Seen on 01/02/2024. MRN: 12345 SSN 123-45-6789")
    assert "01/02/2024" not in out and "12345" not in out and "123-45-6789" not in out


def test_lung_report_parse(phantoms, truth):
    p = RuleBasedReasoner().parse_report(load_report(phantoms["lung"] / "report.pdf"))
    targets = [f for f in p.findings if f.is_target]
    assert len(targets) == 1
    t = targets[0]
    assert (t.organ, t.laterality, t.attenuation) == ("lung", "right", "soft_tissue")
    assert t.size_mm == [32.0, 28.0, 30.0]
    assert t.image_refs[0].image_number == truth["lung"]["referenced_image_number"]
    benign = [f for f in p.findings if not f.is_target]
    assert benign and benign[0].laterality == "left" and benign[0].size_mm == [7.0]


def test_liver_report_parse(phantoms):
    p = RuleBasedReasoner().parse_report(load_report(phantoms["liver"] / "report.pdf"))
    t = [f for f in p.findings if f.is_target]
    assert len(t) == 1 and t[0].organ == "liver" and t[0].laterality == "right"
    assert t[0].attenuation == "hypodense" and t[0].sublocation == "segment 7"
    cyst = [f for f in p.findings if not f.is_target][0]
    assert cyst.attenuation == "cystic" and cyst.size_mm == [12.0]
