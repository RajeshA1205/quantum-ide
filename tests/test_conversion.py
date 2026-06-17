from quantum_engine.conversion import VerifyReport, build_report


def test_report_fails_when_smoke_output_is_empty():
    report = build_report(artifact="x", checksum="abc", smoke_output="")
    assert isinstance(report, VerifyReport)
    assert report.ok is False
    assert "empty" in report.reason.lower()


def test_report_passes_with_nonempty_coherent_output():
    report = build_report(artifact="x", checksum="abc", smoke_output="def fib(n): return n")
    assert report.ok is True
    assert report.reason == "ok"
