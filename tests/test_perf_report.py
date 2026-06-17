from evals.perf import PerfResult, evaluate_gate


def test_gate_passes_within_budget_and_throughput():
    r = PerfResult(decode_tok_s=18.0, ttft_s=0.9, peak_ram_gb=12.4)
    assert evaluate_gate(r, min_tok_s=12.0, max_ram_gb=13.0).passed is True


def test_gate_fails_when_ram_exceeds_budget():
    r = PerfResult(decode_tok_s=18.0, ttft_s=0.9, peak_ram_gb=13.8)
    gate = evaluate_gate(r, min_tok_s=12.0, max_ram_gb=13.0)
    assert gate.passed is False
    assert "ram" in gate.reason.lower()


def test_gate_fails_when_too_slow():
    r = PerfResult(decode_tok_s=8.0, ttft_s=0.9, peak_ram_gb=12.0)
    gate = evaluate_gate(r, min_tok_s=12.0, max_ram_gb=13.0)
    assert gate.passed is False
    assert "tok" in gate.reason.lower()
