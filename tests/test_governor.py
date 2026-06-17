from quantum_engine.governor import Budget, Governor


def test_budget_reserves_headroom_and_weights():
    # 16 GB machine, ~6.7 GB weights, target >= 3 GB headroom.
    b = Budget.for_machine(total_gb=16.0, weights_gb=6.7)
    assert b.headroom_gb >= 3.0
    assert b.kv_cache_gb <= 1.0
    assert b.peak_total_gb <= 13.0


def test_context_cap_scales_with_kv_budget():
    b = Budget.for_machine(total_gb=16.0, weights_gb=6.7)
    cap = b.context_cap(bytes_per_token=80_000)  # ~80 KB/token KV estimate
    assert 4_000 <= cap <= 24_000


def test_admit_rejects_when_request_exceeds_cap():
    gov = Governor(Budget.for_machine(total_gb=16.0, weights_gb=6.7), bytes_per_token=80_000)
    assert gov.admit(requested_tokens=2_000) is True
    assert gov.admit(requested_tokens=10_000_000) is False
