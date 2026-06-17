"""Resource-gate harness (decode tok/s, TTFT, peak RAM)."""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class PerfResult:
    decode_tok_s: float
    ttft_s: float
    peak_ram_gb: float


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reason: str


def evaluate_gate(result: PerfResult, min_tok_s: float, max_ram_gb: float) -> GateResult:
    if result.peak_ram_gb > max_ram_gb:
        return GateResult(False, f"peak RAM {result.peak_ram_gb:.1f}GB exceeds {max_ram_gb}GB")
    if result.decode_tok_s < min_tok_s:
        return GateResult(False, f"decode {result.decode_tok_s:.1f} tok/s below {min_tok_s}")
    return GateResult(True, "ok")


def measure(runtime, prompt: str, max_tokens: int) -> PerfResult:
    """Drive a real runtime and capture metrics. Used by the CLI below."""
    import mlx.core as mx
    import psutil

    mx.reset_peak_memory()
    proc = psutil.Process()

    start = time.perf_counter()
    first_t: float | None = None
    n = 0
    for _ in runtime.stream(prompt, max_tokens):
        if first_t is None:
            first_t = time.perf_counter()
        n += 1
    end = time.perf_counter()

    decode_s = max(end - (first_t or end), 1e-6)
    peak_gb = max(mx.get_peak_memory(), proc.memory_info().rss) / (1024 ** 3)
    return PerfResult(
        decode_tok_s=n / decode_s,
        ttft_s=(first_t or end) - start,
        peak_ram_gb=peak_gb,
    )


def main() -> None:
    import argparse

    from quantum_engine.governor import Budget, Governor
    from quantum_engine.model_runtime import ModelRuntime

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--min-tok-s", type=float, default=12.0)
    p.add_argument("--max-ram-gb", type=float, default=13.0)
    args = p.parse_args()

    Governor(Budget.for_machine(16.0, 6.7), bytes_per_token=80_000).apply_mlx_limits()
    rt = ModelRuntime.load(args.model)
    result = measure(rt, "Write a Python function to merge two sorted lists.", args.max_tokens)
    gate = evaluate_gate(result, args.min_tok_s, args.max_ram_gb)
    print(result)
    print(gate)
    if not gate.passed:
        raise SystemExit(f"resource gate failed: {gate.reason}")


if __name__ == "__main__":
    main()
