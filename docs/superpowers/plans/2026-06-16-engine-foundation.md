# Engine Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up a memory-governed MLX inference runtime that loads the converted Gemma-12B coder model and can be benchmarked against the resource gate.

**Architecture:** Python package `quantum_engine` with three focused units — `conversion` (offline GGUF→MLX 4-bit artifact + verification), `governor` (pure-logic RAM budget + MLX wired/cache limits + hard context cap), and `model_runtime` (single-flight MLX load + streaming generate). A perf eval harness measures tok/s and peak RAM to validate the §9 resource gate.

**Tech Stack:** Python 3.11, `mlx` + `mlx-lm` (Apple-silicon GPU), `pytest`, `psutil`, `ruff`. Conversion leans on `mlx_lm.convert` and (if needed) `llama.cpp` dequantization.

**Spec:** `docs/superpowers/specs/2026-06-16-quantum-ide-inference-engine-design.md`

---

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml` | Package metadata, deps, pytest/ruff config |
| `src/quantum_engine/__init__.py` | Package marker + version |
| `src/quantum_engine/governor.py` | `Budget`, RAM probe, context cap, admit policy, MLX limits |
| `src/quantum_engine/conversion.py` | `convert()` + `verify()` for the model artifact |
| `src/quantum_engine/model_runtime.py` | `ModelRuntime`: load, `count_tokens`, single-flight `generate`/`stream` |
| `scripts/convert_model.py` | CLI wrapper around `conversion.convert` |
| `evals/perf.py` | Resource-gate harness: tok/s, TTFT, peak RAM |
| `tests/test_governor.py` | Pure-logic tests (no model needed) |
| `tests/test_model_runtime.py` | Runtime tests; integration tests gated on artifact env var |
| `tests/test_conversion.py` | Verification-report logic tests (mocked generation) |
| `tests/conftest.py` | Shared fixtures + `requires_artifact` marker |

**Convention:** integration tests that need the real model are marked `@pytest.mark.requires_artifact` and skipped unless `QE_MODEL_PATH` points at a converted artifact. Pure-logic tests always run.

---

## Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `src/quantum_engine/__init__.py`
- Create: `tests/conftest.py`
- Create: `tests/test_scaffold.py`

- [ ] **Step 1: Write the failing test**

`tests/test_scaffold.py`:
```python
import quantum_engine


def test_version_is_exposed():
    assert quantum_engine.__version__ == "0.1.0"
```

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[project]
name = "quantum-engine"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "mlx>=0.18",
    "mlx-lm>=0.18",
    "psutil>=5.9",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.5"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
markers = [
    "requires_artifact: needs a converted model artifact at $QE_MODEL_PATH",
]

[tool.ruff]
line-length = 100
```

- [ ] **Step 3: Create the package and conftest**

`src/quantum_engine/__init__.py`:
```python
__version__ = "0.1.0"
```

`tests/conftest.py`:
```python
import os
import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("QE_MODEL_PATH"):
        return
    skip = pytest.mark.skip(reason="set QE_MODEL_PATH to run artifact integration tests")
    for item in items:
        if "requires_artifact" in item.keywords:
            item.add_marker(skip)
```

- [ ] **Step 4: Create venv and install**

Run:
```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```
Expected: installs `mlx`, `mlx-lm`, `psutil`, `pytest`, `ruff` without error.

- [ ] **Step 5: Run the test**

Run: `pytest tests/test_scaffold.py -v`
Expected: PASS (1 passed).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/ tests/
git commit -m "chore: scaffold quantum_engine package and test harness"
```

---

## Task 2: Conversion verification spike (de-risk architecture support)

> The model is GGUF-only and the `gemma4_unified` architecture is new. Before building the
> pipeline, confirm mlx-lm can actually run it. This spike produces a recorded finding, not
> production code. Exit criteria are explicit.

**Files:**
- Create: `docs/superpowers/notes/2026-06-16-conversion-spike.md`

- [ ] **Step 1: Download the highest-fidelity GGUF**

Run:
```bash
mkdir -p models/gguf
huggingface-cli download yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF \
  --include "*Q8_0*.gguf" --local-dir models/gguf
```
Expected: a `~12.7 GB` `*Q8_0*.gguf` file under `models/gguf/`.

- [ ] **Step 2: Attempt a direct MLX 4-bit conversion from GGUF**

Run:
```bash
python -m mlx_lm convert --hf-path models/gguf/<file>.gguf \
  -q --q-bits 4 --mlx-path models/mlx-4bit 2>&1 | tee models/convert_attempt.log
```
Expected ONE of:
- **PASS path:** conversion completes → continue to Step 4.
- **FAIL path:** error like "unsupported architecture" / "gguf not supported" → go to Step 3.

- [ ] **Step 3: Record the dequantize fallback (only if Step 2 failed)**

If direct conversion is unsupported, the fallback is GGUF→fp16 safetensors via `llama.cpp`,
then `mlx_lm.convert` from the fp16 dir. Record the exact commands that worked:
```bash
# in a llama.cpp checkout
python convert_hf_to_gguf.py --help   # confirm tooling present
# Dequantize Q8_0 GGUF -> fp16 GGUF, then GGUF -> HF safetensors as needed.
# Capture the working command sequence in the spike note.
```
Record in the note: which path worked, mlx-lm version, the arch string reported.

- [ ] **Step 4: Smoke-generate from the converted artifact**

Run:
```bash
python -c "from mlx_lm import load, generate; m,t=load('models/mlx-4bit'); \
print(generate(m,t,'def fib(n):',max_tokens=40,verbose=False))"
```
Expected: coherent Python tokens (not garbage), confirming the artifact runs.

- [ ] **Step 5: Write the spike note and commit**

`docs/superpowers/notes/2026-06-16-conversion-spike.md` must record: the working conversion
command(s), mlx-lm version, reported architecture, smoke-output sample, and approximate
artifact size on disk.
```bash
git add docs/superpowers/notes/2026-06-16-conversion-spike.md
git commit -m "docs: record GGUF->MLX conversion spike findings"
```

---

## Task 3: Conversion pipeline (`conversion.py`)

**Files:**
- Create: `src/quantum_engine/conversion.py`
- Create: `scripts/convert_model.py`
- Create: `tests/test_conversion.py`

- [ ] **Step 1: Write the failing test (verification logic, mocked generation)**

`tests/test_conversion.py`:
```python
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
```

- [ ] **Step 2: Run it to verify it fails**

Run: `pytest tests/test_conversion.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError: cannot import name 'build_report'`.

- [ ] **Step 3: Implement `conversion.py`**

`src/quantum_engine/conversion.py`:
```python
"""Offline GGUF -> MLX 4-bit conversion + verification.

MLX cannot run GGUF natively, so the model is converted once into an MLX 4-bit
artifact and verified before the runtime is allowed to load it.
"""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    reason: str
    checksum: str


def build_report(artifact: str, checksum: str, smoke_output: str) -> VerifyReport:
    """Pure decision logic so it is unit-testable without a real model."""
    if not smoke_output.strip():
        return VerifyReport(ok=False, reason="smoke output was empty", checksum=checksum)
    return VerifyReport(ok=True, reason="ok", checksum=checksum)


def _dir_checksum(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if f.is_file():
            h.update(f.name.encode())
            h.update(str(f.stat().st_size).encode())
    return h.hexdigest()[:16]


def convert(gguf_path: str, out_dir: str, bits: int = 4) -> str:
    """Run mlx_lm convert. Returns the artifact directory path.

    The exact command was validated in the conversion spike (Task 2). If direct
    GGUF conversion is unsupported, gguf_path should point at the dequantized
    fp16 directory produced by the fallback.
    """
    cmd = [
        "python", "-m", "mlx_lm", "convert",
        "--hf-path", gguf_path,
        "-q", "--q-bits", str(bits),
        "--mlx-path", out_dir,
    ]
    subprocess.run(cmd, check=True)
    return out_dir


def verify(artifact: str) -> VerifyReport:
    """Load the artifact, run a fixed smoke prompt, and judge the output."""
    from mlx_lm import generate, load

    model, tok = load(artifact)
    output = generate(model, tok, "def add(a, b):", max_tokens=24, verbose=False)
    return build_report(
        artifact=artifact,
        checksum=_dir_checksum(Path(artifact)),
        smoke_output=output,
    )
```

`scripts/convert_model.py`:
```python
import argparse

from quantum_engine.conversion import convert, verify


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bits", type=int, default=4)
    args = p.parse_args()

    artifact = convert(args.gguf, args.out, args.bits)
    report = verify(artifact)
    print(report)
    if not report.ok:
        raise SystemExit(f"verification failed: {report.reason}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_conversion.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/quantum_engine/conversion.py scripts/convert_model.py tests/test_conversion.py
git commit -m "feat: add GGUF->MLX conversion pipeline with verification"
```

---

## Task 4: Resource Governor (`governor.py`)

**Files:**
- Create: `src/quantum_engine/governor.py`
- Create: `tests/test_governor.py`

- [ ] **Step 1: Write failing tests for the budget math**

`tests/test_governor.py`:
```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_governor.py -v`
Expected: FAIL with `ImportError: cannot import name 'Budget'`.

- [ ] **Step 3: Implement `governor.py`**

`src/quantum_engine/governor.py`:
```python
"""RAM budget, hard context cap, and MLX wired/cache limits.

Targets the spec's posture: dedicate the machine but hold a ~13 GB peak with
>= ~3 GB slack (docs/.../inference-engine-design.md section 6).
"""
from __future__ import annotations

from dataclasses import dataclass

_OS_RESERVE_GB = 3.5
_ENGINE_RESERVE_GB = 1.2
_PEAK_TARGET_GB = 13.0
_GB = 1024 ** 3


@dataclass(frozen=True)
class Budget:
    total_gb: float
    weights_gb: float
    kv_cache_gb: float
    headroom_gb: float

    @property
    def peak_total_gb(self) -> float:
        return _OS_RESERVE_GB + self.weights_gb + self.kv_cache_gb + _ENGINE_RESERVE_GB

    @classmethod
    def for_machine(cls, total_gb: float, weights_gb: float) -> "Budget":
        # KV cache gets whatever fits under the peak target after fixed costs.
        kv = _PEAK_TARGET_GB - _OS_RESERVE_GB - weights_gb - _ENGINE_RESERVE_GB
        kv = max(0.4, min(kv, 1.0))  # hard-cap KV between 0.4 and 1.0 GB
        headroom = total_gb - (_OS_RESERVE_GB + weights_gb + kv + _ENGINE_RESERVE_GB)
        return cls(total_gb=total_gb, weights_gb=weights_gb, kv_cache_gb=kv, headroom_gb=headroom)

    def context_cap(self, bytes_per_token: int) -> int:
        """Max resident context tokens given the KV budget."""
        return int(self.kv_cache_gb * _GB / bytes_per_token)


class Governor:
    def __init__(self, budget: Budget, bytes_per_token: int) -> None:
        self.budget = budget
        self.bytes_per_token = bytes_per_token

    def context_cap(self) -> int:
        return self.budget.context_cap(self.bytes_per_token)

    def admit(self, requested_tokens: int) -> bool:
        return requested_tokens <= self.context_cap()

    def apply_mlx_limits(self) -> None:
        """Raise the Metal wired limit and bound the cache so the GPU can use
        most of unified memory without exceeding the peak target."""
        import mlx.core as mx

        wired = int((self.budget.weights_gb + self.budget.kv_cache_gb) * _GB)
        mx.set_wired_limit(wired)
        mx.set_cache_limit(int(0.5 * _GB))
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_governor.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add src/quantum_engine/governor.py tests/test_governor.py
git commit -m "feat: add resource governor with hard context cap and MLX limits"
```

---

## Task 5: Model Runtime (`model_runtime.py`)

**Files:**
- Create: `src/quantum_engine/model_runtime.py`
- Create: `tests/test_model_runtime.py`

- [ ] **Step 1: Write failing tests (single-flight + token counting)**

`tests/test_model_runtime.py`:
```python
import threading
import time

import pytest

from quantum_engine.model_runtime import ModelRuntime


class _FakeTokenizer:
    def encode(self, text):
        return text.split()


def test_count_tokens_uses_tokenizer():
    rt = ModelRuntime.__new__(ModelRuntime)
    rt._tokenizer = _FakeTokenizer()
    assert rt.count_tokens("a b c d") == 4


def test_single_flight_serializes_generations():
    rt = ModelRuntime.__new__(ModelRuntime)
    rt._lock = threading.Lock()
    order = []

    def fake_stream(prompt, max_tokens):
        order.append(f"start:{prompt}")
        time.sleep(0.05)
        order.append(f"end:{prompt}")
        yield "tok"

    rt._stream_impl = fake_stream
    t1 = threading.Thread(target=lambda: list(rt.stream("A", 1)))
    t2 = threading.Thread(target=lambda: list(rt.stream("B", 1)))
    t1.start(); t2.start(); t1.join(); t2.join()

    # No interleaving: each generation fully brackets before the next starts.
    assert order in (
        ["start:A", "end:A", "start:B", "end:B"],
        ["start:B", "end:B", "start:A", "end:A"],
    )


@pytest.mark.requires_artifact
def test_real_generation_produces_text():
    import os
    rt = ModelRuntime.load(os.environ["QE_MODEL_PATH"])
    out = "".join(rt.stream("def fib(n):", max_tokens=16))
    assert len(out.strip()) > 0
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_model_runtime.py -v`
Expected: FAIL with `ImportError: cannot import name 'ModelRuntime'`.

- [ ] **Step 3: Implement `model_runtime.py`**

`src/quantum_engine/model_runtime.py`:
```python
"""Single-flight MLX model runtime.

One generation at a time (the spec's concurrency decision): a lock serializes
calls so peak memory stays predictable on the single loaded model instance.
"""
from __future__ import annotations

import threading
from collections.abc import Iterator


class ModelRuntime:
    def __init__(self, model, tokenizer) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._lock = threading.Lock()
        self._stream_impl = self._mlx_stream

    @classmethod
    def load(cls, artifact_path: str) -> "ModelRuntime":
        from mlx_lm import load

        model, tokenizer = load(artifact_path)
        return cls(model, tokenizer)

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text))

    def _mlx_stream(self, prompt: str, max_tokens: int) -> Iterator[str]:
        from mlx_lm import stream_generate

        for resp in stream_generate(
            self._model, self._tokenizer, prompt, max_tokens=max_tokens
        ):
            yield resp.text

    def stream(self, prompt: str, max_tokens: int) -> Iterator[str]:
        """Yield text chunks; serialized so only one generation runs at a time."""
        with self._lock:
            yield from self._stream_impl(prompt, max_tokens)

    def generate(self, prompt: str, max_tokens: int) -> str:
        return "".join(self.stream(prompt, max_tokens))
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_model_runtime.py -v`
Expected: PASS — 2 passed, 1 skipped (`requires_artifact`, since `QE_MODEL_PATH` is unset).

- [ ] **Step 5: Commit**

```bash
git add src/quantum_engine/model_runtime.py tests/test_model_runtime.py
git commit -m "feat: add single-flight MLX model runtime"
```

---

## Task 6: Perf / resource-gate eval (`evals/perf.py`)

**Files:**
- Create: `evals/perf.py`
- Create: `evals/__init__.py`
- Create: `tests/test_perf_report.py`

- [ ] **Step 1: Write failing test for the gate decision**

`tests/test_perf_report.py`:
```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_perf_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals'`.

- [ ] **Step 3: Implement `evals/perf.py`**

`evals/__init__.py`:
```python
```

`evals/perf.py`:
```python
"""Resource-gate harness (spec section 9): decode tok/s, TTFT, peak RAM."""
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
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_perf_report.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Run the full suite + lint**

Run: `pytest -v && ruff check src evals`
Expected: all non-`requires_artifact` tests pass; ruff clean.

- [ ] **Step 6: Run the real resource gate (manual milestone)**

Run (after Task 2/3 produced an artifact):
```bash
python -m evals.perf --model models/mlx-4bit
```
Expected: prints `PerfResult(...)` and `GateResult(passed=True, ...)`. **This is the Plan 1
milestone — the resource gate is green.**

- [ ] **Step 7: Commit**

```bash
git add evals/ tests/test_perf_report.py
git commit -m "feat: add resource-gate perf eval harness"
```

---

## Self-Review

**Spec coverage (Plan 1 scope = conversion, model_runtime, governor, resource gate):**
- `conversion` unit (spec 5.6) → Tasks 2, 3 ✓
- `model_runtime` unit (spec 5.1, single-flight 5.1/decisions) → Task 5 ✓
- `governor` unit (spec 5.5, hard context cap, MLX wired/cache limits) → Task 4 ✓
- Memory budget (spec 6: ~13 GB peak, ≥3 GB headroom) → encoded in `Budget.for_machine` (Task 4), checked by gate (Task 6) ✓
- Resource gate (spec 9, gate-2) → Task 6 ✓
- GGUF→MLX dequant-from-Q8_0 risk (spec 7) → Task 2 spike + Task 3 ✓
- **Deferred to Plan 2 (correct):** `mcp`, `rlm`, `api`, quality gate (spec 9 gate-1). Not a gap.

**Placeholder scan:** Every code step shows complete code; commands have expected output. The
spike (Task 2) has branch-specific commands with explicit PASS/FAIL criteria, not placeholders.
No "TBD"/"handle edge cases".

**Type consistency:** `Budget.for_machine(total_gb, weights_gb)` and `.context_cap(bytes_per_token)`
used consistently in Tasks 4 and 6. `Governor(budget, bytes_per_token)` consistent. `ModelRuntime.load`,
`.stream(prompt, max_tokens)`, `.count_tokens` consistent across Tasks 5 and 6. `PerfResult` /
`GateResult` / `evaluate_gate(result, min_tok_s, max_ram_gb)` consistent in Task 6.
