# Quantum IDE — Inference Engine (v1) Design

**Date:** 2026-06-16
**Status:** Approved design, pre-implementation
**Author:** rajesh + Claude
**Target hardware:** MacBook Pro M4, 10-core (4P/6E), 16 GB unified memory, macOS (Darwin 25.5)

---

## 1. Product context

Quantum is an agentic, Cursor/Antigravity-style IDE that runs a **local** LLM. The full
product is a multi-subsystem effort:

1. **IDE shell** — editor, file tree, panels, terminal (deferred).
2. **Local inference engine** — MLX-served model + Recursive Language Modeling (RLM)
   orchestration. **(this spec)**
3. **MCP tool layer** — filesystem edits, code execution, workspace search, web search.
4. **Agent loop** — connects the model to the tools.

This document specs **v1 only: the headless inference engine + MCP tools.** We prove the
hardest part — a 12B model doing useful, long-context, agentic work inside 16 GB — before
committing to a UI shell. The engine exposes a clean local API so any future shell consumes
it without touching internals.

### Key components (verified)

- **Model:** [`yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF`](https://huggingface.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF)
  — a 12B Gemma-4 coder distill, GGUF format. Quants: Q2_K (4.83 GB) → Q8_0 (12.7 GB);
  Q4_K_M is 7.38 GB.
- **RLM:** [Recursive Language Models, arXiv:2512.24601](https://arxiv.org/abs/2512.24601)
  (Zhang, Kraska, Khattab — MIT CSAIL). RLM is an **inference orchestration pattern**, not a
  model variant: the root LM keeps the long prompt as a *variable in a Python REPL* and writes
  code to slice, inspect, and **recursively call itself** over chunks. Effective context grows
  without the root model ever holding the whole input.

---

## 2. Goals & non-goals

### Goals (v1)
- Serve the Gemma-12B coder model on the M4 GPU via **MLX**, single-flight (serialized).
- Implement the **RLM orchestration loop** so the engine answers queries over a workspace
  **larger than the model's raw context window**.
- Expose tools over **MCP**: filesystem edit/create, sandboxed code REPL, workspace search.
- Stay within a **16 GB "dedicate the machine" memory budget** with active governance.
- Ship a local **HTTP/SSE API** (OpenAI-compatible + an `/rlm` endpoint).
- Provide an **eval harness** that proves RLM earns its complexity (both gates, §9).

### Non-goals (v1) — YAGNI
- No UI shell (C++/Qt, Tauri, VS Code fork — all deferred).
- No web search (phase 2; interface is designed but not wired).
- No batched/concurrent generation (single-flight only).
- No non-MLX runtime (no llama.cpp fallback in v1).
- No autonomous multi-file refactor flows.

---

## 3. Decisions log

| Decision | Choice | Rationale |
|---|---|---|
| Inference runtime | **MLX, model converted to MLX 4-bit** | Honors the GPU-optimization goal; best Apple-silicon GPU utilization; unified-memory native. MLX **cannot run GGUF natively**, so conversion is required (§7). |
| Memory posture | **Dedicate the machine, but hold ≥ ~3 GB slack** | User closes heavy apps, yet the budget targets a ~13 GB peak (not the 16 GB edge) via a hard context cap. Q4 default; 5/6-bit opt-in (spends the headroom). Governor raises the Metal wired limit so the GPU can use most of unified memory. |
| v1 scope | **Inference engine first, headless** | Prove the hard part (12B + RLM in 16 GB) before building any shell. |
| Engine language | **Python** | Home of `mlx`, `mlx-lm`, the RLM REPL, and the MCP Python SDK. |
| Shell (future) | **Open; C++/Qt is lead candidate** | MLX's core is C++, so a C++ shell can embed the engine in-process (no IPC). Decided in a later phase. |
| Success bar | **Both gates** — quality + resource | RLM must beat a vanilla single call on long context **and** stay within the RAM/perf budget. |
| Concurrency | **Single-flight / serialized** | Matches the single-model-instance RAM reality; predictable memory; queue extra requests. |

---

## 4. Architecture overview

```
Future Shells (deferred): C++/Qt · Tauri · VS Code fork
        ▲
Local Inference API  — HTTP + SSE · OpenAI-compatible + /rlm
        ▲
Agent Loop  ┊  RLM Orchestrator (REPL context · recursion policy)
        ▲                 ▲
MCP Tool Layer: FS Edit/Create · Code REPL · Workspace Search · [Web Search = phase 2]
        ▲
MLX Model Runtime (Gemma-12B 4-bit · KV cache · Metal)  ┊  Resource Governor
        ▲
Conversion Pipeline: GGUF → fp16 → MLX 4-bit (offline, verified)
```

### Core insight that makes 16 GB work
Because the root model **never holds the whole context** (it keeps it as a REPL variable and
pulls in slices), the **root KV cache stays small**. That is what lets a 12B model behave like
it has a huge context window without quadratic memory blowup. Recursive sub-calls run
**sequentially on the same loaded model instance** — two 12B models cannot coexist in 16 GB —
bounded by a recursion-depth / fan-out / wall-clock budget.

---

## 5. The seven units

Each unit has one purpose, a defined interface, and is independently testable.

### 5.1 `model_runtime`
- **Does:** Loads the MLX 4-bit model; tokenization; KV-cache management; streaming text
  generation. No orchestration logic.
- **Interface:** `load(path, opts)`, `generate(prompt, params) -> stream[token]`,
  `count_tokens(text) -> int`, `reset_cache()`.
- **Depends on:** `mlx`, `mlx-lm`, the converted model artifact, `governor` (for cache/wired
  limits).
- **Constraints:** Single-flight; one in-flight generation, others queue.

### 5.2 `rlm`
- **Does:** The RLM orchestrator. Holds the long context as a REPL variable; runs the
  root-model loop; emits/executes REPL code to slice and inspect; dispatches recursive
  sub-calls; aggregates the final answer.
- **Interface:** `run(query, context_refs, budget) -> answer`, where `budget` = max depth, max
  fan-out, max sub-calls, max wall-clock.
- **Depends on:** `model_runtime`, `mcp` (Code REPL tool), `governor`.
- **Policy:** Sequential sub-calls; depth/fan-out/wall-clock caps; deterministic aggregation
  step.

### 5.3 `mcp`
- **Does:** MCP client + the v1 MCP servers.
  - **FS Edit/Create** — read, create, patch/edit files (idempotent patch semantics).
  - **Code REPL** — sandboxed Python execution; also backs the RLM REPL.
  - **Workspace Search** — ripgrep-backed text search over the workspace.
  - **Web Search** — *interface only, not wired in v1.*
- **Interface:** MCP tool schemas per tool; `client.call(tool, args) -> result | error`.
- **Depends on:** MCP Python SDK, `ripgrep`, the sandbox (`sandbox-exec` / resource limits).

### 5.4 `api`
- **Does:** FastAPI HTTP server with SSE streaming.
- **Endpoints:** `POST /v1/chat/completions` (OpenAI-compatible, `rlm: bool` flag),
  `POST /rlm` (explicit RLM run with context refs + budget), `GET /health`, `GET /metrics`.
- **Depends on:** `agent loop` (in `rlm` + `mcp`), `governor` (readiness/back-pressure).

### 5.5 `governor`
- **Does:** RAM monitoring; sets MLX wired/cache limits (`mx.set_wired_limit`,
  `mx.set_cache_limit`, `iogpu.wired_limit_mb`) so the GPU can use most of unified memory;
  enforces the **hard context cap** and budget policy; OOM back-pressure (pre-flight
  token-budget check; reduce recursion fan-out / reject before OOM rather than crash) so the
  ~13 GB peak / ≥ ~3 GB headroom target (§6) holds.
- **Interface:** `admit(request) -> ok | reject`, `current_budget() -> Budget`,
  `context_cap() -> int`, `apply_mlx_limits()`.
- **Depends on:** mach VM stats, `mlx.core`.

### 5.6 `conversion`
- **Does:** Offline pipeline that turns the GGUF release into an MLX 4-bit artifact, **with
  verification** (smoke generation + checksum).
- **Pipeline:** `GGUF (Q8_0) → dequantize → fp16 safetensors → mlx_lm.convert -q (4-bit)`.
  - **Why dequantize from Q8_0:** the HF repo is GGUF-only. Re-quantizing an already-quantized
    file compounds loss, so we start from the **highest-fidelity** GGUF (Q8_0, 12.7 GB) to
    minimize compounding error before MLX 4-bit quantization.
- **Interface:** `convert(gguf_path, out_dir, bits=4) -> artifact`, `verify(artifact) -> report`.

### 5.7 `evals`
- **Does:** Proves the design. Two harnesses:
  - **Perf/RAM:** tokens/sec (decode), time-to-first-token, peak RSS under load.
  - **Long-context correctness:** "needle-in-a-repo" — RLM must answer queries over a
    workspace **larger than the model's raw context**, where a single vanilla call fails.
- **Interface:** `run_perf() -> metrics`, `run_longctx() -> {rlm_score, vanilla_score}`.

---

## 6. Memory budget (dedicate-the-machine posture)

| Consumer | Budget |
|---|---|
| macOS + essentials | ~3.5 GB |
| Gemma-12B MLX 4-bit weights | ~6.7 GB |
| KV cache — **hard context cap** (root small via RLM) | ~0.6–1.0 GB |
| Python + REPL sandbox + engine | ~1.2 GB |
| **Engine working set (model + KV + runtime)** | **~8.5–8.9 GB** |
| **Peak total (incl. macOS)** | **~12.0–12.4 GB** |
| **Designed headroom / OOM guard** | **~3.6–4.0 GB** |

The budget is deliberately held to a **~13 GB peak with ≥ ~3 GB of slack** rather than running
the machine to the edge. The key lever is a **hard context cap** on the KV cache (configurable;
default tuned so the root window plus the one active sub-call window fit in ≤ ~1 GB). **RLM is
what makes a hard cap safe** — the root model never needs the full input resident, so capping
its context doesn't cap effective context. The Governor still raises the Metal/MLX
wired-memory limit so the GPU's working set isn't capped below the model size (default macOS
caps GPU working set well under full unified memory). 4-bit remains the default; 5/6-bit is
available but **consumes the designed headroom**, so it's opt-in rather than recommended.

---

## 7. GGUF → MLX conversion (critical path)

MLX does **not** run GGUF weights natively. The model ships GGUF-only, so v1 includes an
offline conversion step (§5.6). The artifact is produced once, verified, and cached on disk;
the runtime loads the MLX artifact, never the GGUF. Verification = (1) checksum of the output,
(2) a smoke generation that must produce coherent tokens, (3) a tokenizer round-trip check.

**Risk:** double quantization (GGUF → MLX 4-bit) degrades quality. Mitigations: dequantize
from the highest GGUF (Q8_0); offer a 5/6-bit MLX option (dedicate posture has the RAM); the
`evals` long-context gate catches unacceptable degradation before we build on it.

---

## 8. Data flow & error handling

**Happy path (RLM mode):** Request → `api` → Agent Loop → `rlm.run()`. The Orchestrator loads
the large context into the REPL variable; the root model emits REPL code to slice/recurse;
sub-calls hit `model_runtime` **sequentially**; results aggregate; tool calls (file edits,
search) route through the `mcp` client; the streamed answer returns over SSE.

**Guards:**
- **Pre-flight token-budget check** (Governor) — reject or downgrade before admitting work that
  would OOM.
- **Recursion caps** — max depth, max fan-out, max sub-calls, max wall-clock; abort cleanly on
  breach.
- **REPL sandbox** — `sandbox-exec` + timeouts + resource limits; no network in the REPL (web
  search is a separate, explicit tool in phase 2).
- **Structured tool errors** — tool failures return structured errors fed back to the model,
  not raw exceptions.
- **Load/convert failures** — conversion verification must pass before the runtime will load an
  artifact; load failure is fatal and surfaced via `/health`.

---

## 9. Success criteria — both gates

v1 is successful only if **both** pass:

1. **Quality gate:** On the long-context eval, RLM correctly answers queries over a workspace
   **larger than the model's raw context window**, and **beats a single vanilla call** that
   fails or degrades on the same input.
2. **Resource gate:** Under load, the engine sustains a perf/RAM target — **peak RSS stays
   within the §6 budget (≤ ~13 GB, leaving ≥ ~3 GB headroom, no swap)** and **decode
   throughput meets a floor** (target ≥ ~12 tok/s; to be confirmed empirically on M4 during
   `evals`).

(The exact tok/s floor is finalized after the first `model_runtime` benchmark; the gate is the
mechanism, the number is calibrated to measured M4 4-bit 12B performance.)

---

## 10. Testing strategy

- **Unit:** `rlm` slicing/recursion/aggregation logic with a **mocked** `model_runtime`;
  `governor` budget math; `conversion` verification.
- **Golden:** `mcp` FS tools — patch correctness, idempotency, create-vs-overwrite semantics.
- **Security:** REPL sandbox escapes, timeouts, no-network enforcement, recursion-bomb guard.
- **Resource regression:** assert peak RSS under threshold across a representative run.
- **End-to-end evals:** the §9 perf + long-context harnesses (also the success gates).

---

## 11. Phased roadmap

- **v1 (this spec):** `conversion` → `model_runtime` → `governor` → `mcp` (FS, REPL, search) →
  `rlm` → `api` → `evals`. Headless. Both gates green.
- **Phase 2:** Web search MCP tool; richer agent loop; optional 5/6-bit profile.
- **Phase 3:** UI shell (decide C++/Qt vs Tauri vs VS Code fork; C++/Qt favored for in-process
  MLX).

---

## 12. Open risks

| Risk | Mitigation |
|---|---|
| Double-quantization quality loss (GGUF→MLX) | Start from Q8_0; 5/6-bit option; quality gate catches it. |
| 12B 4-bit too slow on M4 for interactive use | Measure early in `model_runtime`; calibrate the tok/s floor; speculative decoding deferred (RAM-tight). |
| RLM sequential sub-calls make latency high | Budget caps; cache prompt prefixes where possible; measure in `evals`. |
| Wired-limit tuning destabilizes macOS | Conservative default; Governor backs off on memory pressure; never exceed a safe ceiling. |
| Model/paper are research artifacts that change | Pin versions; verification step on every conversion. |
