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

    The exact command was validated in the conversion spike. If direct GGUF
    conversion is unsupported, gguf_path should point at the dequantized fp16
    directory produced by the fallback.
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
