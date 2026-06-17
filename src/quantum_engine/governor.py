"""RAM budget, hard context cap, and MLX wired/cache limits.

Targets the spec's posture: dedicate the machine but hold a ~13 GB peak with
>= ~3 GB slack.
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
