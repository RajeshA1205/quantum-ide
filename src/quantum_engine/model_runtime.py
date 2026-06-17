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
