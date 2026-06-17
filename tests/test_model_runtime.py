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
    t1.start()
    t2.start()
    t1.join()
    t2.join()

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
