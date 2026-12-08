"""Tests for the ONNX embedding engine's batching.

Regression: a 32-chunk batch spiked RSS by ~240 MB on top of the
~200 MB model load (peak 501 MB locally), OOM-killing the Render
Free (512 MB) worker mid-background-job on 29 Nov 2026. Batches must
stay small; the fake model records the batch sizes it receives.
Run:  .venv/bin/python -m pytest tests/test_embeddings.py -v
"""
from app.embeddings import EMBED_BATCH_SIZE, embedding_engine


class _FakeModel:
    def __init__(self):
        self.batch_sizes = []

    def __call__(self, texts):
        self.batch_sizes.append(len(texts))
        return [[0.1] * 384 for _ in texts]


def test_embed_documents_uses_small_batches(monkeypatch):
    fake = _FakeModel()
    monkeypatch.setattr(embedding_engine, "_model", fake)
    texts = [f"chunk number {i} about tacos in Austin" for i in range(20)]
    result = embedding_engine.embed_documents(texts)
    assert len(result) == 20
    assert all(isinstance(e, list) and len(e) == 384 for e in result)
    assert fake.batch_sizes, "model was never called"
    assert max(fake.batch_sizes) <= EMBED_BATCH_SIZE
    assert max(fake.batch_sizes) <= 8


def test_embed_documents_empty_returns_empty():
    assert embedding_engine.embed_documents([]) == []
