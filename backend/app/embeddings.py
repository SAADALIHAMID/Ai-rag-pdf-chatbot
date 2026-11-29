import gc
from typing import List
import numpy as np
import logging
from app.config import settings

logger = logging.getLogger(__name__)

# Small ONNX batches on purpose. Measured 29 Nov 2026 (Tate video,
# 649 transcript segments -> 32 chunks): the model load alone adds
# ~200 MB RSS, and one 32-chunk batch adds ~240 MB more — peak
# 501 MB locally, over Render Free's 512 MB once the app baseline
# is added, so the worker was OOM-killed mid-job ("Failed to fetch",
# backend offline). Batches of 8 keep the batch spike to ~60 MB.
EMBED_BATCH_SIZE = 8


class LocalEmbeddingEngine:
    """
    ONNX-powered Embedding Engine (all-MiniLM-L6-v2).

    Measured memory (29 Nov 2026): ~200 MB RSS on first model load,
    plus ~60 MB per 8-chunk batch. Do NOT raise the batch size without
    re-measuring peak RSS against Render Free's 512 MB limit — a
    32-chunk batch peaked at 501 MB locally and OOM-killed the worker.
    """
    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LocalEmbeddingEngine, cls).__new__(cls)
        return cls._instance

    @property
    def model(self):
        if self._model is None:
            logger.info("Initializing ONNX all-MiniLM-L6-v2 embedding model...")
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            self._model = DefaultEmbeddingFunction()
            logger.info("Successfully initialized ONNX all-MiniLM-L6-v2 engine.")
        return self._model

    def embed_documents(self, texts: List[str], batch_size: int = EMBED_BATCH_SIZE) -> List[List[float]]:
        """Vectorize document chunks in small batches with ONNX Runtime.

        Small batches keep peak RSS low on 512 MB instances (see the
        note on EMBED_BATCH_SIZE); temporaries are released per batch.
        """
        if not texts:
            return []
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embs = self.model(batch)
            all_embeddings.extend([list(map(float, e)) for e in embs])
            del embs
            gc.collect()
        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """Vectorize user search query with ONNX Runtime."""
        emb = self.model([query])[0]
        return list(map(float, emb))

# Global singleton
embedding_engine = LocalEmbeddingEngine()
