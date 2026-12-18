from typing import List, Dict, Any, Optional
import re
import time
import logging
from rank_bm25 import BM25Okapi
from app.config import settings
from app.vectorstore import vector_store

logger = logging.getLogger(__name__)

def normalize_query(query: str) -> str:
    """Normalize common typos, plural forms, and punctuation in user queries."""
    typo_map = {
        r"\bpromt\b": "prompt",
        r"\bpromts\b": "prompts",
        r"\barchtecture\b": "architecture",
        r"\brequriment\b": "requirement",
        r"\brequirment\b": "requirement",
        r"\brequirments\b": "requirements",
        r"\bspec\b": "specification",
        r"\bspecs\b": "specifications",
    }
    q = query.strip()
    for pattern, replacement in typo_map.items():
        q = re.sub(pattern, replacement, q, flags=re.IGNORECASE)
    return q

_STOPWORDS = {
    "what", "which", "when", "where", "who", "whom", "whose", "why",
    "how", "does", "did", "the", "this", "that", "these", "those",
    "with", "from", "into", "about", "tell", "give", "show", "list",
    "please", "document", "file", "pdf", "uploaded", "offer",
}


class HybridRetriever:
    def __init__(self):
        self.bm25_indices: Dict[str, BM25Okapi] = {}
        self.bm25_chunks: Dict[str, List[Dict[str, Any]]] = {}
        # Last retrieve() timing split, surfaced in the API sources
        # event so slow retrieval is measurable live, not guessed.
        self.last_timing: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        """
        Compound alphanumeric tokenizer for BM25.
        Captures compound identifiers (e.g. 'v1.2', 'aegis-9', 'iso-9001'),
        individual words, and automatically collapses letter-spaced headers (e.g. 'P R O M P T' -> 'prompt').
        """
        text_lower = text.lower()
        # Collapse spaced uppercase / lowercase letters (e.g. 'p r o m p t' -> 'prompt')
        collapsed = re.sub(r'(?<=\b[a-z0-9])\s+(?=[a-z0-9]\b)', '', text_lower)
        
        compounds = re.findall(r"[a-z0-9]+(?:[\.\-_][a-z0-9]+)+", text_lower)
        words = re.findall(r"\w+", text_lower)
        collapsed_words = re.findall(r"\w+", collapsed)
        return list(set(words + compounds + collapsed_words))

    def update_bm25_index(self, doc_id: Optional[str] = None):
        """Build or refresh BM25 inverted index from ChromaDB documents."""
        key = doc_id or "all"
        chunks = vector_store.get_all_chunks_for_doc(doc_id)
        if not chunks:
            return

        corpus_tokens = [self._tokenize(c["text"]) for c in chunks]
        self.bm25_indices[key] = BM25Okapi(corpus_tokens)
        self.bm25_chunks[key] = chunks
        logger.info(f"Built BM25 index for '{key}' with {len(chunks)} chunks.")

    def sparse_search(
        self,
        query: str,
        n_results: int = settings.TOP_K_SPARSE,
        doc_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Sparse BM25 search for exact alphanumeric keywords, terms, and codes."""
        key = doc_id or "all"
        if key not in self.bm25_indices:
            self.update_bm25_index(doc_id)

        bm25 = self.bm25_indices.get(key)
        chunks = self.bm25_chunks.get(key)

        if not bm25 or not chunks:
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        doc_scores = bm25.get_scores(tokens)
        # Rank by BM25 + keyword overlap. BM25Okapi IDF goes negative
        # for terms in over half the chunks (small documents: the
        # company name is everywhere), so raw scores were <= 0 and
        # every sparse candidate was filtered out live — retrieval
        # always paid the ~6s dense embedding (18 Dec 2026).
        content_words = {
            w for w in re.findall(r"[a-z0-9]+", query.lower())
            if len(w) > 2 and w not in _STOPWORDS
        }
        ranked = []
        for idx, chunk in enumerate(chunks):
            text = (chunk.get("text") or "").lower()
            matched = sum(1 for w in content_words if w in text)
            if matched == 0 and float(doc_scores[idx]) <= 0:
                continue
            ranked.append((float(doc_scores[idx]) + matched, idx, matched))
        ranked.sort(reverse=True)

        sparse_candidates = []
        for score, idx, matched in ranked[:n_results]:
            chunk = chunks[idx].copy()
            chunk["score"] = score
            chunk["matched_words"] = matched
            chunk["source"] = "sparse_bm25"
            sparse_candidates.append(chunk)

        return sparse_candidates

    def retrieve(
        self,
        query: str,
        doc_id: Optional[str] = None,
        top_dense: int = settings.TOP_K_DENSE,
        top_sparse: int = settings.TOP_K_SPARSE
    ) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval combining Dense Vector Search (ChromaDB) and Sparse BM25 Keyword Search.
        Merges, normalizes, deduplicates into a unified Top 20 candidate pool.
        """
        clean_query = normalize_query(query)
        started = time.time()

        # 1. Sparse BM25 first (18 Dec 2026 speed fix): measured live
        # retrieval was ~5s on Render Free, dominated by the ONNX
        # query embedding. When BM25 already finds chunks containing
        # most of the question's content words, dense search adds
        # nothing the reranker needs — skip the embedding entirely.
        # Semantic questions with weak keyword overlap still run the
        # full hybrid path below.
        sparse_results = self.sparse_search(query=clean_query, n_results=top_sparse, doc_id=doc_id)
        sparse_s = time.time() - started
        content_words = [
            w for w in re.findall(r"[a-z0-9]+", clean_query.lower())
            if len(w) > 2 and w not in _STOPWORDS
        ]
        if sparse_results and len(content_words) >= 2:
            top_text = (sparse_results[0].get("text") or "").lower()
            matched = sum(1 for w in set(content_words) if w in top_text)
            if matched >= 2 and matched / len(set(content_words)) >= 0.5:
                self.last_timing = {
                    "sparse_s": round(sparse_s, 3),
                    "dense_s": 0.0,
                    "dense_skipped": 1,
                }
                logger.info(
                    f"BM25 strong match ({matched}/{len(set(content_words))} "
                    f"content words) — skipped dense embedding."
                )
                return sparse_results

        # 2. Dense Vector Retrieval (Top 10)
        dense_started = time.time()
        dense_results = vector_store.dense_search(query=clean_query, n_results=top_dense, doc_id=doc_id)
        self.last_timing = {
            "sparse_s": round(sparse_s, 3),
            "dense_s": round(time.time() - dense_started, 3),
            "dense_skipped": 0,
        }

        # 3. Deduplicate and merge candidates
        seen_ids = set()
        merged_candidates = []

        # Add dense results first (captures semantic context)
        for chunk in dense_results:
            if chunk["chunk_id"] not in seen_ids:
                seen_ids.add(chunk["chunk_id"])
                merged_candidates.append(chunk)

        # Add sparse results (captures exact codes, dates, names)
        for chunk in sparse_results:
            if chunk["chunk_id"] not in seen_ids:
                seen_ids.add(chunk["chunk_id"])
                merged_candidates.append(chunk)

        logger.info(
            f"Hybrid retrieval retrieved {len(dense_results)} dense and {len(sparse_results)} sparse chunks. "
            f"Total unique candidates: {len(merged_candidates)}"
        )
        return merged_candidates

# Global singleton
hybrid_retriever = HybridRetriever()
