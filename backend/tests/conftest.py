"""Pytest config for backend tests.

Isolates the app from the real data dir: ChromaDB, uploads and summary
cache all go to a temp dir, and Groq gets a dummy key (tests monkeypatch
the LLM call, so no network call to Groq is ever made).
"""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="documind-test-"))
os.environ["CHROMA_PERSIST_DIR"] = str(_TMP / "chroma")
os.environ["DATA_DIR"] = str(_TMP / "data")
os.environ["SUMMARY_CACHE_DIR"] = str(_TMP / "summaries")
os.environ["GROQ_API_KEY"] = "test_dummy_key"

# VM quirk (not a repo bug): the sandbox proxy vars list bracketed IPv6
# hosts like "[::1]" in NO_PROXY, and httpx — used by ChromaDB's ONNX
# model downloader — crashes parsing them ("Invalid port: ':1]'").
# Strip bracketed entries; the proxy itself stays in place.
for _var in ("NO_PROXY", "no_proxy"):
    _val = os.environ.get(_var, "")
    _parts = [p for p in _val.split(",") if not (p.startswith("[") and p.endswith("]"))]
    os.environ[_var] = ",".join(_parts)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
