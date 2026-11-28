"""Loads the pretrained CPU models once. No LLMs, no fine-tuning, no network calls after the first download."""
import os, time, threading
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
torch.set_num_threads(int(os.environ.get("NOLLM_THREADS", "4")))

EMBED_ID = "BAAI/bge-small-en-v1.5"                  # MIT, 33M
RERANK_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"    # Apache-2.0, 23M (trained on MS MARCO: non-commercial data, see README)
EXTRACT_ID = "fastino/gliner2-base-v1"               # Apache-2.0, 205M
BGE_QUERY = "Represent this sentence for searching relevant passages: "

_lock = threading.Lock()
_M = {}


def get():
    with _lock:
        if not _M:
            t = time.perf_counter()
            from sentence_transformers import SentenceTransformer, CrossEncoder
            from gliner2 import GLiNER2
            _M["embed"] = SentenceTransformer(EMBED_ID, device="cpu")
            _M["rerank"] = CrossEncoder(RERANK_ID, device="cpu")
            _M["extract"] = GLiNER2.from_pretrained(EXTRACT_ID)
            _M["extract"].eval()
            try:                                       # clause splitting (grammar parser, MIT, ~12 MB); optional: the engine falls back to a regex without it
                import spacy
                _M["nlp"] = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
            except Exception:
                _M["nlp"] = None
            _M["load_s"] = time.perf_counter() - t
        return _M
