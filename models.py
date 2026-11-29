"""Loads the pretrained CPU models once. No LLMs, no fine-tuning, no network calls after the first download."""
import os, time, threading, gc, atexit, shutil, tempfile
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_NT = os.environ.get("NOLLM_THREADS", "4")
# a container sees the host's cores, not its CPU quota: cap every native thread pool (OpenMP/MKL/BLAS/Rayon) at the
# quota, otherwise dozens of spinning threads get throttled by the CFS quota and every model call slows down
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, _NT)
import torch
torch.set_num_threads(int(_NT))
try:
    torch.set_num_interop_threads(1)      # one request at a time per worker: no inter-op parallelism needed
except RuntimeError:
    pass

EMBED_ID = "BAAI/bge-small-en-v1.5"                  # MIT, 33M
RERANK_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"    # Apache-2.0, 23M (trained on MS MARCO: non-commercial data, see README)
EXTRACT_ID = "fastino/gliner2-base-v1"               # Apache-2.0, 205M
BGE_QUERY = "Represent this sentence for searching relevant passages: "

_lock = threading.Lock()
_M = {}
_MM_DIR = []


def trim_memory(collect=False):
    """Hand freed heap pages back to the OS (glibc keeps them otherwise: RSS only ever grows on a long-running server)."""
    try:
        if collect:
            gc.collect()
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


try:                                  # few malloc arenas: every torch/BLAS thread otherwise keeps its own freed memory
    import ctypes
    ctypes.CDLL("libc.so.6").mallopt(-8, 2)       # M_ARENA_MAX = 2
except Exception:
    pass


def mmap_embeddings(root, min_params=2_000_000):
    """Move big nn.Embedding tables out of RAM into a read-only (copy-on-write) memory map of an .npy file. A lookup only touches the rows of
    the tokens it sees, so the resident size is a few MB instead of hundreds. The values are the same bits, so outputs are identical."""
    import numpy as np
    import torch
    if not _MM_DIR:
        d = tempfile.mkdtemp(prefix="nollm_mm_")
        _MM_DIR.append(d)
        atexit.register(shutil.rmtree, d, True)
    n = 0
    for name, mod in root.named_modules():
        if isinstance(mod, torch.nn.Embedding) and mod.weight.numel() >= min_params:
            path = os.path.join(_MM_DIR[0], f"emb_{id(mod)}.npy")
            w = mod.weight.detach().cpu().contiguous()
            if w.dtype != torch.float32:
                continue
            np.save(path, w.numpy())
            del w
            arr = np.load(path, mmap_mode="c")
            mod.weight = torch.nn.Parameter(torch.from_numpy(arr), requires_grad=False)
            n += 1
    return n


def get():
    with _lock:
        if not _M:
            t = time.perf_counter()
            from gliner2 import GLiNER2
            # the biggest model first: its load-time peak (random init + checkpoint pages) then stacks on a small base, not on every other library
            _M["extract"] = GLiNER2.from_pretrained(EXTRACT_ID)
            _M["extract"].eval()
            if os.environ.get("NOLLM_MMAP", "1") != "0":
                mmap_embeddings(_M["extract"])
            trim_memory(True)
            from sentence_transformers import SentenceTransformer, CrossEncoder
            _M["embed"] = SentenceTransformer(EMBED_ID, device="cpu")
            _M["rerank"] = CrossEncoder(RERANK_ID, device="cpu")
            if os.environ.get("NOLLM_MMAP", "1") != "0":
                for k in ("rerank", "embed"):
                    mmap_embeddings(_M[k])
            trim_memory(True)
            try:                                       # clause splitting (grammar parser, MIT, ~12 MB); optional: the engine falls back to a regex without it
                import spacy
                _M["nlp"] = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
            except Exception:
                _M["nlp"] = None
            _M["load_s"] = time.perf_counter() - t
        return _M
