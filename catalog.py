"""Full Composio catalogue (thousands of tools, ~2k apps) with a two-stage retriever. CPU only, no network.

Data is produced offline by build_catalog.py / embed_catalog.py and lives in data/full/. Custom tools in the same
format (data/custom_tools.json, see README) are merged at load.

Stage 1 (apps)  : score every app by its best tool similarity + its own description embedding; keep a shortlist
                  (or exactly the apps the user named).
Stage 2 (tools) : BM25 (sparse matrix over tool text) + bge dense similarity inside the shortlist, reciprocal-rank fusion.
"""
from __future__ import annotations

import gzip, json, re
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import models

DATA = Path(__file__).resolve().parent / "data"
FULL = DATA / "full"
APP_SHORTLIST = 30


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def norm_alias(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def tool_doc(app_name, name, title, desc, pnames):
    """Short document for the dense index: app, action words from the slug, title. (Adding descriptions/parameter lists
    made generic requests drift towards verbose tools; dev_full6.py: title-only 34/40 vs full 31/40 top-1.)"""
    words = " ".join(name.split("_")[1:]).lower() if "_" in name else name.lower()
    return f"{app_name}: {words}. {title}."


class LazyTools:
    """dict-like: tool name -> full tool dict (parameters etc.), loading per-app shards on demand."""

    def __init__(self, cat):
        self.cat = cat
        self.cache = {}
        self.shards = {}

    def _shard(self, slug):
        if slug not in self.shards:
            if len(self.shards) > 6:          # a shard is a whole app's tools with descriptions (up to tens of MB decoded)
                self.shards.clear()
            p = FULL / "shards" / f"{slug}.json.gz"
            rows = json.loads(gzip.open(p, "rt").read()) if p.exists() else []
            self.shards[slug] = {r["name"]: r for r in rows}
        return self.shards[slug]

    def get(self, name, default=None):
        if name in self.cache:
            return self.cache[name]
        if len(self.cache) > 600:
            self.cache.clear()
        i = self.cat.name_idx.get(name)
        if i is None:
            return default
        if name in self.cat.custom:
            return self.cat.custom[name]
        t = self._shard(self.cat.apps[self.cat.app_of[i]]["slug"]).get(name)
        if t is not None:
            t = dict(t)
            t["app"] = self.cat.apps[self.cat.app_of[i]]["slug"]
            self.cache[name] = t
        return t

    def __getitem__(self, name):
        t = self.get(name)
        if t is None:
            raise KeyError(name)
        return t

    def __contains__(self, name):
        return name in self.cat.name_idx


class Catalog:
    def __init__(self, embed_custom=True):
        self.apps = json.loads((FULL / "apps.json").read_text())
        m = json.loads(gzip.open(FULL / "tools_meta.json.gz", "rt").read())
        self.names, self.app_of, self.titles, self.descs, self.cls, self.risky = (
            m["name"], m["app"], m["title"], m["desc"], m["cls"], m["risky"])
        self.emb_q = np.load(FULL / "tool_emb.npy")                       # int8, (N, 384)
        self.app_emb = np.load(FULL / "app_emb.npy")                      # float32, (A, 384)
        self.verbs = json.loads((FULL / "verbs.json").read_text())
        self.custom = {}
        self.custom_apps = set()
        self._merge_custom(embed_custom)
        self.n = len(self.names)
        self.name_idx = {n: i for i, n in enumerate(self.names)}
        self.app_idx = {a["slug"]: i for i, a in enumerate(self.apps)}
        self.app_of_arr = np.asarray(self.app_of)
        # tools are stored contiguous per app (sorted); custom tools were appended -> use boolean lookup instead
        self.app_tools = {}
        for i, a in enumerate(self.app_of):
            self.app_tools.setdefault(a, []).append(i)
        self.app_tools = {a: np.asarray(v) for a, v in self.app_tools.items()}
        self.by_name = LazyTools(self)
        self._build_bm25()

    # ------------------------------------------------------------------ custom tools
    def _merge_custom(self, embed):
        p = DATA / "custom_tools.json"
        if not p.exists():
            return
        rows = json.loads(p.read_text())
        rows = rows.get("tools", rows) if isinstance(rows, dict) else rows
        if not rows:
            return
        docs = []
        for t in rows:
            slug = t["app"].lower()
            if slug not in {a["slug"] for a in self.apps}:
                self.custom_apps.add(slug)
                self.apps.append({"slug": slug, "name": t.get("app_name", t["app"]), "url": "", "desc": t.get("app_desc", ""),
                                  "cat": t.get("category", "custom")})
                self.app_emb = np.vstack([self.app_emb, np.zeros((1, self.app_emb.shape[1]), np.float32)])
            ai = next(i for i, a in enumerate(self.apps) if a["slug"] == slug)
            t.setdefault("category", self.apps[ai]["cat"])
            t.setdefault("params", []); t.setdefault("returns", []); t.setdefault("risky", False)
            t["cls"] = t.get("cls") or self.verbs.get(t["name"].split("_")[1].lower() if "_" in t["name"] else "", "other")
            self.custom[t["name"]] = t
            self.names.append(t["name"]); self.app_of.append(ai); self.titles.append(t.get("title", ""))
            self.descs.append(t["desc"][:240]); self.cls.append(t["cls"]); self.risky.append(int(t["risky"]))
            docs.append(tool_doc(self.apps[ai]["name"], t["name"], t.get("title", ""), t["desc"], [p["name"] for p in t["params"]]))
        if embed:
            e = models.get()["embed"].encode(docs, normalize_embeddings=True)
            self.emb_q = np.vstack([self.emb_q, np.round(e * 127).astype(np.int8)])
            for i, a in enumerate(self.apps):  # refresh embeddings of apps that only exist as custom apps
                if not self.app_emb[i].any():
                    self.app_emb[i] = models.get()["embed"].encode([f"{a['name']}: {a['desc']}"], normalize_embeddings=True)[0]

    # ------------------------------------------------------------------ BM25 over tool text (sparse, built offline)
    def _build_bm25(self):
        self.bm = sp.load_npz(FULL / "bm25.npz").tocsc()
        self.bm_vocab = json.loads(gzip.open(FULL / "bm25_vocab.json.gz", "rt").read())
        if self.bm.shape[0] < self.n:            # custom tools appended after the offline build: score them on the fly
            docs = []
            for i in range(self.bm.shape[0], self.n):
                a = self.apps[self.app_of[i]]
                docs.append(tok(f"{a['name']} {a['slug']} {' '.join(self.names[i].split('_')[1:])} {self.titles[i]} {self.descs[i]}"))
            rows, cols, vals = [], [], []
            for r, d in enumerate(docs):
                for w in set(d):
                    if w in self.bm_vocab:
                        rows.append(r); cols.append(self.bm_vocab[w]); vals.append(2.0)
            extra = sp.csc_matrix((vals, (rows, cols)), shape=(len(docs), self.bm.shape[1]), dtype=np.float32)
            self.bm = sp.vstack([self.bm, extra]).tocsc()

    def bm25(self, query, pool=None):
        ids = [self.bm_vocab[w] for w in set(tok(query)) if w in self.bm_vocab]
        if not ids:
            return np.zeros(self.n if pool is None else len(pool), np.float32)
        return np.asarray(self.bm[:, ids].sum(axis=1)).ravel()

    def dense(self, qv, chunk=16384):
        """cosine of every tool with the query; the int8 matrix is converted chunk by chunk (keeps RAM low)."""
        out = np.empty(self.n, np.float32)
        for i in range(0, self.n, chunk):
            out[i:i + chunk] = (self.emb_q[i:i + chunk].astype(np.float32) @ qv) / 127.0
        return out

    # ------------------------------------------------------------------ retrieval
    def emb_rows(self, idx):
        return self.emb_q[np.asarray(idx)].astype(np.float32) / 127.0

    def set_excluded(self, slugs):
        """Apps kept out of the default (unrestricted) shortlist: variants/bundles that duplicate their base apps."""
        self.excluded = np.array([a["slug"] in slugs for a in self.apps])

    def search(self, query, apps=None, k=16, qv=None):
        """apps: set of app slugs the user named (hard restriction) or None. Returns list of tool indices."""
        if qv is None:
            qv = models.get()["embed"].encode([models.BGE_QUERY + query], normalize_embeddings=True)[0]
        dense_all = self.dense(qv)
        if apps:
            ai = [self.app_idx[a] for a in apps if a in self.app_idx]
            pool = np.concatenate([self.app_tools[i] for i in ai if i in self.app_tools]) if ai else np.arange(self.n)
        else:
            # stage 1: app shortlist = best tool similarity per app + app description similarity
            best = np.full(len(self.apps), -1.0, np.float32)
            np.maximum.at(best, self.app_of_arr, dense_all)
            asc = best + 0.5 * (self.app_emb @ qv)
            if getattr(self, "excluded", None) is not None and len(self.excluded) == len(asc):
                asc = np.where(self.excluded, -9.0, asc)
            top_apps = np.argsort(-asc)[:APP_SHORTLIST]
            pool = np.concatenate([self.app_tools[i] for i in top_apps if i in self.app_tools])
        bm = self.bm25(query)[pool]
        dense = dense_all[pool]
        rd = np.empty(len(pool), np.int32); rd[np.argsort(-dense)] = np.arange(len(pool))
        rb = np.empty(len(pool), np.int32); rb[np.argsort(-bm)] = np.arange(len(pool))
        fused = 1 / (60 + rd) + 1 / (60 + rb)
        return [int(pool[j]) for j in np.argsort(-fused)[:k]]
