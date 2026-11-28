"""OFFLINE build of the full Composio catalog for the app (run on a dev machine; the app only reads data/full/).

Input : tools_raw.jsonl.gz  (GET https://backend.composio.dev/api/v3/tools, all pages)  +  toolkits_raw.json
        (GET /api/v3/toolkits). See fetch_composio.py (needs COMPOSIO_API_KEY in the environment, never stored).
Output: data/full/apps.json            one row per toolkit: slug, name, aliases (from metadata), description, category
        data/full/tools_meta.json.gz   columnar: name, app index, title, desc, action class, risky, kind
        data/full/shards/<app>.json.gz full tool entries (parameters with descriptions) loaded lazily per app
        data/full/tool_emb.npy         int8-quantised bge-small embeddings of every tool document (one row per tool)
        data/full/verbs.json           leading-verb -> action class, derived from the catalog's own tool tags
"""
import gzip, json, re, sys, collections, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "full"
RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/composio-full")
TYPE = {"string": "str", "integer": "int", "number": "num", "boolean": "bool", "array": "list", "object": "dict"}
MAX_PARAMS = 16


def params_of(inp):
    inp = inp or {}
    props = inp.get("properties") or {}
    req = set(inp.get("required") or [])
    rows = []
    for k, v in props.items():
        if not isinstance(v, dict):
            continue
        ty = v.get("type")
        if isinstance(ty, list):
            ty = next((x for x in ty if x != "null"), "string")
        d = re.sub(r"\s+", " ", (v.get("description") or v.get("title") or k)).strip()[:200]
        rows.append({"name": k, "type": TYPE.get(ty, "str"), "required": k in req, "desc": d})
    rows.sort(key=lambda r: (not r["required"]))
    return rows[:max(MAX_PARAMS, sum(r["required"] for r in rows))]


def lead_verb(slug, toolkit):
    pre = toolkit.upper() + "_"
    rest = slug[len(pre):] if slug.startswith(pre) else slug.split("_", 1)[-1]
    return rest.lower().split("_")[0], rest


def build_bm25(apps, meta, k1=1.5, b=0.75):
    """BM25 weights as a sparse CSC matrix (docs x terms) over app name + tool name + title + description."""
    import scipy.sparse as sp
    tk = lambda x: re.findall(r"[a-z0-9]+", x.lower())
    vocab, rows, cols, vals, docs = {}, [], [], [], []
    for i in range(len(meta["name"])):
        a = apps[meta["app"][i]]
        docs.append(tk(f"{a['name']} {a['slug']} {' '.join(meta['name'][i].split('_')[1:])} {meta['title'][i]} {meta['desc'][i]}"))
    n = len(docs)
    dl = np.array([len(d) for d in docs], np.float32)
    avg = dl.mean()
    df = collections.Counter()
    for i, d in enumerate(docs):
        tf = collections.Counter(d)
        for w, c in tf.items():
            j = vocab.setdefault(w, len(vocab))
            df[j] += 1
            rows.append(i); cols.append(j)
            vals.append(c * (k1 + 1) / (c + k1 * (1 - b + b * dl[i] / avg)))
    idf = np.zeros(len(vocab), np.float32)
    for j, c in df.items():
        idf[j] = np.log(1 + (n - c + 0.5) / (c + 0.5))
    M = sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(n, len(vocab)))
    M = M.multiply(idf[None, :]).tocsc()          # idf folded in
    sp.save_npz(OUT / "bm25.npz", M.astype(np.float32), compressed=True)
    with gzip.open(OUT / "bm25_vocab.json.gz", "wt") as f:
        json.dump(vocab, f, separators=(",", ":"))
    print("bm25", M.shape, M.nnz)


def build_vocab(meta):
    """Word lists for the autocorrector (so the app does not have to scan 112k descriptions at start-up):
    names25 = words in >= 25 tool names (typo correction targets), names2 / desc30 = protected words."""
    nm, ds = collections.Counter(), collections.Counter()
    for n in meta["name"]:
        nm.update(set(re.findall(r"[a-z]{3,}", n.lower())))
    for d in meta["desc"]:
        ds.update(set(re.findall(r"[a-z]{3,}", d.lower())))
    out = {"names25": sorted(w for w, c in nm.items() if c >= 25), "names2": sorted(w for w, c in nm.items() if c >= 2),
           "desc30": sorted(w for w, c in ds.items() if c >= 30)}
    with gzip.open(OUT / "vocab.json.gz", "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print("vocab", {k: len(v) for k, v in out.items()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shards").mkdir(exist_ok=True)
    kits = {k["slug"]: k for k in json.load(open(RAW / "toolkits_raw.json"))}
    raws = []
    for line in gzip.open(RAW / "tools_raw.jsonl.gz", "rt"):
        try:
            d = json.loads(line)
        except Exception:
            break
        if d.get("dep") or d["toolkit"] not in kits:
            continue
        raws.append(d)
    raws.sort(key=lambda d: (d["toolkit"], d["slug"]))
    raws = [d for i, d in enumerate(raws) if i == 0 or d["slug"] != raws[i - 1]["slug"]]   # de-duplicate
    # ---- derive verb -> action class from the catalogue's own tags (createHint/updateHint/readOnlyHint/destructiveHint)
    votes = collections.defaultdict(collections.Counter)
    seeds = json.load(open(HERE / "data" / "verb_seeds.json"))
    seed_cls = {w: c for c, ws in seeds.items() for w in ws}

    def tag_class(tags):
        # NB destructiveHint is the MCP default for every non-read-only tool, so it is NOT used as a "delete" signal
        t = set(tags or [])
        if "createHint" in t:
            return "create"
        if "updateHint" in t:
            return "update"
        if "readOnlyHint" in t:
            return "read"
        return None
    for d in raws:
        c = tag_class(d["tags"])
        if c:
            votes[lead_verb(d["slug"], d["toolkit"])[0]][c] += 1
    verbs = {}
    for v, cnt in votes.items():
        n = sum(cnt.values())
        c, k = cnt.most_common(1)[0]
        if n >= 5 and k / n >= 0.8 and v.isalpha():
            verbs[v] = c
    json.dump(verbs, open(OUT / "verbs.json", "w"), sort_keys=True)
    print("verbs", len(verbs))
    # ---- apps
    apps, app_idx = [], {}
    meta = {"name": [], "app": [], "title": [], "desc": [], "cls": [], "risky": []}
    shard, cur = [], None

    def flush():
        if cur is not None:
            with gzip.open(OUT / "shards" / f"{cur}.json.gz", "wt") as f:
                json.dump(shard, f, separators=(",", ":"))

    for d in raws:
        tk = d["toolkit"]
        if tk != cur:
            flush()
            shard, cur = [], tk
            k = kits[tk]
            app_idx[tk] = len(apps)
            url = re.sub(r"^https?://(www\.)?", "", (k["meta"].get("app_url") or "")).split("/")[0].split(".")[0]
            apps.append({"slug": tk, "name": k["name"], "url": url, "desc": (k["meta"].get("description") or "")[:200],
                         "cat": ((k["meta"].get("categories") or [{}])[0].get("name") or "other")})
        v, rest = lead_verb(d["slug"], tk)
        toks = rest.lower().split("_")
        cls = seed_cls.get(v) or verbs.get(v)
        if not cls:   # prefix mismatch / noun first ("365_DELETE_X"): look at the next tokens for a known verb
            cls = next((seed_cls[t] for t in toks[1:4] if t in seed_cls), None) or tag_class(d["tags"]) or "other"
        v = next((t for t in toks[:4] if seed_cls.get(t) == cls), v)
        risky = cls == "delete" or v in ("send", "post", "publish", "share", "reply", "forward", "pay", "transfer", "charge", "refund")
        desc = re.sub(r"\s+", " ", d["description"] or d["human"] or "").strip()[:400]
        title = re.sub(r"\s+", " ", d["name"] or "").strip()
        meta["name"].append(d["slug"]); meta["app"].append(app_idx[tk]); meta["title"].append(title)
        meta["desc"].append(desc[:240]); meta["cls"].append(cls); meta["risky"].append(int(risky))
        shard.append({"name": d["slug"], "app": tk, "category": apps[-1]["cat"], "desc": desc, "title": title,
                      "params": params_of(d["inp"]), "returns": [], "risky": bool(risky), "cls": cls})
    flush()
    json.dump(apps, open(OUT / "apps.json", "w"), separators=(",", ":"))
    build_bm25(apps, meta)
    build_vocab(meta)
    with gzip.open(OUT / "tools_meta.json.gz", "wt") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("apps", len(apps), "tools", len(meta["name"]), collections.Counter(meta["cls"]))


if __name__ == "__main__":
    main()
