"""OFFLINE: add the schema details the step-card UI needs (enum, default, example, min/max, format, array item type,
file-upload flag, example found in the description) to each parameter of data/full/shards/*.json.gz.
Only parameters are patched; tool order, embeddings and BM25 are untouched.
Usage: python enrich_shards.py [raw_dir]   (raw_dir has tools_raw.jsonl.gz, see tools/fetch_composio_tools.py)"""
import collections, gzip, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SH = HERE / "data" / "full" / "shards"
RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/composio-full")
EG = re.compile(r"(?:e\.g\.?,?|for example,?|such as|like|example:?|ex:)\s*[\[(]?\s*(?:['\"“‘`]([^'\"”’`]{1,80})['\"”’`]|([A-Za-z0-9][\w.\-:/]{1,60}))", re.I)


KEYS = ('enum', 'default', 'example', 'min', 'max', 'minlen', 'maxlen', 'fmt', 'upl', 'title', 'item', 'dex')


def scalar(x):
    return x if isinstance(x, (str, int, float, bool)) and not isinstance(x, bool) or isinstance(x, bool) else None


def extra(v, key=''):
    if not isinstance(v, dict):
        return {}
    e = {}
    ty = v.get("type")
    if isinstance(ty, list):
        ty = next((x for x in ty if x != "null"), "string")
    en = v.get("enum") or ([v["const"]] if "const" in v else None)
    if en and all(isinstance(x, (str, int, float, bool)) for x in en):
        e["enum"] = en[:60]
    if scalar(v.get("default")) is not None:
        e["default"] = v["default"]
    ex = v.get("example")
    if ex is None and isinstance(v.get("examples"), list) and v["examples"]:
        ex = v["examples"][0]
    if scalar(ex) is not None and not isinstance(ex, bool):
        e["example"] = ex
    for a, b in (("minimum", "min"), ("maximum", "max"), ("minLength", "minlen"), ("maxLength", "maxlen")):
        if isinstance(v.get(a), (int, float)):
            e[b] = v[a]
    if v.get("format"):
        e["fmt"] = v["format"]
    if v.get("file_uploadable") or v.get("contentEncoding") or v.get("contentMediaType"):
        e["upl"] = True
    if v.get("title") and re.sub(r"[^a-z0-9]", "", v["title"].lower()) != re.sub(r"[^a-z0-9]", "", key.lower()):
        e["title"] = str(v["title"])[:60]
    it = v.get("items")
    if ty == "array" and isinstance(it, dict):
        r = {"t": it.get("type") if isinstance(it.get("type"), str) else "string"}
        if it.get("enum"):
            r["enum"] = it["enum"][:40]
        if r["t"] == "object":
            props, req = it.get("properties") or {}, it.get("required") or []
            pr = props.get(req[0]) if len(req) == 1 else None
            if isinstance(pr, dict) and pr.get("type") == "string":
                r["tp"] = req[0]
        e["item"] = r
    if ty == "object" and v.get("properties"):
        e["upl"] = e.get("upl") or ({"name", "mimetype"} <= set(v["properties"]) or "s3key" in v["properties"])
    m = EG.search(v.get("description") or "")
    if m and "example" not in e:
        e["dex"] = (m.group(1) or m.group(2)).strip()
    return {k: x for k, x in e.items() if x not in (None, "", False)}


def main():
    by = collections.defaultdict(dict)
    for line in gzip.open(RAW / "tools_raw.jsonl.gz", "rt"):
        try:
            d = json.loads(line)
        except Exception:
            break
        props = (d.get("inp") or {}).get("properties") or {}
        by[d["toolkit"]][d["slug"]] = {k: extra(v, k) for k, v in props.items() if isinstance(v, dict)}
    n = 0
    for p in SH.glob("*.json.gz"):
        rows = json.loads(gzip.open(p, "rt").read())
        src = by.get(p.name[:-8], {})
        for r in rows:
            ex = src.get(r["name"], {})
            for q in r["params"]:
                for k in KEYS:
                    q.pop(k, None)
                q.update(ex.get(q["name"], {}))
                n += 1
        with gzip.open(p, "wt") as f:
            json.dump(rows, f, separators=(",", ":"))
    print("patched params", n)


if __name__ == "__main__":
    main()
