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



# Nested properties of object parameters, used by the chat UI to accept plain text and to show subfields.
# Built from the same raw dump as the shards; keyed by tool slug then parameter name.
TYPE = {"string": "str", "integer": "int", "number": "num", "boolean": "bool", "array": "list", "object": "dict"}
MAX_PROPS = 24


def _ty(v):
    ty = v.get("type") if isinstance(v, dict) else None
    if isinstance(ty, list):
        ty = next((x for x in ty if x != "null"), "string")
    return TYPE.get(ty, "str") if ty else "str"


def object_props_of(v):
    """One level of object properties (name, type, required, desc, plus enum/default/fmt when present)."""
    if not isinstance(v, dict) or not v.get("properties"):
        return None
    req = set(v.get("required") or [])
    rows = []
    for k, pv in v["properties"].items():
        if not isinstance(pv, dict):
            continue
        d = re.sub(r"\s+", " ", (pv.get("description") or pv.get("title") or k)).strip()[:160]
        row = {"name": k, "type": _ty(pv), "required": k in req, "desc": d}
        en = pv.get("enum") or ([pv["const"]] if "const" in pv else None)
        if en and all(isinstance(x, (str, int, float, bool)) for x in en):
            row["enum"] = en[:40]
        if scalar(pv.get("default")) is not None:
            row["default"] = pv["default"]
        if pv.get("format"):
            row["fmt"] = pv["format"]
        it = pv.get("items")
        if row["type"] == "list" and isinstance(it, dict):
            row["item"] = {"t": it.get("type") if isinstance(it.get("type"), str) else "string"}
        rows.append(row)
    rows.sort(key=lambda r: (not r["required"]))
    return rows[:MAX_PROPS] or None


def write_object_props(raw=RAW, dest=None):
    dest = Path(dest) if dest else HERE / "data" / "full" / "object_props.json.gz"
    out = {}
    for line in gzip.open(Path(raw) / "tools_raw.jsonl.gz", "rt"):
        try:
            d = json.loads(line)
        except Exception:
            break
        props = (d.get("inp") or {}).get("properties") or {}
        rec = {}
        for k, v in props.items():
            rows = object_props_of(v) if isinstance(v, dict) else None
            if rows:
                rec[k] = rows
        if rec:
            out[d["slug"]] = rec
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print("object_props", len(out), "tools", dest)
    return dest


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


    write_object_props()


if __name__ == "__main__":
    main()
