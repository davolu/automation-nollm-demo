"""Step-card logic (no Streamlit import): turns a tool's JSON input schema into form fields, prefills them, type-checks
them, suggests bindings to earlier steps' outputs and finds list/search tools that can populate ID pickers.

Everything is derived from the catalogue (parameter schema + descriptions + tool names); nothing is specific to one app,
tool or sentence. DRY RUN: the "list tool calls" here only produce deterministic fake options.
"""
from __future__ import annotations

import gzip, hashlib, json, re
from pathlib import Path

import numpy as np

import models

DATA = Path(__file__).resolve().parent / "data"
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(?:\.[\w-]+)+$")
URL_RE = re.compile(r"https?://\S+")
HTTP_RE = re.compile(r"^https?://\S+$", re.I)
QUOTE_RE = re.compile(r"(['\"“‘])(.+?)(['\"”’])")
BIND_RE = re.compile(r"^\{\{(\w+)\.(\w+)\}\}$")
MEDIA_WORDS = {"image", "img", "photo", "picture", "pic", "video", "audio", "media", "file", "attachment", "document",
               "pdf", "thumbnail", "cover", "logo", "avatar", "icon", "banner", "screenshot", "recording", "voice", "sound"}
URLISH = {"url", "link", "uri", "href", "src"}
BINARYISH = {"base64", "binary", "bytes", "blob", "data", "content"}
TEXT_WORDS = {"prompt", "text", "body", "message", "caption", "content", "description", "comment", "note", "notes",
              "markdown", "html", "summary", "query", "title", "subject", "status", "bio", "reply"}
LONG_TEXT = {"prompt", "text", "body", "message", "caption", "content", "description", "comment", "note", "notes",
             "markdown", "html", "summary", "bio", "reply"}
GENERIC = {"api", "info", "information", "details", "detail", "data", "all", "list", "page", "by", "the", "a", "an", "of",
           "for", "to", "in", "with", "and", "or", "from", "on", "new", "existing", "current", "my", "ig"}
LIST_VERBS = {"list", "get", "search", "find", "fetch", "retrieve", "all", "query", "lookup"}
OUT_FIELDS = {"url": "link to the item", "id": "identifier", "name": "name / title", "content": "text content"}
ANCHORS = ["prompt text describing what to generate", "message body text content to send or post",
           "caption or description text", "search query text"]
# fields whose own description says they are conditional ("Required when ...") are not required up-front
COND_RE = re.compile(r"\b(required when|only when|if [\w'\"= ]{1,40} is set|when [\w'\"= ]{1,40} is)\b", re.I)
ANYOF_RE = re.compile(r"at least one of:?\s*([\w\s,`'\"]+?)\s*(?:must|is required|should)\b", re.I)

_seeds = {}


def verb_set():
    if not _seeds:
        s = json.loads((DATA / "verb_seeds.json").read_text())
        _seeds["v"] = {w for ws in s.values() for w in ws}
    return _seeds["v"]


def toks(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(s))
    return [t for t in re.findall(r"[a-z0-9]+", s.lower())]


def sing(w):
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ses") or w.endswith("xes"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def humanize(name):
    return " ".join(toks(name)).capitalize()


def entity_tokens(tool, app_words=()):
    """Nouns a tool is about / produces: the slug after its leading verb(s), minus generic words."""
    t = toks(tool["name"].split("_", 1)[-1])
    vs = verb_set()
    while t and (t[0] in vs or t[0] in LIST_VERBS):
        t = t[1:]
    return {sing(w) for w in t if w not in GENERIC and w not in app_words and not w.isdigit()}


def object_head(tool):
    """Head noun of the object a tool acts on (last meaningful token of the slug after the verb)."""
    t = toks(tool["name"].split("_", 1)[-1])
    vs = verb_set()
    while t and (t[0] in vs or t[0] in LIST_VERBS):
        t = t[1:]
    t = [w for w in t if w not in GENERIC and not w.isdigit()]
    return sing(t[-1]) if t else ""


# ------------------------------------------------------------------------------------------------ field kinds

_OBJECT_PROPS = None
TEXT_PROP_WORDS = {"name", "title", "subject", "summary", "headline", "notes", "note", "text", "body", "message",
                   "content", "description", "desc", "details", "caption", "comment", "comments"}


def load_object_props():
    """Nested properties of object-type parameters, from the catalogue (any app). Loaded once."""
    global _OBJECT_PROPS
    if _OBJECT_PROPS is None:
        path = DATA / "full" / "object_props.json.gz"
        _OBJECT_PROPS = json.loads(gzip.open(path, "rt").read()) if path.exists() else {}
    return _OBJECT_PROPS


def props_of(tool, param=None):
    """Sub-properties of an object parameter. `param` is a param/field dict or a parameter name."""
    if isinstance(param, dict) and param.get("props"):
        return param["props"]
    name = param if isinstance(param, str) else (param or {}).get("name")
    if not tool or not name:
        return []
    tool_name = tool if isinstance(tool, str) else tool.get("name")
    rows = (load_object_props().get(tool_name) or {}).get(name) or []
    if isinstance(param, dict):
        param["props"] = rows
    return rows


def best_text_prop(props):
    """The string sub-property a plain-language answer should fill: prefer required name/title, then notes/text/body."""
    if not props:
        return None
    title = {"name", "title", "subject", "summary", "headline"}
    notes = {"notes", "note", "text", "body", "message", "content", "description", "desc", "details", "caption", "comment"}
    def score(p):
        if p.get("type") != "str" or id_only(p):
            return -1
        nt = set(toks(p["name"]))
        sc = 0
        if p.get("required"):
            sc += 10
        if nt & title:
            sc += 6
        if nt & notes:
            sc += 4
        if nt & TEXT_PROP_WORDS:
            sc += 1
        return sc
    best = max(props, key=score)
    return best["name"] if score(best) > 0 else None


_IDISH_DESC = re.compile(
    r"\b(gid|uuid|urn)\b|\b(identifier|id) of\b|must be a numeric|long numeric string|record id|resource id",
    re.I)


def looks_like_id_prop(p):
    """Optional sub-property that is clearly an opaque identifier (from its name or description), not a value the user types."""
    if id_only(p):
        return True
    d = (p.get("desc") or "")[:160]
    return bool(_IDISH_DESC.search(d))


def important_props(props):
    """Required sub-properties plus a few useful optional ones (text, dates, enums, bools) — not ids or nested objects."""
    if not props:
        return []
    req, opt = [], []
    have_plain_notes = any(p["name"] in ("notes", "text", "body", "description") for p in props)
    for p in props:
        if p.get("type") == "dict":
            continue
        if not p.get("required") and looks_like_id_prop(p):
            continue
        if have_plain_notes and p["name"].startswith("html_"):
            continue
        if not p.get("required") and re.search(r"\bdeprecated\b", p.get("desc") or "", re.I):
            continue
        nt = set(toks(p["name"]))
        k = kind_of(p)
        useful = k in ("text", "textarea", "datetime", "bool", "select", "email", "int", "num") or bool(nt & TEXT_PROP_WORDS) or bool(nt & {"due", "start", "end"})
        if p.get("required") or useful:
            (req if p.get("required") else opt).append(p)
    def rank(p):
        k, nt = kind_of(p), set(toks(p["name"]))
        if k == "textarea" or nt & {"notes", "note", "description", "details", "body", "text", "content", "message"}:
            return 0
        if k == "datetime" or nt & {"due", "start", "end"}:
            return 1
        if k == "email" or nt & {"assignee", "assignees", "recipient"}:
            return 2
        if k == "select":
            return 3
        if k in ("int", "num"):
            return 4
        if k == "bool":
            return 6
        return 5
    opt.sort(key=lambda p: (rank(p), p["name"]))
    return req + opt[:5]

def kind_of(p):
    t, nt = p["type"], set(toks(p["name"]))
    d = (p.get("desc") or "").lower()
    if p.get("upl") or p.get("fmt") in ("binary", "byte", "base64"):
        return "file"
    if t == "bool":
        return "bool"
    if t == "int":
        return "int"
    if t == "num":
        return "num"
    if t == "dict":
        return "json"
    if t == "list":
        it = p.get("item") or {}
        if it.get("enum"):
            return "multiselect"
        if it.get("t") in ("integer", "number"):
            return "array_num"
        if it.get("t") == "object" and not it.get("tp"):
            return "json"
        return "array"
    if p.get("enum"):
        return "select"
    media = nt & MEDIA_WORDS
    if media and (nt & URLISH or p.get("fmt") in ("uri", "url")):
        return "media_url"
    if media and (nt & BINARYISH) and not (nt & TEXT_WORDS - {"content"}) and re.search(r"binary|base64|bytes|raw|upload", d):
        return "file"
    if len(nt) == 1 and nt <= MEDIA_WORDS:
        if re.search(r"binary|base64|bytes|upload|file content", d):
            return "file"
        if re.search(r"\burl\b|\blink\b|https?", d):
            return "media_url"
    if p.get("fmt") in ("date-time", "date", "time") or (re.search(r"(^|_)(date|datetime|time|when|deadline|due)(_|$)|_at$", p["name"], re.I)
                                                          and t == "str"):
        return "datetime"
    if nt and (list(toks(p["name"]))[-1] in ("id", "ids", "uuid") or p["name"] == "id" or p["name"].endswith("Id")):
        return "id"
    if p.get("fmt") == "email" or nt & {"email", "emails"} or (nt & {"to", "recipient", "recipients", "cc", "bcc"} and "email" in d):
        return "email"
    if nt & LONG_TEXT or (p.get("maxlen") or 0) > 300:
        return "textarea"
    return "text"


def build_fields(tool, agent=None):
    out = []
    anyof = anyof_groups(tool)
    ingroup = {n for g in anyof for n in g}
    for p in tool["params"]:
        k = kind_of(p)
        desc = p.get("desc", "")
        f = {"name": p["name"], "label": p.get("title") or humanize(p["name"]), "type": p["type"], "kind": k,
             "required": bool(p["required"]) and not COND_RE.search(desc), "desc": desc, "enum": p.get("enum"),
             "default": p.get("default"), "example": p.get("example"), "dex": p.get("dex"), "min": p.get("min"),
             "max": p.get("max"), "maxlen": p.get("maxlen"), "fmt": p.get("fmt"), "item": p.get("item"),
             "anyof": p["name"] in ingroup, "props": p.get("props") or props_of(tool, p)}
        if k in ("text", "textarea", "email") and agent is not None:
            lt = list_tool_for(agent, tool, p)
            if lt:                                   # description names a list tool / name matches an entity -> picker
                f["kind"], f["list_tool"] = "id", lt
        elif k == "id" and agent is not None:
            f["list_tool"] = list_tool_for(agent, tool, p)
        out.append(f)
    # a tool's own description mentions the list tool for a param ("model ID from X_LIST_MODELS")
    return out


def anyof_groups(tool):
    names = {p["name"] for p in tool["params"]}
    groups = []
    for p in tool["params"]:
        m = ANYOF_RE.search(p.get("desc") or "")
        if m:
            g = [x for x in re.findall(r"[a-z][a-z0-9_]*", m.group(1).lower()) if x in names]
            if len(g) >= 2 and g not in groups:
                groups.append(g)
    return groups


# ------------------------------------------------------------------------------------------------ list tools (ID pickers)
def list_tool_for(agent, tool, p):
    """A tool of the same app that lists/searches the entity this parameter identifies, or None. Generic: (1) the
    parameter description names such a tool, or (2) a read tool whose object head noun equals the id's head noun."""
    cache = agent.__dict__.setdefault("_list_cache", {})
    key = (tool["name"], p["name"])
    if key in cache:
        return cache[key]
    cat = agent.catalog
    ai = cat.app_idx.get(tool["app"])
    res = None
    if ai is not None and ai in cat.app_tools:
        names = [cat.names[i] for i in cat.app_tools[ai]]
        mention = [n for n in re.findall(r"[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+", p.get("desc") or "") if n in names and n != tool["name"]]
        if mention:
            res = mention[0]
        else:
            nt = toks(p["name"])
            stem = [w for w in nt if w not in ("id", "ids", "uuid", "key")]
            if p["name"].lower() == "id" or not stem:
                head = object_head(tool)
            else:
                head = sing(stem[-1])
            is_id = nt and (nt[-1] in ("id", "ids", "uuid") or p["name"].endswith("Id"))
            if head and is_id:
                best = None
                for i in cat.app_tools[ai]:
                    n = cat.names[i]
                    if n == tool["name"] or cat.cls[i] != "read":
                        continue
                    t = toks(n.split("_", 1)[-1])
                    if not t or t[0] not in LIST_VERBS or object_head({"name": n}) != head:
                        continue
                    # prefer list-style verbs, then shorter names (fewer qualifiers)
                    score = (t[0] not in ("list", "search", "get"), len(t))
                    if best is None or score < best[0]:
                        best = (score, n)
                res = best[1] if best else None
    cache[key] = res
    return res


def sim_list(tool_name, param_name, n=3):
    """DRY RUN: what a call to the list tool would plausibly return (deterministic fake rows)."""
    head = (toks(param_name) or ["item"])
    head = [w for w in head if w not in ("id", "ids")] or ["item"]
    label = " ".join(head).title()
    rows = []
    for i in range(n):
        h = hashlib.sha1(f"{tool_name}|{param_name}|{i}".encode()).hexdigest()
        rows.append({"id": f"{head[-1][:3]}_{h[:8]}", "name": f"{label} {i + 1}"})
    return rows


# ------------------------------------------------------------------------------------------------ validation
def _num(v):
    try:
        if isinstance(v, bool):
            return None
        return float(str(v).strip().replace(",", ""))
    except Exception:
        return None


ID_DESC_RE = re.compile(r"^\W*(?:the\s+)?(?:unique\s+|numeric\s+|internal\s+)?(?:id|identifier|uuid)\b|\b(?:id|identifier|uuid) of the\b", re.I)
NAME_OK_RE = re.compile(r"\b(?:or|and/or)\s+(?:the\s+)?(?:display\s+)?name\b|\bname\s+or\b|\bor\s+(?:a\s+)?(?:title|handle|slug|username)\b", re.I)


def id_only(p):
    """A parameter that takes an opaque identifier and nothing else (by its schema): an id-kind name (folder_id, idList, ids) or a
    description that says it is an id, unless the description also accepts a name ("ID or name of the channel")."""
    if not p or p.get("type") not in ("str", "list"):
        return False
    nt = toks(p["name"])
    d = p.get("desc") or ""
    if NAME_OK_RE.search(d[:200]):
        return False
    return bool(nt) and (nt[-1] in ("id", "ids", "uuid") or nt[0] in ("id", "ids") or bool(ID_DESC_RE.search(d[:80])))


def id_like(v):
    """Looks like an identifier someone could actually pass (no spaces; digits, separators or a long opaque token), a link or a binding."""
    x = str(v).strip()
    if not x or is_bound(x) or HTTP_RE.match(x) or EMAIL_RE.match(x):
        return bool(x)
    if re.search(r"\s", x):
        return False
    return bool(re.search(r"\d", x)) or bool(re.search(r"[_\-:/.]", x)) or (len(x) >= 10 and not x.isalpha())


def junk_value(p, v):
    """A guessed value that cannot be right by the parameter's own schema: a plain name/phrase for an id-only
    parameter. Such fields are left empty (and asked) instead of filled with a bad guess."""
    if p is None or v is None or is_bound(v):
        return False
    if id_only(p):
        items = v if isinstance(v, list) else [v]
        return any(isinstance(x, str) and not id_like(x) for x in items)
    return False


def fragment_text(ft, tool):
    """Free text that is only a leftover word of the command itself ("channel" from "post to the #finance channel"): a single word that names
    one of the tool's own parameters or objects, or a generic word."""
    w = re.findall(r"[A-Za-z0-9]+", ft or "")
    if len(w) != 1:
        return False
    x = sing(w[0].lower())
    own = {sing(t) for p in tool["params"] for t in toks(p["name"])} | entity_tokens(tool)
    return x in own or x in GENERIC


def is_bound(v):
    return isinstance(v, str) and BIND_RE.match(v.strip()) is not None


def validate(f, v, agent=None):
    """-> (status, message). status: 'ok' | 'missing' | 'invalid'. Bindings ({{sN.field}}) count as filled."""
    empty = v is None or v == "" or v == [] or v == {} or (isinstance(v, str) and not v.strip())
    if empty:
        return ("missing" if f["required"] else "ok"), ("required" if f["required"] else "")
    if is_bound(v):
        return "ok", ""
    k = f["kind"]
    if k == "file":
        if isinstance(v, dict) and v.get("upload"):
            return "ok", ""
        return "invalid", "needs an uploaded file or the output of an earlier step (typed text is not a file)"
    if k == "media_url":
        if isinstance(v, dict) and v.get("upload"):
            return "ok", ""
        if isinstance(v, str) and HTTP_RE.match(v.strip()):
            return "ok", ""
        return "invalid", "must be a http(s) link, an uploaded file or the output of an earlier step"
    if k == "bool":
        return ("ok", "") if isinstance(v, bool) else ("invalid", "must be on/off")
    if k in ("int", "num"):
        x = _num(v)
        if x is None or (k == "int" and x != int(x)):
            return "invalid", "must be a whole number" if k == "int" else "must be a number"
        if f.get("min") is not None and x < f["min"]:
            return "invalid", f"must be at least {f['min']}"
        if f.get("max") is not None and x > f["max"]:
            return "invalid", f"must be at most {f['max']}"
        return "ok", ""
    if k == "select":
        return ("ok", "") if v in (f["enum"] or []) else ("invalid", "pick one of the allowed values")
    if k == "multiselect":
        allowed = (f.get("item") or {}).get("enum") or []
        return ("ok", "") if isinstance(v, list) and all(x in allowed for x in v) else ("invalid", "pick allowed values")
    if k in ("array", "array_num"):
        items = v if isinstance(v, list) else [v]
        items = [x for x in items if str(x).strip()]
        if not items:
            return ("missing" if f["required"] else "ok"), "add at least one entry"
        if k == "array_num" and any(_num(x) is None for x in items):
            return "invalid", "every entry must be a number"
        if f.get("fmt") == "email" or "email" in f["name"].lower():
            bad = [x for x in items if not EMAIL_RE.match(str(x).strip())]
            if bad:
                return "invalid", f"not an email address: {bad[0]}"
        return "ok", ""
    if k == "json":
        if isinstance(v, (dict, list)):
            return "ok", ""
        try:
            json.loads(v)
            return "ok", ""
        except Exception:
            return "invalid", "must be valid JSON"
    if k == "email":
        vals = v if isinstance(v, list) else [v]
        bad = [x for x in vals if not EMAIL_RE.match(str(x).strip())]
        return ("invalid", f"needs an email address (got “{bad[0]}”)") if bad else ("ok", "")
    if k == "datetime":
        if agent is not None:
            iso, how = agent.parse_time(str(v))
            if how == "unparsed":
                return "invalid", "couldn't read this as a date/time (try 2026-12-01 09:30)"
        return "ok", ""
    if k == "id":
        s = str(v).strip()
        return ("ok", "") if s and len(s) < 300 else ("invalid", "invalid id")
    s = str(v)
    if f.get("maxlen") and len(s) > f["maxlen"]:
        return "invalid", f"max {f['maxlen']} characters"
    if f.get("fmt") in ("uri", "url") and not HTTP_RE.match(s.strip()):
        return "invalid", "must be a http(s) link"
    return "ok", ""


def validate_step(agent, s):
    """-> {field: (status, msg)} for one step (only fields that are required, filled, or in an at-least-one group)."""
    tool = agent.index.by_name[s["tool"]]
    fields = build_fields(tool, agent)
    res = {}
    for f in fields:
        v = s["args"].get(f["name"])
        st, msg = validate(f, v, agent)
        res[f["name"]] = (st, msg)
    for g in anyof_groups(tool):
        if not any(not _empty(s["args"].get(n)) for n in g):
            for n in g:
                res[n] = ("missing", "one of " + ", ".join(g) + " is needed")
    return res


def _empty(v):
    return v is None or v == "" or v == [] or v == {} or (isinstance(v, str) and not v.strip())


def step_ready(agent, s):
    return all(st == "ok" for st, _ in validate_step(agent, s).values())


# ------------------------------------------------------------------------------------------------ prefill
def _tokenlike(x):
    x = str(x)
    if not re.match(r"^[A-Za-z][\w.\-:/]{1,60}$", x) or "@" in x or HTTP_RE.match(x):
        return False
    return sum(c.isdigit() for c in x) / len(x) < 0.4


def example_for(f):
    """Config-like example from the schema or an 'e.g. x' in the description (not emails/URLs/instance ids/sentences).
    For an id that has a list tool, only name-like examples ("stable-diffusion-v1-5") count; opaque ids ("asf2",
    "17841405...") are instance-specific, so the user picks one from the list instead."""
    for ex in (f.get("example"), f.get("dex")):
        if ex is not None and f["kind"] == "id" and f.get("list_tool"):
            sx = str(ex)
            if len(sx) < 6 or sum(ch.isalpha() for ch in sx) / len(sx) < 0.75:
                continue
        if ex is not None and f["kind"] in ("text", "id", "select") and _tokenlike(ex):
            return ex
        if ex is not None and f["kind"] in ("int", "num") and isinstance(ex, (int, float)) and not isinstance(ex, bool):
            return ex
    return None


def _anchor_scores(fields):
    M = models.get()
    if "anchors" not in _seeds:
        _seeds["anchors"] = M["embed"].encode(ANCHORS, normalize_embeddings=True)
    docs = [f"{f['label']}: {f['desc'][:120]}" for f in fields]
    if not docs:
        return []
    E = M["embed"].encode(docs, normalize_embeddings=True)
    return (E @ _seeds["anchors"].T).max(axis=1)


def free_text(text, tool, app_words):
    """The payload of a step's sentence: quoted text, else the words left after the command (verb + tool nouns + app)."""
    m = QUOTE_RE.search(text)
    if m:
        return m.group(2).strip()
    strip = set(toks(tool.get("title", ""))) | set(toks(tool["name"].split("_", 1)[-1])) | verb_set() | app_words
    strip |= {"a", "an", "the", "me", "my", "to", "on", "in", "of", "for", "about", "with", "using", "it", "them", "this",
              "that", "some", "new", "please", "i", "want", "need", "can", "you", "and", "then", "via", "at", "from"}
    words = [w for w in text.split() if not re.match(r"^[#@]\w|^https?://|^[\w.+-]+@[\w-]+\.", w)]   # channels, mentions, links, emails are not payload
    i = 0
    while i < len(words) and re.sub(r"[^a-z0-9]", "", words[i].lower()) in strip:
        i += 1
    rest = words[i:]
    # trailing "... on <app>" / "to my <app>"
    while rest and re.sub(r"[^a-z0-9]", "", rest[-1].lower()) in (app_words | {"it", "them", "this", "that"}):
        rest.pop()
        while rest and re.sub(r"[^a-z0-9]", "", rest[-1].lower()) in {"on", "in", "to", "my", "via", "using", "with", "the", "a", "an", "and", "then", "from", "at"}:
            rest.pop()
    out = " ".join(rest).strip(" ,.;:")
    return out if len(re.findall(r"[A-Za-z0-9]+", out)) >= 2 or (out and len(out) >= 4 and i > 0) else ""


def app_words_of(agent, tool):
    a = agent.catalog.apps[agent.catalog.app_idx[tool["app"]]]
    w = set(toks(a["name"])) | set(toks(a["slug"])) | {a.get("url", "")}
    for al, slug in agent.resolver.alias.items():
        if slug == tool["app"]:
            w |= set(toks(al))
    return {x for x in w if x}


# ------------------------------------------------------------------------------------------------ bindings
def outputs_of(agent, s):
    tool = agent.index.by_name[s["tool"]]
    ents = entity_tokens(tool, app_words_of(agent, tool))
    return {"entity": ents, "title": tool.get("title") or humanize(tool["name"]), "fields": list(OUT_FIELDS)}


def suggest_bindings(agent, task, j, fields, ref_present):
    """{field: ('{{sI.out}}', note)}: schema-aware links from earlier steps' outputs to this step's inputs.
    Media/file fields take an earlier step's url when the nouns match (or the sentence says "it"); id fields take an
    earlier id when the entity noun matches; a body/message field takes "the link"/"the result" when the sentence
    refers to it. At most one field per (earlier step, output): the best-fitting one."""
    s = task["steps"][j]
    out, taken = {}, set()
    free = [f for f in fields if _empty(s["args"].get(f["name"])) and f["kind"] in ("media_url", "file", "id", "textarea")
            and f["name"] not in s.get("nobind", ())]
    prevs = [(i, task["steps"][i]) for i in range(j - 1, -1, -1)
             if task["steps"][i].get("tool") and task["steps"][i]["status"] != "skipped"]
    for i, p in prevs:
        ents = outputs_of(agent, p)["entity"]
        for group, field in ((("media_url", "file"), "url"), (("id",), "id")):
            if (p["id"], field) in taken:
                continue
            best = None
            for f in free:
                if f["kind"] not in group or f["name"] in out:
                    continue
                P = {sing(w) for w in toks(f["name"]) if w not in GENERIC | {"id", "ids", "url", "link", "uri", "file", "init"}}
                Pd = {sing(w) for w in toks((f["desc"] or "")[:70]) if w in MEDIA_WORDS} if field == "url" else set()
                ov = len(ents & P) * 2 + len(ents & Pd)
                if ov == 0 and not (field == "url" and ref_present and (f["required"] or f["anyof"])):
                    continue
                sc = ov + (0.5 if f["kind"] == "media_url" else 0) + (0.3 if f["required"] or f["anyof"] else 0)
                if best is None or sc > best[0]:
                    best = (sc, f)
            if best:
                f = best[1]
                out[f["name"]] = (f"{{{{{p['id']}.{field}}}}}", f"{field} of Step {i + 1}")
                taken.add((p["id"], field))
    # nothing matched by noun but a media input is still needed (required / at-least-one group): suggest the nearest
    # earlier step's link, choosing the input that is semantically closest to what that step makes
    need = [f for f in free if f["kind"] in ("media_url", "file") and f["name"] not in out and (f["required"] or f["anyof"])]
    unsat = [f for f in need if f["required"] or not any(not _empty(s["args"].get(n)) or n in out for g in anyof_groups(
        agent.index.by_name[s["tool"]]) if f["name"] in g for n in g)]
    if unsat and prevs and not any(f["kind"] in ("media_url", "file") for f in fields if f["name"] in out):
        i, p = prevs[0]
        pt = agent.index.by_name[p["tool"]]
        if pt.get("cls") in ("create", "update", "other") and (p["id"], "url") not in taken:
            M = models.get()
            cand = [f for f in unsat if f["kind"] == "media_url"] or unsat
            docs = [f"{f['label']}: {(f['desc'] or '')[:80]}" for f in cand]
            E = M["embed"].encode(docs + [f"{pt.get('title', '')}: {pt['desc'][:100]}"], normalize_embeddings=True)
            f = cand[int(np.argmax(E[:-1] @ E[-1]))]
            out[f["name"]] = (f"{{{{{p['id']}.url}}}}", f"url of Step {i + 1} (suggested)")
            taken.add((p["id"], "url"))
    # a body/message field that the sentence points at ("email the link", "send it")
    if ref_present and not any(n for n in out):
        txt = s["text"].lower()
        field = "url" if re.search(r"\b(link|url|address)\b", txt) else "content"
        cand = [f for f in free if f["kind"] == "textarea" and f["name"] not in out]
        if cand and prevs:
            sc = _anchor_scores(cand)
            order = sorted(range(len(cand)), key=lambda q: (-cand[q]["required"], -sc[q]))
            f = cand[order[0]]
            if f["required"] or sc[order[0]] >= 0.6:
                i, p = prevs[0]
                out[f["name"]] = (f"{{{{{p['id']}.{field}}}}}", f"{field} of Step {i + 1}")
    return out


# ------------------------------------------------------------------------------------------------ prepare a task
def prepare(agent, task, only=None):
    """Fill what can be filled without asking: bindings to earlier steps, the request's free text, defaults, single
    enum options, config-like examples. Never overwrites a value that is already set. Records s['auto'][field]=why."""
    from engine import REF_RE
    for j, s in enumerate(task["steps"]):
        if not s.get("tool") or s["status"] in ("done", "skipped") or (only and s["id"] not in only):
            continue
        tool = agent.index.by_name[s["tool"]]
        fields = build_fields(tool, agent)
        names = {f["name"] for f in fields}
        auto = s.setdefault("auto", {})
        for k in [k for k in s["args"] if k not in names]:
            s["args"].pop(k, None)
            s["arg_src"].pop(k, None)
        # engine-level wiring is replaced by schema-aware binding in card mode
        for k, v in list(s["args"].items()):
            if is_bound(v) and not str(s["arg_src"].get(k, "")).startswith(("you", "bound by you")):
                del s["args"][k]
                s["arg_src"].pop(k, None)
        for k in [k for k in auto if k not in s["args"]]:
            auto.pop(k, None)
        ref = bool(REF_RE.search(s["text"]))
        used = set()
        # 1. bindings to earlier outputs
        for n, (ref_, note) in suggest_bindings(agent, task, j, fields, ref).items():
            s["args"][n] = ref_
            s["arg_src"][n] = f"auto: {note}"
            auto[n] = f"auto-linked to the {note}"
        # 2. the request's own words -> prompt/text/body/caption style field
        byname = {p["name"]: p for p in tool["params"]}
        cand = [f for f in fields if (f["kind"] in ("text", "textarea") or (f["kind"] == "array" and (f.get("item") or {}).get("tp")))
                and _empty(s["args"].get(f["name"]))]
        if not s.get("ft_done"):
            s["ft_done"] = True
            ft = free_text(s["text"], tool, app_words_of(agent, tool)) if cand else ""
            if ft and fragment_text(ft, tool):
                ft = ""
            if ft:
                sc = _anchor_scores(cand)
                order = sorted(range(len(cand)), key=lambda i: (-(cand[i]["required"]), -sc[i]))
                req = [i for i in order if cand[i]["required"]]
                have = {str(v).strip().lower() for v in s["args"].values() if isinstance(v, str)}
                pick = req[0] if req else next((i for i in order if cand[i]["kind"] == "textarea" and sc[i] >= 0.6), None)
                overlaps = any(len(v) >= 3 and v in ft.lower() for v in have)      # the sentence's words are already used by another field
                if pick is not None and junk_value(byname.get(cand[pick]["name"]), ft):
                    pick = None                       # a phrase is never an opaque id: leave it empty, it is asked instead
                if pick is not None and ft.lower() not in have and not (overlaps and not cand[pick]["required"]):
                    f = cand[pick]
                    s["args"][f["name"]] = [ft] if f["kind"] == "array" else ft
                    s["arg_src"][f["name"]] = "from your request (text)"
                    auto[f["name"]] = "taken from your request"
        # 3. defaults / single option / example for required fields
        for f in fields:
            n = f["name"]
            if not _empty(s["args"].get(n)) or f["kind"] in ("file", "media_url", "bool", "json", "multiselect"):
                continue
            if f["kind"] == "select" and f["enum"] and len(f["enum"]) == 1:
                s["args"][n], auto[n] = f["enum"][0], "auto: only option"
            elif f["required"] and f["default"] is not None:
                s["args"][n], auto[n] = f["default"], "auto: default"
            elif f["required"] and f["kind"] == "select" and f["example"] in (f["enum"] or []):
                s["args"][n], auto[n] = f["example"], "auto: example from the tool schema"
            elif f["required"]:
                ex = example_for(f)
                if ex is not None:
                    s["args"][n], auto[n] = ex, "auto: example from the tool description"
            if n in auto and n not in s["arg_src"]:
                s["arg_src"][n] = auto[n]
        # array of {text} objects: a lone string becomes a one-entry list
        for f in fields:
            v = s["args"].get(f["name"])
            if f["kind"] in ("array", "array_num") and isinstance(v, str) and v.strip():
                s["args"][f["name"]] = [v]
    refresh_deps(task)


def refresh_deps(task):
    """deps/edges follow the bindings (card mode has no engine-level question flow)."""
    for s in task["steps"]:
        deps = [d for d in (s.get("deps") or []) if d not in (s.get("_bound_deps") or [])]
        bound = []
        for v in (s.get("args") or {}).values():
            for m in re.finditer(r"\{\{(s\d+)\.\w+\}\}", json.dumps(v)):
                if m.group(1) not in bound:
                    bound.append(m.group(1))
        s["_bound_deps"] = bound
        s["deps"] = list(dict.fromkeys(deps + bound))
    task["edges"] = [(d, s["id"]) for s in task["steps"] for d in (s.get("deps") or [])]


# ------------------------------------------------------------------------------------------------ ranking helper
def rank_adjust(agent, tool_name, text, prior_entities, prior_apps=None):
    """Score delta for a candidate tool: penalise required inputs nothing can supply (binary/file or media link with no
    URL in the request or compatible earlier output; ids with no list tool/example), reward a tool that can consume
    what an earlier step produces."""
    tool = agent.index.by_name.get(tool_name)
    if not tool:
        return 0.0
    cache = agent.__dict__.setdefault("_adj_cache", {})
    key = (tool_name, text.lower(), tuple(sorted(prior_entities)), tuple(sorted(prior_apps or ())))
    if key in cache:
        return cache[key]
    delta, bonus = 0.0, 0.0
    if not tool["params"] and tool.get("cls") in ("create", "update"):
        delta -= 5.0                  # a create/update tool that declares no inputs cannot carry what the user asked for
    has_url = bool(URL_RE.search(text)) or bool(re.search(r"\b(attach|attached|uploaded|this (?:file|image|photo|video))\b", text, re.I))
    fields = build_fields(tool, agent)
    anyof = {n for g in anyof_groups(tool) for n in g}
    for f in fields:
        P = {sing(w) for w in toks(f["name"]) if w in MEDIA_WORDS | {"design", "doc", "report"}} | \
            {sing(w) for w in toks((f["desc"] or "")[:70]) if w in MEDIA_WORDS}
        consumes = bool(P & prior_entities) and f["kind"] in ("media_url", "file", "id")
        if consumes and f["kind"] == "id" and prior_apps is not None and tool["app"] not in prior_apps:
            consumes = False          # an id is only meaningful inside the app that issued it; urls/files travel between apps
        if consumes:
            bonus = 4.0
        if f["required"] and f["kind"] in ("file", "media_url") and not has_url and not consumes:
            delta -= 6.0
        elif f["required"] and f["kind"] == "id" and tool.get("cls") == "create" and example_for(f) is None and f["default"] is None and not consumes:
            delta -= 3.0 if f.get("list_tool") else 4.0     # an existing-resource id nobody supplied (a list tool at least lets the user pick)
    if re.search(r"(?<!\w)#[\w-]+", text) and not any("channel" in (p["name"] + " " + (p.get("desc") or "")[:80]).lower() for p in tool["params"]):
        delta -= 4.0                      # the request names a #channel and this tool has no input that could take it
    elif re.search(r"(?<!\w)#[\w-]+", text) and any(p["required"] and "channel" in p["name"].lower() for p in tool["params"]):
        delta += 1.5                      # ...and this tool needs exactly that input, which the request supplies
    delta = max(delta, -12.0) + bonus
    cache[key] = delta
    return delta


def tool_writes(tool):
    return tool.get("cls") != "read"


def named_params(tool, text):
    """Parameters whose name words appear in a follow-up ("change the caption to ...") -> ['caption']."""
    tt = {sing(w) for w in toks(text)}
    out = []
    for p in tool["params"]:
        pw = {sing(w) for w in toks(p["name"]) if w not in GENERIC | {"id", "ids"}}
        if pw and pw & tt:
            out.append(p["name"])
    return out


def scope_edit(tool, norm, named):
    """Follow-up values: keep only the parameters the sentence names (when it names any) and only enum-valid values."""
    by = {p["name"]: p for p in tool["params"]}
    out = {}
    for k, v in norm.items():
        if named is not None and k not in named:
            continue
        p = by.get(k)
        if p and p.get("enum"):
            m = next((e for e in p["enum"] if str(e).lower().replace("_", " ") == str(v).lower().replace("_", " ")), None)
            if m is None:
                continue
            v = m
        out[k] = v
    return out


EDIT_RE = re.compile(r"\b(?:change|set|update|make|replace|edit|use|put)\s+(?:the\s+|my\s+)?([\w\s]{2,40}?)\s+(?:to|as|with|=)\s+(.+?)\s*[.!]?$", re.I)


def direct_edit(text, tool):
    """"change the caption to 'X'" -> {caption: 'X'}: the phrase before 'to' names a parameter (word overlap with its
    name), the rest is the new value. Complements model extraction, which misses short values."""
    m = EDIT_RE.search(text.strip())
    if not m:
        return {}
    phrase = {sing(w) for w in toks(m.group(1)) if w not in GENERIC}
    val = m.group(2).strip()
    q = QUOTE_RE.fullmatch(val)
    if q:
        val = q.group(2)
    best = None
    for p in tool["params"]:
        pw = {sing(w) for w in toks(p["name"]) if w not in GENERIC | {"id", "ids"}}
        ov = len(pw & phrase)
        if ov and (best is None or ov > best[0]):
            best = (ov, p["name"])
    return {best[1]: val} if best and val else {}
