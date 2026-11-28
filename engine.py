"""Automation-only assistant built from pretrained non-LLM CPU models (dry-run only).

Stages (each timed in ms per turn):
  autocorrect  symspellpy word lookup, protected spans (names, emails, URLs, IDs, quotes, app/tool words, memory)
  turn_type    k-NN over bge-small embeddings of labelled example turns (data/turn_examples.json), masked by dialogue state
  split        candidate cut points at connectives; a cut is kept only if both sides independently retrieve a tool
               with a confident cross-encoder score (data-driven acceptance, not keyword rules alone)
  retrieve     BM25 + bge-small-en-v1.5 (reciprocal-rank fusion) over tool documents, top 12
  rerank       cross-encoder/ms-marco-MiniLM-L6-v2 over the 12 candidates
  extract      GLiNER2 (fastino/gliner2-base-v1) structured extraction with the tool's parameter names + descriptions
  normalise    Recognizers-Text / dateparser for dates, numbers; contacts + memory for people
  wire         networkx DAG: references ("it", "the link") and unfilled id/link params bind to earlier step outputs
  gate         missing required -> ask; close top-2 -> ask; any write/risky step or multi-step plan -> Approve
  execute      DRY-RUN ONLY: simulated results, nothing is ever sent to a real API
"""
from __future__ import annotations

import copy, datetime as dt, hashlib, json, os, re, time
from pathlib import Path
import threading

import numpy as np
import networkx as nx
from rank_bm25 import BM25Okapi

import models

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TZ_NAME = os.environ.get("NOLLM_TZ", "Africa/Lagos")

# ----------------------------------------------------------------------------- tunables (set on dev set, see README)
TOPK_RETRIEVE = 12
FUSE_LAMBDA = 20.0           # final score = cross-encoder logit + 20 * bge cosine (dev_retrieval.py: 24/28 vs 21/28 CE-only)
NONE_THRESHOLD = 1.5         # best fused score below this -> "no tool fits" (dev junk max 1.17)
NONE_THRESHOLD_APP = -2.0    # more lenient when the user named a connected app
SPLIT_THRESHOLD = 0.5        # each side of a cut must reach this fused score to accept the cut
RERANK_QUERY = "how do I {}?"  # ms-marco was trained on questions; phrasing commands as questions calibrates it better (dev)
TIE_MARGIN_CROSS_APP = 1.0   # top-2 from different apps closer than this -> ask which app
TIE_MARGIN_SAME_APP = 0.25   # top-2 from same app closer than this -> ask which action
EXTRACT_THRESHOLD = 0.45

READ_VERBS = {"GET", "LIST", "SEARCH", "FIND", "FETCH", "RETRIEVE", "RECENT", "DESCRIBE", "VIEW", "READ", "QUERY",
              "LOOKUP"}
APP_ALIASES = {
    "gmail": ["gmail", "g mail", "google mail"], "googlecalendar": ["google calendar", "gcal", "calendar"],
    "googledrive": ["google drive", "gdrive", "drive"], "googledocs": ["google docs", "google doc", "gdoc", "docs"],
    "googlesheets": ["google sheets", "google sheet", "sheets", "spreadsheet"], "openweather_api": ["openweather", "weather"],
    "composio_search": ["web search", "google search"], "hackernews": ["hacker news", "hackernews", "hn"],
    "outlook": ["outlook"], "slack": ["slack"], "github": ["github"], "notion": ["notion"], "trello": ["trello"],
    "asana": ["asana"], "jira": ["jira"], "zoom": ["zoom"], "dropbox": ["dropbox"], "telegram": ["telegram"],
    "discord": ["discord"], "twitter": ["twitter", "tweet", "x.com"], "linkedin": ["linkedin"], "facebook": ["facebook"],
    "instagram": ["instagram"], "youtube": ["youtube"], "reddit": ["reddit"], "stripe": ["stripe"],
    "hubspot": ["hubspot"], "airtable": ["airtable"], "calendly": ["calendly"],
}
PEOPLE_PARAM = re.compile(r"(email|recipient|^cc$|^bcc$|attendee|invitee|^to$|assignee)", re.I)
TIME_PARAM = re.compile(r"(time|date|datetime|start|end|due|post_at|_at$|when|deadline)", re.I)
TEXT_PARAM = re.compile(r"(body|text|message|content|markdown|comment|description|additional)", re.I)
REF_RE = re.compile(r"\b(it|its|them|those|these|the (?:link|url|file|doc|document|folder|page|meeting|event|result|"
                    r"results|issue|board|card|id|invoice|channel|repo|sheet|spreadsheet|post|message|email))\b", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"https?://\S+")
QUOTE_RE = re.compile(r"(['\"“‘])(.+?)(['\"”’])")

# output fields every simulated result exposes, with a short description used for embedding-based wiring
OUT_FIELDS = {
    "id": "identifier id of the created or found item (file id, document id, folder id, page id, event id)",
    "url": "link url web address to open or share the item",
    "name": "name or title of the item",
    "items": "list of results returned by a search or list",
    "content": "text content of the item",
}


def _now():
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo(TZ_NAME)).replace(tzinfo=None)
    except Exception:
        return dt.datetime.now()


def _hid(*parts, n=8):
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:n]


def tool_kind(name: str, app: str = "") -> str:
    rest = name[len(app) + 1:] if app and name.lower().startswith(app.lower() + "_") else name.split("_", 1)[-1]
    for t in rest.split("_")[:3]:
        if t in READ_VERBS or any(t.startswith(v) and t[len(v):].isdigit() for v in READ_VERBS):
            return "read"
    return "write"


# ----------------------------------------------------------------------------- catalog / retrieval
class ToolIndex:
    def __init__(self, catalog):
        self.tools = catalog
        self.by_name = {t["name"]: t for t in catalog}
        self.docs = [self.doc(t) for t in catalog]
        self.rdocs = [self.rdoc(t) for t in catalog]
        self.bm25 = BM25Okapi([self._tok(d) for d in self.docs])
        M = models.get()
        cache = DATA / f"tool_emb_{_hid(*self.docs, n=12)}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = M["embed"].encode(self.docs, normalize_embeddings=True, batch_size=64)
            np.save(cache, self.emb)

    @staticmethod
    def doc(t):
        app = t["app"].replace("_", " ")
        words = " ".join(t["name"].split("_")[1:]).lower()
        params = ", ".join(p["name"] for p in t["params"])
        return f"{app}: {words}. {t['desc']}. Parameters: {params}"

    @staticmethod
    def rdoc(t):  # shorter document for the cross-encoder (no parameter list; dev set: better ranking)
        return f"{t['app'].replace('_', ' ')}: {' '.join(t['name'].split('_')[1:]).lower()}. {t['desc']}"

    @staticmethod
    def _tok(s):
        return re.findall(r"[a-z0-9]+", s.lower())

    def search(self, query, apps=None, k=TOPK_RETRIEVE):
        M = models.get()
        idx = [i for i, t in enumerate(self.tools) if not apps or t["app"] in apps]
        if not idx:
            idx = list(range(len(self.tools)))
        qv = M["embed"].encode([models.BGE_QUERY + query], normalize_embeddings=True)[0]
        dense = self.emb[idx] @ qv
        bm = np.array(self.bm25.get_scores(self._tok(query)))[idx]
        rd = {idx[j]: r for r, j in enumerate(np.argsort(-dense))}
        rb = {idx[j]: r for r, j in enumerate(np.argsort(-bm))}
        fused = sorted(idx, key=lambda i: -(1 / (60 + rd[i]) + 1 / (60 + rb[i])))
        return fused[:k]

    def rerank(self, query, cand):
        M = models.get()
        q = RERANK_QUERY.format(query.strip(" ?.!"))
        scores = M["rerank"].predict([(q, self.rdocs[i]) for i in cand], show_progress_bar=False)
        qv = M["embed"].encode([models.BGE_QUERY + query], normalize_embeddings=True)[0]
        scores = np.asarray(scores) + FUSE_LAMBDA * (self.emb[cand] @ qv)
        order = np.argsort(-scores)
        return [(self.tools[cand[j]]["name"], float(scores[j])) for j in order]


# ----------------------------------------------------------------------------- autocorrect
class AutoCorrect:
    def __init__(self, catalog, memory):
        from symspellpy import SymSpell
        import symspellpy
        self.sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        self.sym.load_dictionary(os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt"), 0, 1)
        vocab = set()
        for t in catalog:
            vocab.update(re.findall(r"[a-z]+", (t["name"] + " " + t["desc"] + " " + t["app"]).lower()))
            for p in t["params"]:
                vocab.update(re.findall(r"[a-z]+", p["name"].lower()))
        for al in APP_ALIASES.values():
            for a in al:
                vocab.update(a.split())
        vocab.update(["cc", "bcc", "dm", "repo", "gist", "standup", "retro", "ok", "pls"])
        self.domain = vocab
        for w in vocab:
            self.sym.create_dictionary_entry(w, 10_000_000)
        self.memory = memory

    def protected_words(self):
        m = self.memory.data
        out = set(m.get("contacts", {}).keys())
        for k, v in m.get("facts", {}).items():
            out.update(re.findall(r"[a-z]+", (k + " " + str(v)).lower()))
        return out

    def correct(self, text):
        from symspellpy import Verbosity
        prot = self.protected_words()
        spans = [m.span() for r in (QUOTE_RE, EMAIL_RE, URL_RE) for m in r.finditer(text)]
        changes = []

        def fix(m):
            w = m.group(0)
            s = m.start()
            if any(a <= s < b for a, b in spans):
                return w
            lw = w.lower()
            if (len(w) < 4 or any(c.isdigit() for c in w) or (w[0].isupper() and s > 0) or w.isupper()
                    or lw in prot or lw in self.domain):
                return w
            exact = self.sym.lookup(lw, Verbosity.TOP, max_edit_distance=0)
            if exact:
                # a real but rare word next to a far more common domain word ("wether" -> "weather")
                near = [x for x in self.sym.lookup(lw, Verbosity.ALL, max_edit_distance=1)
                        if x.distance == 1 and x.term in self.domain and x.count >= 100 * exact[0].count]
                if len(w) >= 5 and exact[0].count < 1_000_000 and near:
                    changes.append((w, near[0].term))
                    return near[0].term
                return w
            sug = self.sym.lookup(lw, Verbosity.ALL, max_edit_distance=1 if len(w) <= 5 else 2, include_unknown=False)
            if not sug:
                return w
            best = sug[0].distance
            dom = [x for x in sug if x.term in self.domain and x.distance <= best + (1 if len(w) >= 6 else 0)]
            if len(w) == 4 and not dom:
                return w          # 4-letter unknowns (slang, names like "lofi") are only fixed toward domain words
            new = (dom[0] if dom else sug[0]).term
            if new in lw or (len(w) >= 8 and best >= 2 and not dom):
                return w          # deletion-only fix of a long unknown word is usually a real word we lack
            if w[0].isupper():
                new = new.capitalize()
            changes.append((w, new))
            return new

        out = re.sub(r"[A-Za-z][A-Za-z']*", fix, text)
        return out, changes


# ----------------------------------------------------------------------------- memory
class Memory:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            self.path.write_text((DATA / "memory_seed.json").read_text())
        self.data = json.loads(self.path.read_text())
        for k in ("contacts", "facts", "app_prefs"):
            self.data.setdefault(k, {})

    def save(self):
        self.path.write_text(json.dumps(self.data, indent=1))

    def remember(self, text):
        m = re.search(r"(?:remember|note|keep in mind|save|store)(?:\s+that)?\s+(.+?)\s+(?:is|are|=)\s+(.+?)[.!]?$", text, re.I)
        if not m:
            return None
        key, val = m.group(1).strip().lower(), m.group(2).strip()
        em = re.match(r"(\w+)'s (?:email|e-mail|address)", key)
        if em:
            self.data["contacts"][em.group(1).lower()] = val
            self.save()
            return f"{em.group(1).capitalize()}'s email is {val}"
        app = detect_apps(val)
        if app and re.search(r"(email|mail|chat|calendar|docs?|storage|drive|messag)", key):
            self.data["app_prefs"][key] = sorted(app)[0]
        self.data["facts"][key] = val
        self.save()
        return f"{key} is {val}"

    def substitute(self, text):
        subs = []
        for k, v in sorted(self.data["facts"].items(), key=lambda kv: -len(kv[0])):
            if not k.startswith("my "):
                continue
            pat = re.compile(r"\b" + re.escape(k) + r"(?:'s)?\b", re.I)
            if pat.search(text):
                text = pat.sub(v, text)
                subs.append((k, v))
        return text, subs

    def resolve_person(self, value):
        v = value.strip().strip(".,").lower()
        if EMAIL_RE.fullmatch(value.strip()):
            return value.strip(), True
        c = self.data["contacts"]
        if v in c:
            return c[v], True
        first = v.split()[0] if v.split() else v
        if first in c:
            return c[first], True
        return value.strip(), False


def detect_apps(text):
    low = " " + re.sub(r"[^a-z0-9. ]", " ", text.lower()) + " "
    found = set()
    for app, al in APP_ALIASES.items():
        for a in al:
            if f" {a} " in low:
                found.add(app)
    # "google calendar" also contains "calendar"; "google docs" vs "docs" etc. -> drop generic hits covered by specific
    return found


# ----------------------------------------------------------------------------- turn type
class TurnClassifier:
    def __init__(self):
        ex = json.loads((DATA / "turn_examples.json").read_text())
        self.labels, texts = [], []
        for lab, xs in ex.items():
            for x in xs:
                self.labels.append(lab)
                texts.append(x)
        self.emb = models.get()["embed"].encode(texts, normalize_embeddings=True)
        self.classes = list(ex.keys())

    def scores(self, text):
        q = models.get()["embed"].encode([text], normalize_embeddings=True)[0]
        sims = self.emb @ q
        # per-class mean of the 2 nearest examples (sum-voting over a global top-k favoured classes with many
        # short look-alike examples: "never mind" was voted "yes" in the blind test)
        sc = {}
        lab = np.array(self.labels)
        for c in self.classes:
            cs = np.sort(sims[lab == c])[::-1][:2]
            sc[c] = float(cs.mean())
        return sc

    def predict(self, text, allowed, prior=None):
        sc = self.scores(text)
        for k, v in (prior or {}).items():
            sc[k] = sc.get(k, 0) + v
        ranked = sorted(sc.items(), key=lambda kv: -kv[1])
        for lab, s in ranked:
            if lab in allowed:
                return lab, ranked
        return "new_request", ranked


# ----------------------------------------------------------------------------- agent
CONNECTIVES = [
    (re.compile(r"\s*[.;]\s+(?:and\s+)?(?:after that|afterwards|then|next|also|finally)?,?\s*", re.I), "seq"),
    (re.compile(r",?\s+(?:and\s+)?then\s+", re.I), "seq"),
    (re.compile(r",?\s+after that,?\s+", re.I), "seq"),
    (re.compile(r",\s*(?:and\s+)?also\s+", re.I), "and"),
    (re.compile(r",?\s+and\s+(?:also\s+)?", re.I), "and"),
]
COND_RE = re.compile(r"^(?:if|when|in case)\s+(.+?),\s*(?:then\s+)?(.+)$", re.I)
LOOP_RE = re.compile(r"^for (?:each|every)\s+(.+?),\s*(.+)$", re.I)


# Heavy, read-only pieces are process-wide (one load for all Streamlit sessions).
# Conversation state and Memory stay per Agent instance.
_SHARED = {}
_SHARED_LOCK = threading.Lock()


def get_shared():
    with _SHARED_LOCK:
        if "index" not in _SHARED:
            catalog = json.loads((DATA / "catalog.json").read_text())
            _SHARED["catalog"] = catalog
            _SHARED["index"] = ToolIndex(catalog)
            _SHARED["turns"] = TurnClassifier()
            _SHARED["field_emb"] = models.get()["embed"].encode(
                list(OUT_FIELDS.values()), normalize_embeddings=True
            )
        return _SHARED


def _fresh_memory_path():
    """A private tempfile seeded from memory_seed.json — never the shared memory.json."""
    import shutil, tempfile
    fd, path = tempfile.mkstemp(prefix="nollm_mem_", suffix=".json")
    os.close(fd)
    shutil.copy(DATA / "memory_seed.json", path)
    return path


class Agent:
    def __init__(self, memory_path=None):
        shared = get_shared()
        self.catalog = shared["catalog"]
        self.index = shared["index"]
        self.turns = shared["turns"]
        self.field_emb = shared["field_emb"]
        # Per-session memory only. Do not default to a shared file (that would leak facts across visitors).
        self.memory = Memory(memory_path or os.environ.get("NOLLM_MEMORY") or _fresh_memory_path())
        self.ac = AutoCorrect(self.catalog, self.memory)
        self.tasks = []           # list of task dicts; last one is "active"
        self.history = []         # (role, text, debug)
        self._rank_cache = {}

    # ------------------------------------------------------------------ helpers
    @property
    def active(self):
        return self.tasks[-1] if self.tasks else None

    def reset(self, memory=False):
        self.tasks, self.history, self._rank_cache = [], [], {}
        if memory:
            self.memory.data = json.loads((DATA / "memory_seed.json").read_text())
            for k in ("contacts", "facts", "app_prefs"):
                self.memory.data.setdefault(k, {})
            self.memory.save()

    def rank(self, text, apps=None):
        key = (text.lower(), tuple(sorted(apps or [])))
        if key not in self._rank_cache:
            cand = self.index.search(text, apps=apps)
            self._rank_cache[key] = self.index.rerank(text, cand)
        return self._rank_cache[key]

    # ------------------------------------------------------------------ splitting
    def split(self, text, timer):
        t0 = time.perf_counter()
        protected = [m.span() for m in QUOTE_RE.finditer(text)]
        cuts = []
        for rx, typ in CONNECTIVES:
            for m in rx.finditer(text):
                if any(a <= m.start() < b for a, b in protected):
                    continue
                if any(not (m.end() <= c[0] or m.start() >= c[1]) for c in cuts):
                    continue
                cuts.append((m.start(), m.end(), typ))
        cuts.sort()
        accepted = []

        def seg_ok(s):
            s = s.strip(" ,.")
            if len(s.split()) < 2:
                return False
            inner = COND_RE.match(s) or LOOP_RE.match(s)
            body = inner.group(2) if inner else s
            r = self.rank(body, detect_apps(body) or None)
            return r and r[0][1] >= SPLIT_THRESHOLD

        start = 0
        for i, (a, b, typ) in enumerate(cuts):
            left = text[start:a]
            nxt = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
            right = text[b:nxt]
            if seg_ok(left) and seg_ok(right):
                accepted.append((a, b, typ))
                start = b
        segs, start = [], 0
        for a, b, typ in accepted:
            segs.append(text[start:a].strip(" ,."))
            start = b
        segs.append(text[start:].strip(" ,."))
        types = ["start"] + [t for _, _, t in accepted]
        out = []
        for s, typ in zip(segs, types):
            cond = loop = None
            m = COND_RE.match(s)
            if m:
                cond, s = m.group(1), m.group(2)
            m = LOOP_RE.match(s)
            if m:
                loop, s = m.group(1), m.group(2)
            out.append({"text": s, "link": typ, "cond": cond, "loop": loop})
        timer["split"] = timer.get("split", 0) + (time.perf_counter() - t0) * 1000
        return out

    # ------------------------------------------------------------------ choose tool
    def choose_tool(self, text, timer, restrict_apps=None):
        t0 = time.perf_counter()
        apps = restrict_apps or detect_apps(text) or None
        # "google calendar" mentions also hit "calendar": keep both, rank decides
        cand = self.index.search(text, apps=apps)
        timer["retrieve"] = timer.get("retrieve", 0) + (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        key = (text.lower(), tuple(sorted(apps or [])))
        ranked = self._rank_cache.get(key) or self.index.rerank(text, cand)
        self._rank_cache[key] = ranked
        timer["rerank"] = timer.get("rerank", 0) + (time.perf_counter() - t1) * 1000
        top = ranked[:5]
        res = {"ranked": top, "apps": sorted(apps or []), "tool": None, "tie": None}
        if not top or top[0][1] < (NONE_THRESHOLD_APP if apps else NONE_THRESHOLD):
            return res
        res["tool"] = top[0][0]
        if len(top) > 1:
            a0, a1 = self.index.by_name[top[0][0]]["app"], self.index.by_name[top[1][0]]["app"]
            margin = top[0][1] - top[1][1]
            lim = TIE_MARGIN_CROSS_APP if a0 != a1 else TIE_MARGIN_SAME_APP
            if margin < lim:
                pref = set(self.memory.data["app_prefs"].values())
                if a0 != a1 and (a0 in pref) != (a1 in pref):
                    res["tool"] = top[0][0] if a0 in pref else top[1][0]
                    res["pref_used"] = True
                else:
                    res["tie"] = [top[0][0], top[1][0]]
        return res

    # ------------------------------------------------------------------ arguments
    def extract(self, text, tool, timer, only=None):
        t0 = time.perf_counter()
        M = models.get()
        params = [p for p in tool["params"] if not only or p["name"] in only]
        if not params:
            return {}, {}
        # GLiNER2 first predicts whether a structure instance exists; naming the structure after the tool's action
        # ("send_email", "search_you_tube") makes that work far better than a generic name (dev probe)
        sname = "_".join(tool["name"].split("_")[1:]).lower() or "call"
        sch = M["extract"].create_schema().structure(sname)
        for p in params:
            desc = f"{p['name'].replace('_', ' ')}: {p['desc']}"[:160]
            sch = sch.field(p["name"], dtype="list" if p["type"] == "list" else "str", description=desc)
        try:
            r = M["extract"].extract(text, sch, threshold=EXTRACT_THRESHOLD, include_confidence=True)
        except Exception as e:  # never crash a turn on extraction
            r = {}
        rows = r.get(sname) or [{}]
        row = rows[0] if rows else {}
        vals, conf = {}, {}
        for k, v in row.items():
            if isinstance(v, list):
                items = [x.get("text") if isinstance(x, dict) else x for x in v]
                cs = [x.get("confidence", 1) for x in v if isinstance(x, dict)]
                items = [x for x in items if x]
                if items:
                    vals[k], conf[k] = items, (min(cs) if cs else 1.0)
            elif isinstance(v, dict) and v.get("text"):
                vals[k], conf[k] = v["text"], v.get("confidence", 1.0)
            elif isinstance(v, str) and v:
                vals[k], conf[k] = v, 1.0
        # an app name ("gmail", "slack") is never an argument value
        alias = {a for al in APP_ALIASES.values() for a in al}
        vals = {k: v for k, v in vals.items() if not (isinstance(v, str) and v.lower().strip() in alias)}
        # pattern entities GLiNER2 tends to miss: #channels, emails, known contacts in memory
        tags = re.findall(r"#([\w-]+)", text)
        for p in params:
            if p["name"] in vals:
                continue
            if tags and re.search(r"channel", p["name"], re.I):
                vals[p["name"]], conf[p["name"]] = tags[-1], 0.9
            elif p["required"] and PEOPLE_PARAM.search(p["name"]) and not TEXT_PARAM.search(p["name"]):
                found = EMAIL_RE.findall(text) or [w for w in re.findall(r"[A-Za-z]+", text)
                                                   if w.lower() in self.memory.data["contacts"]]
                if found:
                    vals[p["name"]] = found if p["type"] == "list" else found[0]
                    conf[p["name"]] = 0.8
        # one span should fill one parameter: keep it on the required / most confident one
        req = {p["name"] for p in params if p["required"]}
        seen = {}
        for k in sorted(vals, key=lambda k: (k not in req, -conf.get(k, 0))):
            v = vals[k]
            key = v.lower() if isinstance(v, str) else None
            if key and key in seen:
                del vals[k]
                continue
            if key:
                seen[key] = k
        # quoted text is the strongest signal for a message/text body
        q = QUOTE_RE.search(text)
        if q:
            for p in params:
                if TEXT_PARAM.search(p["name"]) and p["required"]:
                    vals[p["name"]] = q.group(2)
                    conf[p["name"]] = 1.0
                    break
        timer["extract"] = timer.get("extract", 0) + (time.perf_counter() - t0) * 1000
        return vals, conf

    def normalise(self, tool, vals, timer, step):
        t0 = time.perf_counter()
        out, notes = {}, {}
        ptype = {p["name"]: p for p in tool["params"]}
        for k, v in vals.items():
            p = ptype.get(k)
            if not p:
                continue
            if isinstance(v, str) and "{{" in v:
                out[k] = v
                continue
            if PEOPLE_PARAM.search(k) and not TEXT_PARAM.search(k):
                items = v if isinstance(v, list) else [v]
                res = []
                for it in items:
                    for part in re.split(r"\s*(?:,|\band\b)\s*", str(it)):
                        if not part.strip():
                            continue
                        val, ok = self.memory.resolve_person(part)
                        res.append(val)
                        if not ok:
                            step.setdefault("unresolved", {})[k] = part
                        else:
                            notes[k] = "contact from memory" if "@" not in part else "as typed"
                out[k] = res if p["type"] == "list" else (res[0] if res else "")
            elif TIME_PARAM.search(k) and p["type"] == "str":
                iso, how = self.parse_time(v if isinstance(v, str) else " ".join(v))
                out[k] = iso
                notes[k] = how
            elif p["type"] in ("int", "num"):
                n = self.parse_number(v if isinstance(v, str) else v[0])
                if n is not None:
                    out[k] = n
            elif p["type"] == "bool":
                continue  # never guess booleans from free text in a prototype
            elif p["type"] == "list":
                out[k] = v if isinstance(v, list) else [v]
            else:
                out[k] = v if isinstance(v, str) else ", ".join(v)
                if k in ("channel",):
                    out[k] = out[k].lstrip("#").replace(" channel", "").strip()
        timer["normalise"] = timer.get("normalise", 0) + (time.perf_counter() - t0) * 1000
        return out, notes

    def parse_time(self, s):
        try:
            from recognizers_suite import recognize_datetime, Culture
            r = recognize_datetime(s, Culture.English, _now())
            for x in r:
                vals = x.resolution.get("values") or []
                if vals:
                    v = vals[-1]
                    val = v.get("value") or v.get("start")
                    if val:
                        return val.replace(" ", "T"), "Recognizers-Text"
        except Exception:
            pass
        try:
            import dateparser
            d = dateparser.parse(s, settings={"RELATIVE_BASE": _now(), "PREFER_DATES_FROM": "future"})
            if d:
                return d.isoformat(timespec="minutes"), "dateparser"
        except Exception:
            pass
        return s, "unparsed"

    @staticmethod
    def parse_number(s):
        m = re.search(r"-?\d+(?:\.\d+)?", str(s))
        if m:
            x = float(m.group(0))
            return int(x) if x.is_integer() else x
        try:
            from recognizers_suite import recognize_number, Culture
            r = recognize_number(str(s), Culture.English)
            if r:
                return float(r[0].resolution["value"])
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------ wiring
    def wire(self, steps, timer):
        t0 = time.perf_counter()
        M = models.get()
        G = nx.DiGraph()
        for s in steps:
            G.add_node(s["id"])
        for j, s in enumerate(steps):
            if j == 0 or not s.get("tool") or s.get("status") == "done":
                if s.get("deps"):
                    for d in s["deps"]:
                        G.add_edge(d, s["id"])
                continue
            tool = self.index.by_name[s["tool"]]
            refm = REF_RE.search(s["text"])
            prev = steps[j - 1]
            if s.get("cond") or s.get("loop"):
                # a condition/loop always depends on the previous step's result (ordering edge)
                s.setdefault("deps", []).append(prev["id"])
                G.add_edge(prev["id"], s["id"])
                if s.get("loop"):
                    s["loop_over"] = prev["id"]
            if not refm:
                continue
            # candidate params: required & unfilled, or filled with the reference phrase itself
            cands = []
            for p in tool["params"]:
                v = s["args"].get(p["name"])
                isref = isinstance(v, str) and REF_RE.fullmatch(v.strip()) is not None
                isref = isref or (isinstance(v, str) and re.search(r"\b(link|url)\b", v, re.I) is not None)
                if (p["required"] and v in (None, "", [])) or isref:
                    cands.append(p)
            if not cands:
                if s.get("loop"):
                    s["loop_over"] = prev["id"]
                    G.add_edge(prev["id"], s["id"])
                continue
            pv = M["embed"].encode([f"{p['name'].replace('_', ' ')}: {p['desc']}" for p in cands], normalize_embeddings=True)
            sims = pv @ self.field_emb.T  # params x fields
            fields = list(OUT_FIELDS)
            ref_txt = refm.group(0).lower()
            if re.search(r"link|url", ref_txt + " " + s["text"].lower()):
                sims[:, fields.index("url")] += 0.15
            sims[:, fields.index("items")] -= 0.2
            # bodies/messages receive the link; id params receive the id
            for pi, p in enumerate(cands):
                if TEXT_PARAM.search(p["name"]):
                    sims[pi, fields.index("url")] += 0.1
                if PEOPLE_PARAM.search(p["name"]) and not TEXT_PARAM.search(p["name"]):
                    sims[pi, :] -= 1.0
            pi, fi = np.unravel_index(np.argmax(sims), sims.shape)
            if sims[pi, fi] < 0.3:
                continue
            p, f = cands[pi], fields[fi]
            src = "item" if s.get("loop") else prev["id"]
            s["args"][p["name"]] = "{{" + f"{src}.{f}" + "}}"
            s["arg_src"][p["name"]] = f"output of {prev['id']} ({f})"
            if prev["id"] not in s.setdefault("deps", []):
                s["deps"].append(prev["id"])
            G.add_edge(prev["id"], s["id"])
        order = list(nx.topological_sort(G))
        timer["wire"] = timer.get("wire", 0) + (time.perf_counter() - t0) * 1000
        return order, G

    # ------------------------------------------------------------------ build a task from a request
    def build_task(self, text, timer):
        segs = self.split(text, timer)
        steps = []
        for i, sg in enumerate(segs):
            s = {"id": f"s{i + 1}", "text": sg["text"], "cond": sg["cond"], "loop": sg["loop"], "link": sg["link"],
                 "args": {}, "arg_src": {}, "conf": {}, "status": "planned"}
            ch = self.choose_tool(sg["text"], timer)
            s["ranked"], s["apps"] = ch["ranked"], ch["apps"]
            s["tool"], s["tie"] = ch["tool"], ch["tie"]
            if s["tool"]:
                self.fill_args(s, sg["text"], timer)
            steps.append(s)
        task = {"id": _hid(text, time.time()), "request": text, "steps": steps, "status": "open", "pending": None}
        self.rewire(task, timer)
        return task

    def fill_args(self, s, text, timer, only=None, merge=False):
        tool = self.index.by_name[s["tool"]]
        vals, conf = self.extract(text, tool, timer, only=only)
        # optional params need higher confidence than required ones (avoid junk fills)
        req = {p["name"] for p in tool["params"] if p["required"]}
        vals = {k: v for k, v in vals.items() if k in req or conf.get(k, 1) >= 0.6}
        norm, notes = self.normalise(tool, vals, timer, s)
        if not merge:
            s["args"], s["arg_src"], s["conf"] = {}, {}, {}
        for k, v in norm.items():
            s["args"][k] = v
            s["arg_src"][k] = notes.get(k, "extracted (GLiNER2)")
            s["conf"][k] = round(float(conf.get(k, 1.0)), 2)
        return norm

    def rewire(self, task, timer):
        for s in task["steps"]:
            if s.get("status") == "done":
                continue
            s["deps"] = []
            for k in list(s["args"]):
                if isinstance(s["args"][k], str) and s["args"][k].startswith("{{"):
                    del s["args"][k]
        order, G = self.wire(task["steps"], timer)
        task["order"] = order
        task["edges"] = list(G.edges())

    # ------------------------------------------------------------------ gate
    def gate(self, task):
        """Return the next pending action for the task, or None if ready to execute."""
        for s in task["steps"]:
            if s["status"] in ("done", "skipped"):
                continue
            if not s["tool"]:
                return {"kind": "no_tool", "step": s["id"]}
            if s.get("tie"):
                return {"kind": "choice", "step": s["id"], "options": s["tie"]}
            tool = self.index.by_name[s["tool"]]
            for k, name in (s.get("unresolved") or {}).items():
                return {"kind": "contact", "step": s["id"], "param": k, "name": name}
            for p in tool["params"]:
                if p["required"] and p["type"] == "bool" and re.search(r"confirm", p["name"], re.I):
                    s["args"][p["name"]] = True          # the Approve button is the confirmation
                    s["arg_src"][p["name"]] = "set by Approve gate"
                    continue
                if p["required"] and s["args"].get(p["name"]) in (None, "", []):
                    return {"kind": "value", "step": s["id"], "param": p["name"], "desc": p["desc"]}
        needs = [s for s in task["steps"] if s["status"] != "done" and tool_kind(s["tool"], self.index.by_name[s["tool"]]["app"]) == "write"]
        if len(task["steps"]) > 1 or needs:
            return {"kind": "approve", "risky": [s["id"] for s in task["steps"] if self.index.by_name[s["tool"]]["risky"]],
                    "writes": [s["id"] for s in needs]}
        return None

    # ------------------------------------------------------------------ execute (DRY RUN)
    def simulate(self, s, outputs):
        tool = self.index.by_name[s["tool"]]
        name = tool["name"]
        toks = set(name.split("_")[1:])

        def render(v, item=None):
            if isinstance(v, list):
                return [render(x, item) for x in v]
            if not isinstance(v, str):
                return v

            def rep(m):
                src, f = m.group(1), m.group(2)
                if src == "item" and item:
                    return str(item.get(f, ""))
                return str(outputs.get(src, {}).get(f, m.group(0)))
            return re.sub(r"\{\{(\w+)\.(\w+)\}\}", rep, v)

        def one(item=None):
            args = {k: render(v, item) for k, v in s["args"].items()}
            hid = _hid(name, json.dumps(args, sort_keys=True))
            title = next((str(args[k]) for k in ("name", "title", "summary", "subject", "q", "query") if args.get(k)), "item")
            app = tool["app"]
            if toks & READ_VERBS:
                items = [{"id": f"{app[:3]}_{_hid(hid, i)}", "name": f"{title} ({i + 1})",
                          "url": f"https://{app}.example/sim/{_hid(hid, i)}"} for i in range(3)]
                res = {"items": items, "count": 3, **items[0], "content": f"Simulated content of {title}"}
            elif toks & {"SEND", "REPLY", "FORWARD", "POST", "CREATION"}:
                res = {"id": f"msg_{hid}", "message_id": f"msg_{hid}", "status": "sent (simulated)",
                       "url": f"https://{app}.example/sim/msg_{hid}"}
            elif toks & {"DELETE", "TRASH", "ARCHIVE", "REMOVE"}:
                res = {"id": next((str(v) for k, v in args.items() if "id" in k.lower()), hid), "deleted": True}
            else:
                res = {"id": f"{app[:3]}_{hid}", "name": title, "url": f"https://{app}.example/sim/{hid}",
                       "status": "created (simulated)"}
            return args, res

        if s.get("loop_over"):
            items = outputs.get(s["loop_over"], {}).get("items", [])
            runs = [one(it) for it in items]
            return runs[0][0] if runs else {}, {"runs": [r for _, r in runs], "count": len(runs), "simulated": True}
        args, res = one()
        res["simulated"] = True
        return args, res

    def execute(self, task, timer):
        t0 = time.perf_counter()
        outputs = {s["id"]: s["result"] for s in task["steps"] if s.get("result")}
        for sid in task["order"]:
            s = next(x for x in task["steps"] if x["id"] == sid)
            if s["status"] == "done":
                continue
            args, res = self.simulate(s, outputs)
            if s.get("cond"):
                res["condition"] = f"'{s['cond']}' assumed TRUE (simulated; no real data to check)"
            s["final_args"], s["result"], s["status"] = args, res, "done"
            outputs[sid] = res
        task["status"] = "done"
        timer["execute"] = (time.perf_counter() - t0) * 1000

    # ------------------------------------------------------------------ replies (templates)
    def describe_step(self, s):
        if not s["tool"]:
            return f"(no tool found for “{s['text']}”)"
        a = ", ".join(f"{k}={json.dumps(v)}" for k, v in (s.get("final_args") or s["args"]).items())
        if s.get("reused") and s.get("status") == "done":
            return f"{s['tool']} — already done, reusing its result"
        pre = (f"if {s['cond']}: " if s.get("cond") else "") + (f"for each {s['loop']}: " if s.get("loop") else "")
        return f"{pre}{s['tool']}({a})"

    def reply_for(self, task, pend):
        steps = task["steps"]
        if task["status"] == "cancelled":
            return "Okay, cancelled. Nothing was run."
        if task["status"] == "done":
            lines = []
            for s in steps:
                r = s["result"]
                extra = r.get("url") or r.get("status") or (f"{r.get('count')} results" if "count" in r else "")
                fa = ", ".join(f"{k}={json.dumps(v)[:60]}" for k, v in (s.get("final_args") or {}).items())
                tag = " (reused earlier result)" if s.get("reused") else ""
                lines.append(f"✅ {s['tool']}({fa}) — simulated{(': ' + str(extra)) if extra else ''}{tag}")
                if r.get("condition"):
                    lines.append(f"   ↳ condition {r['condition']}")
            return "Done (dry run, nothing real was sent):\n" + "\n".join(lines)
        if pend is None:
            return "Ready."
        k = pend["kind"]
        if k == "no_tool":
            s = next(x for x in steps if x["id"] == pend["step"])
            return f"I don't have a connected tool that can do “{s['text']}”."
        if k == "choice":
            a, b = pend["options"]
            return f"Do you mean **{a}** or **{b}**? (pick one)"
        if k == "contact":
            return f"What's {pend['name'].capitalize()}'s email address? (I'll remember it.)"
        if k == "value":
            nm = pend["param"].replace("_", " ")
            return f"What should I use for **{nm}**? ({pend['desc']})"
        if k == "approve":
            plan = "\n".join(f"{i + 1}. {self.describe_step(s)}" for i, s in enumerate(steps))
            warn = " ⚠️ Includes a risky action." if pend["risky"] else ""
            return f"Here's the plan (dry run).{warn} Approve to run it:\n{plan}"
        return "…"

    # ------------------------------------------------------------------ public API
    def allowed_turns(self):
        t = self.active
        allowed = {"new_request", "remember"}
        if t and t["status"] in ("open", "done"):
            allowed |= {"edit"}
        if t and t["status"] == "open":
            allowed |= {"cancel", "no"}
            p = t.get("pending") or {}
            if p.get("kind") in ("value", "contact", "choice"):
                allowed |= {"answer"}
            if p.get("kind") in ("approve", "choice"):
                allowed |= {"yes"}
        return allowed

    def handle(self, raw):
        timer, dbg = {}, {"input": raw}
        T = time.perf_counter()
        t0 = time.perf_counter()
        text, changes = self.ac.correct(raw)
        timer["autocorrect"] = (time.perf_counter() - t0) * 1000
        dbg["autocorrected"] = text if changes else None
        dbg["corrections"] = changes
        t0 = time.perf_counter()
        allowed = self.allowed_turns()
        pend = (self.active or {}).get("pending") or {}
        prior = {"answer": 0.05} if pend.get("kind") in ("value", "contact", "choice") else {}
        turn, ranked = self.turns.predict(text, allowed, prior)
        if turn == "new_request" and "answer" in allowed:
            # while a question is open, only treat the reply as a NEW request if it clearly retrieves a tool itself
            r = self.rank(text, detect_apps(text) or None)
            if not r or r[0][1] < SPLIT_THRESHOLD + 4:
                turn = "answer"
        timer["turn_type"] = (time.perf_counter() - t0) * 1000
        dbg["turn_type"] = turn
        dbg["turn_scores"] = [(k, round(v, 2)) for k, v in ranked[:4]]
        dbg["allowed"] = sorted(allowed)
        reply = self._dispatch(turn, text, timer, dbg)
        timer["total"] = (time.perf_counter() - T) * 1000
        self._snapshot(dbg, timer)
        self.history.append(("user", raw, None))
        self.history.append(("assistant", reply, dbg))
        return reply, dbg

    def act(self, action, idx=None):
        """Button actions from the UI: approve / cancel / choose."""
        timer, dbg = {}, {"input": f"[{action}{'' if idx is None else ' ' + str(idx + 1)}]", "turn_type": "button"}
        T = time.perf_counter()
        if action == "approve":
            reply = self.approve(typed=False, timer=timer)
        elif action == "cancel":
            reply = self.cancel()
        else:
            reply = self.choose(idx, timer)
        timer["total"] = (time.perf_counter() - T) * 1000
        self._snapshot(dbg, timer)
        label = {"approve": "✅ Approve", "cancel": "✖ Cancel"}.get(action, f"Picked option {0 if idx is None else idx + 1}")
        self.history.append(("user", label, None))
        self.history.append(("assistant", reply, dbg))
        return reply, dbg

    def _snapshot(self, dbg, timer):
        dbg["latency_ms"] = {k: round(v, 1) for k, v in timer.items()}
        t = self.active
        dbg["task"] = copy.deepcopy({k: t[k] for k in ("request", "status", "pending", "order", "edges")}) if t else None
        dbg["steps"] = copy.deepcopy([{k: s.get(k) for k in ("id", "text", "tool", "ranked", "apps", "tie", "args",
                                                           "arg_src", "conf", "cond", "loop", "deps", "status", "result")}
                                       for s in t["steps"]]) if t else []
        dbg["pending"] = copy.deepcopy(t.get("pending")) if t else None
        dbg["task_status"] = t["status"] if t else None

    def _advance(self, task, timer):
        task["pending"] = self.gate(task)
        if task["pending"] is None and task["status"] == "open":
            self.execute(task, timer)
        return self.reply_for(task, task["pending"])

    def _dispatch(self, turn, text, timer, dbg):
        t = self.active
        if turn == "remember":
            got = self.memory.remember(text)
            if got:
                return f"Got it, I'll remember that {got}."
            turn = "new_request"
        if turn == "cancel" or (turn == "no" and t and t["status"] == "open"):
            t["status"], t["pending"] = "cancelled", None
            return self.reply_for(t, None)
        if turn == "yes":
            return self.approve(typed=True, timer=timer)
        if turn == "answer":
            return self.answer(text, timer)
        if turn == "edit":
            r = self.edit(text, timer, dbg)
            if not dbg.get("edit_changed") and "answer" in self.allowed_turns():
                dbg["turn_type"] = "answer (edit found nothing to change)"
                return self.answer(text, timer)
            return r
        # new request
        text2, subs = self.memory.substitute(text)
        dbg["memory_substitutions"] = subs
        task = self.build_task(text2, timer)
        self.tasks.append(task)
        return self._advance(task, timer)

    def approve(self, typed=False, timer=None):
        timer = timer if timer is not None else {}
        t = self.active
        if not t or t["status"] != "open" or not t.get("pending"):
            return "There's nothing waiting for approval."
        p = t["pending"]
        if p["kind"] == "choice":
            return "Please pick one of the options."
        if p["kind"] != "approve":
            return self.reply_for(t, p)
        if typed and (p["risky"] or p["writes"]):
            # safety: a typed "yes" is classified by a model and can be wrong; writes need the explicit button
            return "This plan changes something, so please press the **Approve** button to run it (dry run)."
        self.execute(t, timer)
        t["pending"] = None
        return self.reply_for(t, None)

    def cancel(self):
        t = self.active
        if t and t["status"] == "open":
            t["status"], t["pending"] = "cancelled", None
        return "Okay, cancelled. Nothing was run."

    def choose(self, idx, timer=None):
        timer = timer if timer is not None else {}
        t = self.active
        p = t["pending"]
        s = next(x for x in t["steps"] if x["id"] == p["step"])
        s["tool"], s["tie"] = p["options"][idx], None
        app = self.index.by_name[s["tool"]]["app"]
        cat = self.index.by_name[s["tool"]]["category"]
        if self.index.by_name[p["options"][0]]["app"] != self.index.by_name[p["options"][1]]["app"]:
            self.memory.data["app_prefs"][cat] = app   # learn the user's preferred app for this category
            self.memory.save()
        self.fill_args(s, s["text"], timer)
        self.rewire(t, timer)
        return self._advance(t, timer)

    def answer(self, text, timer):
        t = self.active
        p = t["pending"]
        s = next(x for x in t["steps"] if x["id"] == p["step"])
        if p["kind"] == "choice":
            m = re.search(r"\b(1|2|first|second|one|two)\b", text.lower())
            if m:
                return self.choose(0 if m.group(1) in ("1", "first", "one") else 1, timer)
            apps = detect_apps(text)
            for i, o in enumerate(p["options"]):
                if self.index.by_name[o]["app"] in apps or o.lower() in text.lower():
                    return self.choose(i, timer)
            M = models.get()
            v = M["embed"].encode([text] + [self.index.doc(self.index.by_name[o]) for o in p["options"]], normalize_embeddings=True)
            return self.choose(int(np.argmax(v[1:] @ v[0])), timer)
        if p["kind"] == "contact":
            em = EMAIL_RE.search(text)
            if not em:
                return f"I need an email address for {p['name'].capitalize()} (like name@company.com)."
            self.memory.data["contacts"][p["name"].lower().split()[0]] = em.group(0)
            self.memory.save()
            cur = s["args"].get(p["param"])
            if isinstance(cur, list):
                s["args"][p["param"]] = [em.group(0) if x == p["name"] else x for x in cur]
            else:
                s["args"][p["param"]] = em.group(0)
            s["arg_src"][p["param"]] = "you told me (saved to memory)"
            s["unresolved"].pop(p["param"], None)
            return self._advance(t, timer)
        # value
        tool = self.index.by_name[s["tool"]]
        vals, _ = self.extract(text, tool, timer, only=[p["param"]])
        v = vals.get(p["param"]) or text.strip()
        norm, notes = self.normalise(tool, {p["param"]: v}, timer, s)
        s["args"][p["param"]] = norm.get(p["param"], v)
        s["arg_src"][p["param"]] = "your answer"
        return self._advance(t, timer)

    def edit(self, text, timer, dbg):
        t = self.active
        if t["status"] == "done":          # "send the same to Ada" / "do that again for X" -> copy the finished task
            t = copy.deepcopy(t)
            t["id"], t["status"], t["pending"] = _hid(text, time.time()), "open", None
            for s in t["steps"]:
                s["reused"] = True      # unchanged steps keep their earlier (simulated) result and are not re-run
            self.tasks.append(t)
            dbg["edit_mode"] = "copied finished task"
        else:
            dbg["edit_mode"] = "edited open task"
        text2, subs = self.memory.substitute(text)
        apps = detect_apps(text2)
        changed = []
        for s in t["steps"]:
            if not s["tool"]:
                continue
            tool = self.index.by_name[s["tool"]]
            if apps and tool["app"] not in apps and len(t["steps"]) == 1:
                # app switch ("use outlook instead"): re-rank same request inside the new app, keep matching args
                ch = self.choose_tool(s["text"], timer, restrict_apps=apps)
                if ch["tool"]:
                    old = s["args"]
                    s["tool"], s["tie"] = ch["tool"], None
                    new_tool = self.index.by_name[s["tool"]]
                    s["args"] = {p["name"]: old[p["name"]] for p in new_tool["params"] if p["name"] in old}
                    self.fill_args(s, s["text"], timer, merge=True)
                    changed.append(f"{s['id']}: tool -> {s['tool']}")
                    s["status"], s["result"], s["final_args"], s["reused"] = "planned", None, None, False
                    tool = new_tool
            vals, conf = self.extract(text2, tool, timer)
            norm, notes = self.normalise(tool, vals, timer, s)
            additive = re.search(r"\b(also|too|add|as well|plus)\b", text2, re.I) and not re.search(r"\binstead\b", text2, re.I)
            # "cc Joe" / "bcc Ada": people go to the cc/bcc parameter, never replace the main recipient
            ccm = re.search(r"\b(b?cc)\b", text2, re.I)
            if ccm:
                ccp = next((p for p in tool["params"] if re.search(rf"(^|_){ccm.group(1).lower()}(_|$)", p["name"].lower())), None)
                if ccp:
                    people = [v for k, v in norm.items() if PEOPLE_PARAM.search(k) and k != ccp["name"]]
                    flat = [x for v in people for x in (v if isinstance(v, list) else [v])]
                    for k in [k for k in norm if PEOPLE_PARAM.search(k) and k != ccp["name"]]:
                        del norm[k]
                    if flat:
                        prev = norm.get(ccp["name"], [])
                        norm[ccp["name"]] = (prev if isinstance(prev, list) else [prev]) + flat
            for k, v in list(norm.items()):
                ptype = next(p["type"] for p in tool["params"] if p["name"] == k)
                if additive and ptype != "list" and s["args"].get(k) not in (None, "", []):
                    continue      # additive follow-ups ("also", "too") never overwrite a filled single value
                if ptype == "list" and additive and isinstance(s["args"].get(k), list):
                    s["args"][k] = s["args"][k] + [x for x in v if x not in s["args"][k]]
                else:
                    s["args"][k] = v
                s["arg_src"][k] = "changed by follow-up"
                changed.append(f"{s['id']}.{k}")
                s["status"], s["result"], s["final_args"], s["reused"] = "planned", None, None, False
        dbg["edit_changed"] = changed
        if not changed:
            # nothing extracted: if the follow-up names a known person, treat it as a new recipient
            names = [w for w in re.findall(r"[A-Za-z]+", text2) if w.lower() in self.memory.data["contacts"]]
            for s in t["steps"]:
                tool = self.index.by_name.get(s["tool"] or "")
                rp = next((p for p in (tool or {}).get("params", []) if PEOPLE_PARAM.search(p["name"]) and p["required"]), None)
                if names and rp:
                    v, _ = self.memory.resolve_person(names[0])
                    s["args"][rp["name"]] = [v] if rp["type"] == "list" else v
                    s["arg_src"][rp["name"]] = "changed by follow-up (contact)"
                    changed.append(f"{s['id']}.{rp['name']}")
                    s["status"], s["result"], s["final_args"], s["reused"] = "planned", None, None, False
                    break
        if not changed:
            t["pending"] = self.gate(t)
            return "I couldn't tell what to change. Could you say it like “change the subject to …” or “cc Joe”?"
        self.rewire(t, timer)
        return "Updated. " + self._advance(t, timer)
