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

import collections, copy, datetime as dt, gzip, hashlib, json, os, re, time
from pathlib import Path
import threading

import numpy as np
import networkx as nx
from rank_bm25 import BM25Okapi

import models
import catalog as catmod
import apps as appsmod
import cards as cardsmod
import workflow as wfmod

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TZ_NAME = os.environ.get("NOLLM_TZ", "Africa/Lagos")

# ----------------------------------------------------------------------------- tunables (set on dev set, see README)
TOPK_RETRIEVE = 32
FUSE_LAMBDA = 50.0           # final score = cross-encoder logit + 50 * bge cosine (dev_full*.py sweeps on the full catalogue; CE alone is noisy over 100k tools)
NONE_THRESHOLD = 20.0        # best fused score below this -> "no tool fits" (calibrate.py: dev out-of-scope requests mostly score < 20-31 (about half are caught at this catalogue size), in-scope mostly above)
NONE_THRESHOLD_APP = 20.0    # lenient when the user named an app (candidates are restricted to it, so the model only has to pick inside it)
SPLIT_THRESHOLD = 22.0       # each side of a cut must reach this fused score to accept the cut
RERANK_QUERY = "how do I {}?"  # ms-marco was trained on questions; phrasing commands as questions calibrates it better (dev)
TIE_MARGIN_CROSS_APP = 2.5   # top-2 from different apps closer than this -> ask which app
TIE_MARGIN_SAME_APP = 0.6    # top-2 from same app closer than this -> ask which action
EXTRACT_THRESHOLD = 0.45
WORKFLOW_DEFAULT = os.environ.get("NOLLM_WORKFLOW", "1") != "0"   # propose a workflow for vague capability requests (only where the engine would say "no tool"/low confidence)
WF_LOW_CONF = 35.0           # a capability request whose weakest step scores below this counts as low confidence (= 25th percentile of the top scores on the blind+heldout+new test steps)
WF_MIN_STEPS = 2             # a proposal needs at least this many steps that map to a tool

READ_VERBS = {"GET", "LIST", "SEARCH", "FIND", "FETCH", "RETRIEVE", "RECENT", "DESCRIBE", "VIEW", "READ", "QUERY",
              "LOOKUP"}
# App names are NOT hard-coded: they come from the catalogue metadata (apps.py) + optional data/app_aliases.json.
# Action classes (read / create / update / delete): tools get theirs at build time from their name's leading verb
# and the catalogue tags; a request gets its class from the first verb it contains (data/verb_seeds.json).
CLASS_PENALTY = {("delete", "read"): 12.0, ("delete", "create"): 12.0, ("delete", "update"): 10.0,
                 ("read", "create"): 6.0, ("read", "update"): 6.0, ("create", "update"): 3.0}   # symmetric
TOPK_RERANK = 16
DUP_COS = 0.93               # tools from different apps this similar are the same capability (bundle vs base app)
PRIMARY_PERSON = re.compile(r"(recipient|^to$|^to_|attendee|invitee|assignee)", re.I)      # optional params that still name the main person
NOT_RECIPIENT = re.compile(r"(^from|sender|reply_to|^cc$|^bcc$|owner|author)", re.I)
STOPVALUES = {"to", "the", "a", "an", "it", "me", "my", "this", "that", "for", "of", "on", "in", "with", "and", "them"}
PEOPLE_PARAM = re.compile(r"(email|recipient|^cc$|^bcc$|attendee|invitee|^to$|assignee)", re.I)
TIME_PARAM = re.compile(r"(time|date|datetime|start|end|due|post_at|_at$|when|deadline)", re.I)
TEXT_PARAM = re.compile(r"(body|text|message|content|markdown|comment|description|additional)", re.I)
REF_RE = re.compile(r"\b(it|its|them|those|these|the (?:link|url|file|doc|document|folder|page|meeting|event|result|"
                    r"results|issue|board|card|id|invoice|channel|repo|sheet|spreadsheet|post|message|email)|the (?:[\w-]+ )?(?:link|url))\b", re.I)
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


def tool_kind(tool: dict) -> str:
    """'read' for read-only tools, 'write' for everything else (unknown classes are treated as writes)."""
    return "read" if tool.get("cls") == "read" else "write"


_VERB_SEEDS = {}


def _stem_variants(w):
    out = {w}
    for suf in ("ing", "ed", "es", "s", "d"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            b = w[:-len(suf)]
            out |= {b, b + "e"}
            if len(b) > 3 and b[-1] == b[-2]:
                out.add(b[:-1])
    return out


def request_class(text):
    """Action class of a request = class of the first seed verb it contains (None when it has none)."""
    if not _VERB_SEEDS:
        seeds = json.loads((DATA / "verb_seeds.json").read_text())
        for c, ws in seeds.items():
            for w in ws:
                _VERB_SEEDS.setdefault(w, c)
    for i, w in enumerate(re.findall(r"[a-z']+", text.lower())):
        w = w.replace("'", "")
        if w in ("email", "message", "text", "design", "file", "open", "log", "record", "tag", "label", "star", "copy", "set") and i > 1:
            continue                      # nouns/verbs that are usually nouns mid-sentence ("my email", "the file")
        for v in _stem_variants(w):
            if v in _VERB_SEEDS:
                return _VERB_SEEDS[v]
    return None


_CONTENT_RE = re.compile(r"(['\"“‘]).+?(['\"”’])|#[\w-]+|\S+@\S+|https?://\S+|\+?\d{5,}")


def intent_text(text):
    """The request without its payload (quoted text, #channels, emails, URLs, long numbers): retrieval should match
    what to DO, and payload words only add noise over 100k tool descriptions."""
    t = re.sub(r"\s+", " ", _CONTENT_RE.sub(" ", text)).strip()
    return t if len(t.split()) >= 2 else text


def class_penalty(req, tool_cls):
    if not req or not tool_cls or req == tool_cls:
        return 0.0
    return CLASS_PENALTY.get((req, tool_cls)) or CLASS_PENALTY.get((tool_cls, req)) or 0.0


# ----------------------------------------------------------------------------- catalog / retrieval
class ToolIndex:
    """Thin wrapper over catalog.Catalog (two-stage retrieval over thousands of tools) + the cross-encoder rerank."""

    def __init__(self, cat):
        self.cat = cat
        self.by_name = cat.by_name
        self._qcache = {}

    def doc(self, t):
        a = self.cat.apps[self.cat.app_idx[t["app"]]]["name"]
        return catmod.tool_doc(a, t["name"], t.get("title", ""), t["desc"], [p["name"] for p in t["params"]])

    def rdoc(self, i):
        c = self.cat
        a = c.apps[c.app_of[i]]["name"]
        return f"{a}: {' '.join(c.names[i].split('_')[1:]).lower()}. {c.titles[i]}. {c.descs[i]}"

    def qvec(self, query):
        if query not in self._qcache:
            if len(self._qcache) > 256:
                self._qcache.clear()
            self._qcache[query] = models.get()["embed"].encode([models.BGE_QUERY + query], normalize_embeddings=True)[0]
        return self._qcache[query]

    def search(self, query, apps=None, k=TOPK_RETRIEVE):
        q = intent_text(query)
        return self.cat.search(q, apps=apps, k=k, qv=self.qvec(q))

    def rerank(self, query, cand):
        """Pure function of (query, candidates): memoised process-wide so sessions/edits never re-score the same pair."""
        key = (query, tuple(int(i) for i in cand))
        with _CACHE_LOCK:
            hit = _RERANK_CACHE.get(key)
            if hit is not None:
                _RERANK_CACHE.move_to_end(key)
                return list(hit)
        out = self._rerank(query, cand)
        with _CACHE_LOCK:
            _RERANK_CACHE[key] = tuple(out)
            while len(_RERANK_CACHE) > 2000:
                _RERANK_CACHE.popitem(last=False)
        return out

    def _rerank(self, query, cand):
        M = models.get()
        request = query
        query = intent_text(query)
        q = RERANK_QUERY.format(query.strip(" ?.!"))
        scores = M["rerank"].predict([(q, self.rdoc(i)) for i in cand], show_progress_bar=False)
        qv = self.qvec(query)
        scores = np.asarray(scores) + FUSE_LAMBDA * (self.cat.emb_rows(cand) @ qv)
        req = request_class(request)
        if req:
            scores = scores - np.array([class_penalty(req, self.cat.cls[i]) for i in cand])
        order = np.argsort(-scores)
        return [(self.cat.names[cand[j]], float(scores[j])) for j in order]


# ----------------------------------------------------------------------------- autocorrect
_RERANK_CACHE = collections.OrderedDict()
_EXTRACT_CACHE = collections.OrderedDict()
_CACHE_LOCK = threading.Lock()


class AutoCorrect:
    def __init__(self, cat, memory, resolver):
        sh = _SHARED
        if "sym" not in sh:          # built once per process, shared by all sessions
            from symspellpy import SymSpell
            import symspellpy, collections
            sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
            sym.load_dictionary(os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt"), 0, 1)
            # protected words = app names/aliases + words of tool names + words of tool descriptions seen in >= 3 tools
            # SymSpell entries (what typos can be corrected TO) = app-name words + words that occur in >= 25 tool names
            v = json.loads(gzip.open(DATA / "full" / "vocab.json.gz", "rt").read())
            entries = set(resolver.words) | set(v["names25"])
            entries.update(["cc", "bcc", "dm", "repo", "gist", "standup", "retro", "ok", "pls"])
            for t in getattr(cat, "custom", {}).values():          # custom tools' own words are protected too
                entries.update(re.findall(r"[a-z]{3,}", (t["name"] + " " + t["desc"]).lower()))
            sh["entries"] = entries
            sh["domain"] = entries | set(v["desc30"]) | set(v["names2"])
            for w in entries:
                sym.create_dictionary_entry(w, 10_000_000)
            sh["sym"] = sym
        self.sym = sh["sym"]
        self.domain = sh["domain"]
        self.entries = sh["entries"]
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
            pool = self.entries if len(w) <= 4 else self.domain      # short words: only fix toward app/action words, never toward rare words (kemi -> semi)
            dom = [x for x in sug if x.term in pool and x.distance <= best + (1 if len(w) >= 6 else 0)]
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


_APP_ENT_CACHE = {}


def _app_entities(text):
    """Normalised strings GLiNER2 labels as a software app / website / service in this text (cached per text)."""
    if text not in _APP_ENT_CACHE:
        if len(_APP_ENT_CACHE) > 512:
            _APP_ENT_CACHE.clear()
        try:
            r = models.get()["extract"].extract_entities(text, [appsmod.APP_LABEL], include_confidence=True)
            ents = {appsmod.norm(e.get("text", "")) for e in (r.get("entities") or {}).get(appsmod.APP_LABEL, [])
                    if e.get("confidence", 0) >= 0.6}
        except Exception:
            ents = set()
        _APP_ENT_CACHE[text] = ents
    return _APP_ENT_CACHE[text]


def detect_target_apps(text):
    """Apps the user wants the action to happen in (an app that only describes an object, "the YouTube link", is not one of them)."""
    if "resolver" not in _SHARED:
        return set()
    t = intent_text(text)
    return _SHARED["resolver"].detect_target(t, verify=lambda alias: alias in _app_entities(t))


def detect_apps(text):
    """Slugs of the apps the user named (derived from catalogue metadata, see apps.py)."""
    if "resolver" not in _SHARED:
        return set()
    t = intent_text(text)
    return _SHARED["resolver"].detect(t, verify=lambda alias: alias in _app_entities(t))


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
COMMA_VERB_RE = re.compile(r",\s+([A-Za-z']+)\b")
LEAD_WORDS = {"then", "also", "next", "finally", "afterwards", "after", "that", "and", "plus", "and,", "so"}
COMMA_NOT_VERBS = {"also", "then", "and", "or", "but", "please", "so", "because", "which", "that", "who"}
CONNECTIVES = [
    (re.compile(r"\s*[.;]\s+(?:and\s+)?(?:after that|afterwards|then|next|also|finally)?,?\s*", re.I), "seq"),
    (re.compile(r",?\s+(?:and\s+)?then\s+", re.I), "seq"),
    (re.compile(r",?\s+after that,?\s+", re.I), "seq"),
    (re.compile(r",\s*(?:and\s+)?also\s+", re.I), "and"),
    (re.compile(r",?\s+and\s+(?:also\s+)?", re.I), "and"),
]
COND_RE = re.compile(r"^(?:if|when|in case)\s+(.+?),\s*(?:then\s+)?(.+)$", re.I)
LOOP_RE = re.compile(r"^for (?:each|every)\s+(.+?),\s*(.+)$", re.I)
TRIGGER_WORDS = {"when", "whenever", "once"}
TRIGGER_COLLECTION_VERBS = {"list", "fetch", "search", "query", "watch", "poll", "find", "recent"}   # reads that return what is new, not one item by id
TRIGGER_LEAD_RE = re.compile(r"^(?:whenever|when|once|every time|each time)\s+", re.I)


# Heavy, read-only pieces are process-wide (one load for all Streamlit sessions).
# Conversation state and Memory stay per Agent instance.
_SHARED = {}
_SHARED_LOCK = threading.Lock()


def get_shared():
    with _SHARED_LOCK:
        if "index" not in _SHARED:
            models.get()            # load the models first: their load-time peak is then not stacked on the catalog
            try:
                import ctypes, gc
                gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
            cat = catmod.Catalog()
            _SHARED["catalog"] = cat
            _SHARED["resolver"] = appsmod.AppResolver(cat.apps)
            cat.set_excluded(_SHARED["resolver"].variants | _SHARED["resolver"].bundles)
            _SHARED["index"] = ToolIndex(cat)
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
        self.resolver = shared["resolver"]
        self.ac = AutoCorrect(self.catalog, self.memory, self.resolver)
        self.workflow = WORKFLOW_DEFAULT   # vague capability request -> proposed workflow (cards UI only)
        self.cards = False        # step-card UI mode: no one-by-one questions, forms are built from the tool schemas
        self.rev = 0              # bumped whenever the engine (not the user's widgets) changes a task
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
    def action_cuts(self, text, protected):
        """Character spans (connector words/commas between two actions) where a new action clause begins. spaCy's dependency parse gives the
        action verbs: the ROOT verb and every VERB that is a conjunct of an action verb. Quoted text is masked first (its verbs are payload).
        Without spaCy: a comma followed by a seed verb."""
        nlp = models.get().get("nlp")
        if nlp is None:
            return [(m.start(), m.end() - len(m.group(1))) for m in COMMA_VERB_RE.finditer(text)
                    if request_class(m.group(1)) is not None and m.group(1).lower() not in COMMA_NOT_VERBS]
        masked = list(text)
        for a, b in protected:
            masked[a:b] = "Q" * (b - a)
        doc = nlp("".join(masked))
        heads = []
        for tk in doc:
            if tk.pos_ in ("VERB",) and ((tk.dep_ == "ROOT") or (tk.dep_ == "conj" and tk.head in heads)):
                heads.append(tk)
        cuts = []
        for h in heads[1:]:
            k = h.i
            while k > 0 and (doc[k - 1].dep_ in ("cc", "punct") or doc[k - 1].lower_ in LEAD_WORDS) and doc[k - 1].head.i != h.i + 1000:
                k -= 1
            if k == h.i:
                continue                                  # no connector at all between the two actions ("create doc share it"): leave it to the safety net
            cuts.append((doc[k].idx, h.idx))
        return cuts

    def _seg_ok(self, s):
        """A candidate piece is a step when some tool matches it confidently (inside the apps it names)."""
        s = s.strip(" ,.")
        if len(s.split()) < 2:
            return False
        inner = COND_RE.match(s) or LOOP_RE.match(s)
        body = inner.group(2) if inner else s
        if any(u.lower() in body.lower() for u in getattr(self, "_unknown", [])):
            return True               # a step that names an app we do not have is still a step (answered later)
        r = self.rank(body, detect_target_apps(body) or None)
        return r and r[0][1] >= SPLIT_THRESHOLD

    def _trigger_ok(self, s):
        """An event clause becomes a step only when it is something a tool can observe: the best tool inside the apps it names is a read/list/fetch one.
        When the clause names an app, an event in that app is observable when the app has a read tool that matches it (an event is never a
        send/create tool, so write tools that happen to rank higher do not count against it)."""
        s = s.strip(" ,.")
        apps = detect_target_apps(s)
        r = self.rank(s, apps or None) if len(s.split()) > 1 else None
        if bool(r) and r[0][1] >= SPLIT_THRESHOLD and self.index.by_name[r[0][0]].get("cls") == "read":
            return True
        if apps and r:
            best = self.trigger_rank(s, apps)
            return bool(best) and best[0][1] >= SPLIT_THRESHOLD
        return False

    def _event_nouns(self, text):
        """Nouns of an event clause ("a new email arrives ..." -> {email, invoice}), singular, without app names."""
        doc = self._parse(text)
        if doc is None:
            words = re.findall(r"[a-z]+", text.lower())
        else:
            words = [t.lower_ for t in doc if t.pos_ in ("NOUN", "PROPN")]
        appw = set(self.resolver.alias)
        return {cardsmod.sing(w) for w in words if w not in appw and len(w) > 2}

    def trigger_rank(self, text, apps=None):
        """Tools that can WATCH for the event in a trigger clause: read tools only (never send/create/update/delete), re-scored for what a
        trigger needs: a collection read (list/fetch/search/watch ...), about the clause's nouns, and callable without an id the event cannot supply.
        Everything comes from the tool's own slug, class and schema."""
        apps = apps or detect_target_apps(text) or None
        r = self.rank(text, apps)
        nouns = self._event_nouns(text)
        out = []
        for n, sc in r:
            tl = self.index.by_name[n]
            if tl.get("cls") != "read":
                continue
            words = cardsmod.toks(n.split("_", 1)[-1])
            adj = 0.0
            if words and words[0] in TRIGGER_COLLECTION_VERBS:
                adj += 4.0
            if nouns & cardsmod.entity_tokens(tl):
                adj += 4.0
            if any(p["required"] and cardsmod.kind_of(p) == "id" for p in tl["params"]):
                adj -= 6.0
            out.append((n, sc + adj))
        out.sort(key=lambda x: -x[1])
        return out

    # ------------------------------------------------------------------ trigger / event clauses, negated fillers, several apps in one clause
    def _parse(self, text, protected=()):
        nlp = models.get().get("nlp")
        if nlp is None:
            return None
        masked = list(text)
        for a, b in protected:
            masked[a:b] = "Q" * (b - a)
        return nlp("".join(masked))

    def trigger_cut(self, text, protected):
        """An event clause ("whenever you get X", "every time a new Y comes in", "once Z is added") is the trigger of the automation: its own
        first step, then the rest. Found with the grammar parse: an adverbial clause marked by a time conjunction. -> (trigger text, rest) or None."""
        if COND_RE.match(text.strip()):
            return None                                   # "if/when X, do Y" at the start keeps its existing condition handling
        doc = self._parse(text, protected)
        if doc is None:
            return None
        for tk in doc:
            span = None
            if tk.dep_ == "advcl" and tk.pos_ in ("VERB", "AUX") and any(c.dep_ in ("advmod", "mark") and c.lower_ in TRIGGER_WORDS for c in tk.children):
                span = (tk.left_edge.i, tk.right_edge.i)                  # "whenever you get X"
            elif tk.lower_ == "time" and tk.dep_ == "npadvmod" and any(d.lower_ in ("every", "each") for d in tk.children):
                cl = [c for c in tk.children if c.dep_ in ("relcl", "acl", "advcl")]
                if cl:
                    span = (tk.left_edge.i, cl[0].right_edge.i)           # "every time a new lead comes in"
            if span is None:
                continue
            a, b = doc[span[0]].idx, doc[span[1]].idx + len(doc[span[1]])
            trig = TRIGGER_LEAD_RE.sub("", text[a:b]).strip(" ,.;")
            rest = re.sub(r"\s+", " ", text[:a] + " " + text[b:]).strip(" ,.;")
            rest = re.sub(r"\s+([,.;!?])", r"\1", rest).strip(" ,.;")
            if len(trig.split()) < 3 or len(rest.split()) < 2:
                continue
            return trig, rest
        # the parser sometimes makes a sentence-initial event clause the ROOT and the action a conjunct of it: the event is then everything
        # from the trigger word to the first comma at that level
        first = [t for t in doc if not t.is_space][:3]
        lead = first[0].lower_ if first else ""
        if lead in TRIGGER_WORDS - {"when"} or (len(first) > 1 and lead in ("every", "each") and first[1].lower_ == "time"):
            comma = next((t for t in doc if t.text == "," and not any(a <= t.idx < b for a, b in protected)), None)
            if comma is not None:
                trig = TRIGGER_LEAD_RE.sub("", text[:comma.idx]).strip(" ,.;")
                rest = text[comma.idx + 1:].strip(" ,.;")
                rest = re.sub(r"^(?:then|and)\s+", "", rest, flags=re.I)
                if len(trig.split()) >= 3 and len(rest.split()) >= 2 and request_class(rest) is not None:
                    return trig, rest
        return None

    def _negated_command(self, text, protected=()):
        """"Don't waste your time ..." (negated imperative, no subject): advice around the automation, not an action to run."""
        doc = self._parse(text, protected)
        if doc is None:
            return False
        roots = [t for t in doc if t.dep_ == "ROOT"]
        return bool(roots) and any(c.dep_ == "neg" for c in roots[0].children) and not any(c.dep_ in ("nsubj", "nsubjpass", "expl") for c in roots[0].children)

    def _by_app(self, sg):
        """One clause names several apps but the best tool covers only one ("save new Gmail attachments to Google Drive"): one step per named
        app, in the order the data flows (an app introduced by to/into/onto is where it ends up, so it goes last)."""
        text = sg["text"]
        apps = detect_target_apps(text)
        if len(apps) < 2 or sg.get("cond") or sg.get("loop"):
            return [sg]
        r = self.rank(text, apps)
        if not r:
            return [sg]
        covered = self.index.by_name[r[0][0]]["app"]
        spans = []
        t = intent_text(text)
        _SHARED["resolver"].detect(t, verify=lambda alias: alias in _app_entities(t), spans=spans)
        toks = re.findall(r"[a-z0-9]+", t.lower())
        # a second app is a place of its own only when it is introduced as one ("to/in/from/with/via ... <app>"), not just mentioned
        placed = {a for slugs, i, n in spans for a in slugs if any(w in appsmod.PREPS for w in toks[max(0, i - 3):i])}
        extra = [a for a in apps if a != covered and a in placed and (self.rank(text, {a}) or [("", 0)])[0][1] >= SPLIT_THRESHOLD]
        if not extra:
            return [sg]

        def order(a):
            hits = [(i, any(w in ("to", "into", "onto") for w in toks[max(0, i - 2):i])) for slugs, i, n in spans if a in slugs]
            return (any(d for _, d in hits), min([i for i, _ in hits] or [0]))
        members = sorted({covered, *extra}, key=order)
        out = []
        for k, a in enumerate(members):
            out.append({**sg, "apps": {a}, "link": sg["link"] if k == 0 else "seq"})
        return out

    def split(self, text, timer):
        protected = [m.span() for m in QUOTE_RE.finditer(text)]
        out = None
        trig = self.trigger_cut(text, protected)
        if trig and self._trigger_ok(trig[0]) and self._seg_ok(trig[1]):
            rest = self._split_plain(trig[1], timer)
            rest[0]["link"] = "seq"
            out = [{"text": trig[0], "link": "start", "cond": None, "loop": None, "trigger": True}] + rest
        if out is None:
            out = self._split_plain(text, timer)
        if len(out) > 1:
            keep = [sg for sg in out if not self._negated_command(sg["text"])]
            if keep and len(keep) < len(out):
                keep[0]["link"] = "start"
                out = keep
        res = []
        for sg in out:
            res += self._by_app(sg)
        return res

    def _split_plain(self, text, timer):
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
        for a0, b0 in self.action_cuts(text, protected):     # a new action verb (grammar parse) starts a new clause: "…, generate a video of …, upload it to …"
            if any(a <= a0 < b for a, b in protected) or any(not (b0 <= c[0] or a0 >= c[1]) for c in cuts):
                continue
            cuts.append((a0, b0, "and"))
        cuts.sort()
        accepted = []

        start = 0
        for i, (a, b, typ) in enumerate(cuts):
            left = text[start:a]
            nxt = cuts[i + 1][0] if i + 1 < len(cuts) else len(text)
            right = text[b:nxt]
            if self._seg_ok(left) and self._seg_ok(right):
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

    # ------------------------------------------------------------------ apps the user names that the catalogue lacks
    def unknown_apps(self, text):
        """App/website names in the request that match no catalogue app. GLiNER2 proposes software/app/website
        entities; an entity is 'unknown' when it matches no alias and is not an ordinary English word or a known name."""
        en = appsmod.en_counts()
        mem = self.ac.protected_words()
        spans = [m.span() for r in (QUOTE_RE, EMAIL_RE, URL_RE) for m in r.finditer(text)]
        cand = []
        for m in re.finditer(r"[A-Za-z][A-Za-z0-9]{2,}", text):
            w = m.group(0).lower()
            if any(a <= m.start() < b for a, b in spans):
                continue
            if w in en or self.resolver.is_alias_word(w) or w in mem or w in self.ac.domain:
                continue
            cand.append(w)
        if not cand:
            return []
        t0 = time.perf_counter()
        out = []
        # entity models drop weaker names when a sentence already names a strong app: also look at each clause alone
        frags = [text] + [f for f in re.split(r"\s*(?:\band then\b|\bthen\b|\band\b|[;,.])\s*", text) if any(c in f.lower() for c in cand)]
        for frag in dict.fromkeys(frags):
            try:
                r = models.get()["extract"].extract_entities(frag, [appsmod.APP_LABEL], include_confidence=True)
            except Exception:
                continue
            for e in (r.get("entities") or {}).get(appsmod.APP_LABEL, []):
                name = (e.get("text") or "").strip()
                low = appsmod.norm(name)
                if e.get("confidence", 0) < appsmod.APP_ENTITY_CONF or not low or low in self.resolver.alias:
                    continue
                if any(w in cand for w in low.split()) and name not in out:
                    out.append(name)
        self._unk_ms = (time.perf_counter() - t0) * 1000
        return out

    # ------------------------------------------------------------------ choose tool
    def choose_tool(self, text, timer, restrict_apps=None, prior=None, prior_apps=None):
        t0 = time.perf_counter()
        apps = restrict_apps or detect_target_apps(text) or None
        unk = [u for u in getattr(self, "_unknown", []) if u.lower() in text.lower()]
        if unk and not restrict_apps:
            # the user names an app the catalogue does not have: never borrow a tool from another app
            return {"ranked": [], "apps": sorted(apps or []), "tool": None, "tie": None, "unavailable": unk}
        cand = self.index.search(text, apps=apps)
        timer["retrieve"] = timer.get("retrieve", 0) + (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        key = (text.lower(), tuple(sorted(apps or [])))
        ranked = self._rank_cache.get(key) or self.index.rerank(text, cand)
        self._rank_cache[key] = ranked
        timer["rerank"] = timer.get("rerank", 0) + (time.perf_counter() - t1) * 1000
        ranked = self._collapse_duplicates(ranked)
        top = ranked[:5]
        if len(top) > 1:
            # prefer tools whose required inputs can actually be supplied (and that can consume an earlier step's output)
            adj = [(n, sc + cardsmod.rank_adjust(self, n, text, prior or set(), prior_apps or set())) for n, sc in top]
            top = sorted(adj, key=lambda x: -x[1])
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

    def choose_trigger(self, text, timer, restrict_apps=None):
        """The tool for a trigger step: the best trigger_rank tool (read-only). Falls back to the normal choice only if the app has no read tool."""
        t0 = time.perf_counter()
        apps = restrict_apps or detect_target_apps(text) or None
        top = self.trigger_rank(text, apps)[:5]
        timer["rerank"] = timer.get("rerank", 0) + (time.perf_counter() - t0) * 1000
        if not top:
            return self.choose_tool(text, timer, restrict_apps=restrict_apps)
        res = {"ranked": top, "apps": sorted(apps or []), "tool": None, "tie": None}
        if top[0][1] >= (NONE_THRESHOLD_APP if apps else NONE_THRESHOLD):
            res["tool"] = top[0][0]
        return res

    def _collapse_duplicates(self, ranked):
        """Different apps can expose the same capability (a bundle app and its base app). Candidates whose tool
        embeddings are near-identical (cosine >= DUP_COS) are one choice; the one from the app with fewer tools
        (the more specific one) is kept, at the better of the two scores."""
        cat = self.index.cat
        head = ranked[:8]
        if len(head) < 2:
            return ranked
        ids = [cat.name_idx[n] for n, _ in head]
        E = cat.emb_rows(ids)
        sim = E @ E.T
        keep, drop = [], set()
        for i in range(len(head)):
            if i in drop:
                continue
            best = i
            for j in range(i + 1, len(head)):
                if j in drop or cat.app_of[ids[i]] == cat.app_of[ids[j]] or sim[i, j] < DUP_COS:
                    continue
                drop.add(j)
                if len(cat.app_tools[cat.app_of[ids[j]]]) < len(cat.app_tools[cat.app_of[ids[best]]]):
                    best = j
            keep.append((head[best][0], head[i][1]))
        return keep + ranked[8:]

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
        ckey = (text, sname, tuple((p["name"], p["type"] == "list", p["desc"][:160]) for p in params))
        with _CACHE_LOCK:                     # deterministic model: same text + same schema -> same result
            hit = _EXTRACT_CACHE.get(ckey)
            if hit is not None:
                _EXTRACT_CACHE.move_to_end(ckey)
                hit = copy.deepcopy(hit)
        if hit is not None:
            r = hit
        else:
            try:
                r = M["extract"].extract(text, sch, threshold=EXTRACT_THRESHOLD, include_confidence=True)
                with _CACHE_LOCK:
                    _EXTRACT_CACHE[ckey] = copy.deepcopy(r)
                    while len(_EXTRACT_CACHE) > 1000:
                        _EXTRACT_CACHE.popitem(last=False)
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
        alias = set(self.resolver.alias)
        vals = {k: v for k, v in vals.items() if not (isinstance(v, str) and v.lower().strip() in alias)}
        vals = {k: v for k, v in vals.items() if not (isinstance(v, str) and v.lower().strip(" .,") in STOPVALUES)}
        vals = {k: ([x for x in v if str(x).lower().strip(" .,") not in STOPVALUES] if isinstance(v, list) else v)
                for k, v in vals.items()}
        vals = {k: v for k, v in vals.items() if v != []}
        for k in [k for k in vals if PEOPLE_PARAM.search(k) and NOT_RECIPIENT.search(k) and not (k in {p["name"] for p in params if p["required"]})
                  and not (isinstance(vals[k], str) and EMAIL_RE.search(vals[k]))]:
            del vals[k]          # "from"/"sender" fields are never a person the user names as a recipient
        # pattern entities GLiNER2 tends to miss: #channels, emails, known contacts in memory
        tags = re.findall(r"#([\w-]+)", text)
        for p in params:
            if p["name"] in vals:
                continue
            if tags and re.search(r"channel", p["name"], re.I):
                vals[p["name"]], conf[p["name"]] = tags[-1], 0.9
            elif (p["required"] or PRIMARY_PERSON.search(p["name"])) and PEOPLE_PARAM.search(p["name"]) \
                    and not TEXT_PARAM.search(p["name"]) and not NOT_RECIPIENT.search(p["name"]):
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
                optional_body = (not p["required"]) and v in (None, "", []) and TEXT_PARAM.search(p["name"]) is not None
                if (p["required"] and v in (None, "", [])) or isref or optional_body:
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

    def _valid_hints(self, apps):
        """Catalogue slugs from an optional /plan `apps` list (autocomplete chips). Unknown names are dropped."""
        if not apps:
            return []
        idx = {s.lower(): s for s in self.catalog.app_idx}
        out, seen = [], set()
        for raw in apps:
            if not raw or not isinstance(raw, str):
                continue
            key = appsmod.norm(raw)
            slug = idx.get(key) or idx.get(raw.strip().lower())
            if not slug:
                hits = self.resolver.alias.get(key) or set()
                if len(hits) == 1:
                    slug = next(iter(hits))
            if slug and slug not in seen:
                seen.add(slug)
                out.append(slug)
        return out

    def _reindex_steps(self, task):
        m = {s["id"]: f"s{i + 1}" for i, s in enumerate(task["steps"])}
        if all(a == b for a, b in m.items()):
            return

        def rewrite(v):
            if isinstance(v, str):
                for a, b in m.items():
                    v = v.replace("{{" + a + ".", "{{" + b + ".")
                return v
            if isinstance(v, list):
                return [rewrite(x) for x in v]
            if isinstance(v, dict):
                return {k: rewrite(x) for k, x in v.items()}
            return v

        for s in task["steps"]:
            s["id"] = m[s["id"]]
            s["args"] = rewrite(s.get("args") or {})
            s["deps"] = [m.get(d, d) for d in s.get("deps") or []]

    def _ensure_hint_apps(self, task, text, timer):
        """Must-include apps the user picked in autocomplete: add a step for each one that is not already in the plan,
        but only when a tool of that app actually fits the request (same threshold as a named-app split)."""
        hints = list(getattr(self, "_hint_apps", None) or [])
        if not hints:
            return
        used = {self.index.by_name[s["tool"]]["app"] for s in task["steps"]
                if s.get("tool") and s["tool"] in self.index.by_name}
        added = False
        for app in hints:
            if app in used or app not in self.catalog.app_idx:
                continue
            texts = [(text, False)]
            for s in task["steps"]:
                texts.append((s["text"], s.get("kind") == "trigger"))
            best_sc, best_text, best_trig = -1.0, text, False
            for t, trig in texts:
                ranked = (self.trigger_rank(t, {app}) if trig else self.rank(t, {app})) or []
                sc = ranked[0][1] if ranked else -1.0
                if sc > best_sc:
                    best_sc, best_text, best_trig = sc, t, trig
            if best_sc < SPLIT_THRESHOLD:
                continue
            has_trig = any(s.get("kind") == "trigger" for s in task["steps"])
            make_trig = best_trig or (not has_trig and bool(TRIGGER_LEAD_RE.match(text or "")))
            if make_trig and not has_trig:
                ch = self.choose_trigger(best_text, timer, restrict_apps={app})
            else:
                ch = self.choose_tool(best_text, timer, restrict_apps={app})
                make_trig = False
            if not ch.get("tool"):
                continue
            if make_trig and self.index.by_name[ch["tool"]].get("cls") != "read":
                make_trig = False
            i = 0 if make_trig else len(task["steps"])
            s = {"id": "_hint", "text": best_text, "cond": None, "loop": None,
                 "link": "start" if i == 0 else "seq", "args": {}, "arg_src": {}, "conf": {}, "status": "planned",
                 "ranked": ch["ranked"], "apps": ch["apps"], "tool": ch["tool"], "tie": ch.get("tie")}
            if make_trig:
                s["kind"] = "trigger"
            self.fill_args(s, best_text, timer)
            task["steps"].insert(i, s)
            if i == 0 and task["steps"][1:]:
                task["steps"][1]["link"] = "seq"
            used.add(app)
            added = True
        if added:
            self._reindex_steps(task)

    # ------------------------------------------------------------------ build a task from a request
    def build_task(self, text, timer):
        t0 = time.perf_counter()
        self._unknown = self.unknown_apps(text)
        timer["app_check"] = (time.perf_counter() - t0) * 1000
        segs = self.split(text, timer)
        steps = []
        for i, sg in enumerate(segs):
            s = {"id": f"s{i + 1}", "text": sg["text"], "cond": sg["cond"], "loop": sg["loop"], "link": sg["link"],
                 "args": {}, "arg_src": {}, "conf": {}, "status": "planned"}
            prior, prior_apps = set(), set()
            for q in steps:
                if q.get("tool"):
                    prior |= cardsmod.entity_tokens(self.index.by_name[q["tool"]])
                    prior_apps.add(self.index.by_name[q["tool"]]["app"])
            if sg.get("trigger"):
                s["kind"] = "trigger"
                ch = self.choose_trigger(sg["text"], timer, restrict_apps=sg.get("apps"))
            else:
                ch = self.choose_tool(sg["text"], timer, restrict_apps=sg.get("apps"), prior=prior, prior_apps=prior_apps)
            s["ranked"], s["apps"] = ch["ranked"], ch["apps"]
            s["tool"], s["tie"] = ch["tool"], ch["tie"]
            if ch.get("unavailable"):
                s["unavailable"] = ch["unavailable"]
            if s["tool"]:
                self.fill_args(s, sg["text"], timer)
            steps.append(s)
        task = {"id": _hid(text, time.time()), "request": text, "steps": steps, "status": "open", "pending": None}
        self._ensure_hint_apps(task, text, timer)
        self.rewire(task, timer)
        return task

    def fill_args(self, s, text, timer, only=None, merge=False):
        tool = self.index.by_name[s["tool"]]
        vals, conf = self.extract(text, tool, timer, only=only)
        # optional params need higher confidence than required ones (avoid junk fills)
        req = {p["name"] for p in tool["params"] if p["required"]}
        vals = {k: v for k, v in vals.items() if k in req or conf.get(k, 1) >= 0.6}
        vals = {k: v for k, v in vals.items() if not cardsmod.junk_value(next((p for p in tool["params"] if p["name"] == k), None), v)}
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
            if s.get("unavailable") or (not s["tool"] and s.get("unavailable") is not None):
                return self._unavailable_pending(task)
            if not s["tool"]:
                return {"kind": "no_tool", "step": s["id"]}
            if s.get("tie") and self.cards:
                s["alts"], s["tie"] = s["tie"], None       # card mode: the user can swap the tool on the card instead
            if s.get("tie"):
                return {"kind": "choice", "step": s["id"], "options": s["tie"]}
            if self.cards:
                continue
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
        live = [s for s in task["steps"] if s["status"] != "skipped"]
        if self.cards:
            if not [s for s in live if s["status"] != "done"]:
                return None
            needs = [s for s in live if s["status"] != "done" and tool_kind(self.index.by_name[s["tool"]]) == "write"]
            return {"kind": "cards", "risky": [s["id"] for s in live if self.index.by_name[s["tool"]]["risky"]],
                    "writes": [s["id"] for s in needs]}
        needs = [s for s in live if s["status"] != "done" and tool_kind(self.index.by_name[s["tool"]]) == "write"]
        if len(live) > 1 or needs:
            return {"kind": "approve", "risky": [s["id"] for s in live if self.index.by_name[s["tool"]]["risky"]],
                    "writes": [s["id"] for s in needs]}
        return None

    def _unavailable_pending(self, task):
        """Steps naming an app the catalogue lacks, and which other steps can still run without them."""
        bad = {s["id"] for s in task["steps"] if s.get("unavailable") and s["status"] not in ("done", "skipped")}
        blocked = set(bad)
        changed = True
        while changed:                    # steps that need the output of an unavailable step cannot run either
            changed = False
            for s in task["steps"]:
                if s["id"] not in blocked and set(s.get("deps") or []) & blocked and s["status"] not in ("done", "skipped"):
                    blocked.add(s["id"]); changed = True
        rest = [s["id"] for s in task["steps"] if s["id"] not in blocked and s["status"] not in ("done", "skipped")]
        return {"kind": "unavailable", "step": sorted(bad)[0], "bad": sorted(bad), "blocked": sorted(blocked), "rest": rest}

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
            if tool.get("cls") == "read" or toks & READ_VERBS:
                items = [{"id": f"{app[:3]}_{_hid(hid, i)}", "name": f"{title} ({i + 1})",
                          "url": f"https://{app}.example/sim/{_hid(hid, i)}"} for i in range(3)]
                res = {"items": items, "count": 3, **items[0], "content": f"Simulated content of {title}"}
            elif toks & {"SEND", "REPLY", "FORWARD", "POST", "CREATION"}:
                res = {"id": f"msg_{hid}", "message_id": f"msg_{hid}", "status": "sent (simulated)",
                       "url": f"https://{app}.example/sim/msg_{hid}"}
            elif tool.get("cls") == "delete" or toks & {"DELETE", "TRASH", "ARCHIVE", "REMOVE"}:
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
            if s["status"] in ("done", "skipped"):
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
                if s["status"] == "skipped":
                    lines.append(f"⏭️ skipped “{s['text']}” ({'app not in catalogue' if s.get('unavailable') else 'needed the skipped step'})")
                    continue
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
        if k == "unavailable":
            n = len(self.catalog.apps)
            miss = ", ".join(f"**{u}**" for s in steps for u in (s.get("unavailable") or []) if s["id"] in pend["bad"])
            first = next(x for x in steps if x["id"] == pend["step"])
            msg = (f"I can't do {'that' if len(steps) == 1 else 'step ' + pend['step'][1:]} (“{first['text']}”): {miss} isn't in my tool "
                   f"catalogue ({n:,} apps), so I won't substitute a tool from a different app.")
            if pend["rest"]:
                rest = "; ".join(f"{x['id'][1:]}. “{x['text']}”" for x in steps if x["id"] in pend["rest"])
                msg += f" I can still do the rest: {rest}. Say **yes** (or press the button) to continue with just those, or cancel."
            else:
                msg += " There is nothing else in this request I can do. You can add that app's tools in `data/custom_tools.json`."
            return msg
        if k == "no_tool":
            have = [x for x in steps if x["tool"]]
            ex = ("I can run things like “post 'deploy done' in #eng on slack” or “create a google doc titled Notes, then email the link to joe”. "
                  "If you're describing something to set up rather than do right now, try the step-card interface (?ui=cards).")
            if have:
                return (f"I found tools for {len(have)} of the {len(steps)} parts of your request, but nothing in my catalogue fits the rest, "
                        f"so I haven't started anything. {ex}")
            req = task["request"] if len(task["request"]) <= 160 else task["request"][:157].rstrip() + "…"
            return f"I don't have a connected tool that fits your request (“{req}”). {ex}"
        if k == "workflow":
            w = task["wf"]
            lines = []
            for i, s in enumerate(steps):
                tl = self.index.by_name[s["tool"]]
                lines.append(f"{i + 1}. **{tl.get('title') or tl['name']}** ({tl['app']}), for “{s['text']}”")
            msg = "That sounds like a workflow to set up. Here is a plan:\n" + "\n".join(lines)
            if w["dropped"]:
                msg += "\n\nLeft out, because no tool in my catalogue fits: " + "; ".join(f"“{d}”" for d in w["dropped"]) + "."
            if w["notes"]:
                msg += "\n\nNot turned into steps (a detail, or something I couldn't match to a tool): " + "; ".join(f"“{d}”" for d in w["notes"]) + "."
            if w["inputs"]:
                msg += "\n\nYou'll supply: " + ", ".join(w["inputs"]) + "."
            return msg + "\n\nPress **Use this plan** to fill in each step, or **Edit** to swap, remove or add steps."
        if k == "choice":
            a, b = pend["options"]
            return f"Do you mean **{a}** or **{b}**? (pick one)"
        if k == "contact":
            return f"What's {pend['name'].capitalize()}'s email address? (I'll remember it.)"
        if k == "value":
            nm = pend["param"].replace("_", " ")
            return f"What should I use for **{nm}**? ({pend['desc']})"
        if k == "cards":
            n = len([s for s in steps if s["status"] != "skipped"])
            warn = " ⚠️ Includes a risky action." if pend["risky"] else ""
            return (f"Here's your plan as {n} step card{'s' if n != 1 else ''} (dry run).{warn} Red fields still need a value; "
                    "grey “auto” ones I filled in for you. Edit them in the cards or tell me what to change.")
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
            if p.get("kind") in ("approve", "choice", "workflow") or (p.get("kind") == "unavailable" and p.get("rest")):
                allowed |= {"yes"}
        return allowed

    def handle(self, raw, hint_apps=None):
        timer, dbg = {}, {"input": raw}
        T = time.perf_counter()
        self._hint_apps = self._valid_hints(hint_apps)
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
            if not r or r[0][1] < SPLIT_THRESHOLD + 10:
                turn = "answer"
        timer["turn_type"] = (time.perf_counter() - t0) * 1000
        dbg["turn_type"] = turn
        dbg["turn_scores"] = [(k, round(v, 2)) for k, v in ranked[:4]]
        dbg["allowed"] = sorted(allowed)
        reply = self._dispatch(turn, text, timer, dbg)
        self._housekeeping()
        timer["total"] = (time.perf_counter() - T) * 1000
        self._snapshot(dbg, timer)
        self.history.append(("user", raw, None))
        self.history.append(("assistant", reply, dbg))
        return reply, dbg

    def _housekeeping(self):
        """Keep a long session small: bounded per-session caches and history, freed heap pages returned to the OS."""
        for cache in (self._rank_cache, self.__dict__.get("_adj_cache")):
            if cache is not None and len(cache) > 300:
                cache.clear()
        if len(self.tasks) > 20:
            del self.tasks[:len(self.tasks) - 20]
        if len(self.history) > 120:
            del self.history[:len(self.history) - 120]
        self._n_req = getattr(self, "_n_req", 0) + 1
        models.trim_memory(collect=self._n_req % 5 == 0)

    def act(self, action, idx=None, arg=None):
        """Button actions from the UI: approve / cancel / choose."""
        timer, dbg = {}, {"input": f"[{action}{'' if idx is None else ' ' + str(idx + 1)}]", "turn_type": "button"}
        T = time.perf_counter()
        if action == "skip":
            reply = self.approve(typed=False, timer=timer)
        elif action == "approve":
            reply = self.approve(typed=False, timer=timer)
        elif action == "cancel":
            reply = self.cancel()
        elif action == "run":
            reply = self.run_cards(timer)
        elif action == "wf_accept":
            reply = self.wf_accept(timer)
        elif action == "wf_remove":
            reply = self.wf_remove(idx, timer)
        elif action == "wf_add":
            reply = self.wf_add(arg, timer)
        else:
            reply = self.choose(idx, timer)
        self._housekeeping()
        timer["total"] = (time.perf_counter() - T) * 1000
        self._snapshot(dbg, timer)
        label = {"approve": "✅ Approve", "cancel": "✖ Cancel", "run": "▶ Run (dry run)", "wf_accept": "✅ Use this plan",
                 "wf_remove": "✖ Removed a step", "wf_add": f"➕ Add a step: {arg}"}.get(action, f"Picked option {0 if idx is None else idx + 1}")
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
        if self.cards and task["status"] == "open":
            self.rev += 1
            cardsmod.prepare(self, task)
        if task.get("wf") and not task["wf"]["accepted"] and task["status"] == "open":
            task["pending"] = {"kind": "workflow"}          # a proposal: nothing is asked or run until the user takes the plan
            return self.reply_for(task, task["pending"])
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
        if self.cards and self.workflow:
            wf = self.propose_workflow(text2, task, timer)
            if wf:
                dbg["workflow"] = {"clauses": [s["text"] for s in wf["steps"]], "dropped": wf["wf"]["dropped"], "notes": wf["wf"]["notes"]}
                task = wf
        self.tasks.append(task)
        return self._advance(task, timer)

    # ------------------------------------------------------------------ vague request -> proposed workflow
    def propose_workflow(self, text, task, timer):
        """Only called with the task the normal path just built. Returns a replacement workflow task, or None (= keep the normal answer)
        unless the sentence describes a capability/goal AND the normal answer would be "no tool" or low confidence."""
        cap = wfmod.split_capability(text)
        if not cap:
            return None
        steps = task["steps"]
        if any(s.get("unavailable") for s in steps):
            return None
        weak = [s for s in steps if not s["tool"]] + [s for s in steps if s["tool"] and s.get("ranked") and s["ranked"][0][1] < WF_LOW_CONF]
        if not weak:
            return None
        kind, subject, body = cap

        def first_verb(x):
            return next((w for w in re.findall(r"[a-z']+", x.lower()) if request_class(w)), None)

        cl, notes = wfmod.clauses(body, lambda x: request_class(x) is not None, first_verb)
        items, dropped = [], []
        for c in cl:
            best = None
            for q in dict.fromkeys([c] + ([f"{c} {subject}"] if subject else [])):
                ch = self.choose_tool(q, timer)
                if ch.get("unavailable") or not ch["tool"]:
                    continue
                sc = ch["ranked"][0][1]
                if best is None or sc > best[0]:
                    best = (sc, ch)
            if best is None:
                dropped.append(c)
                continue
            ch = best[1]
            if any(it["tool"] == ch["tool"] for it in items):
                continue
            items.append({"clause": c, "tool": ch["tool"], "ch": ch})
        if len(items) < WF_MIN_STEPS:
            return None
        items = wfmod.order_steps(self, items)
        new = []
        for i, it in enumerate(items):
            ch = it["ch"]
            s = {"id": f"s{i + 1}", "text": it["clause"], "cond": None, "loop": None, "link": "then", "args": {}, "arg_src": {}, "conf": {},
                 "status": "planned", "ranked": ch["ranked"], "apps": ch["apps"], "tool": it["tool"], "tie": None, "ft_done": True}
            self.fill_args(s, it["clause"], timer)
            new.append(s)
        wf = {"task": task["id"], "accepted": False, "dropped": dropped, "notes": notes, "subject": subject,
              "inputs": sorted({w for it in items for w in wfmod.inputs_named(it["clause"]) if not any(
                  w.split()[0] in cardsmod.entity_tokens(self.index.by_name[o["tool"]]) for o in items)})}
        out = {"id": _hid(text, time.time()), "request": text, "steps": new, "status": "open", "pending": None, "wf": wf}
        self.rewire(out, timer)
        return out

    def wf_accept(self, timer=None):
        timer = timer if timer is not None else {}
        t = self.active
        if not t or not t.get("wf") or t["wf"]["accepted"] or t["status"] != "open":
            return "There's no workflow plan waiting."
        t["wf"]["accepted"] = True
        r = self._advance(t, timer)
        return "Plan accepted. " + r

    def wf_remove(self, idx, timer=None):
        timer = timer if timer is not None else {}
        t = self.active
        if not t or not t.get("wf") or t["wf"]["accepted"] or not (0 <= idx < len(t["steps"])):
            return "There's no workflow plan to edit."
        gone = t["steps"].pop(idx)
        t["wf"]["dropped"].append(gone["text"])
        if not t["steps"]:
            t["status"], t["pending"] = "cancelled", None
            return "Okay, the plan is empty so I cancelled it."
        for s in t["steps"]:
            s["args"] = {k: v for k, v in s["args"].items() if not (isinstance(v, str) and f"{{{{{gone['id']}." in v)}
        self.rewire(t, timer)
        return self._advance(t, timer)

    def wf_add(self, text, timer=None):
        timer = timer if timer is not None else {}
        t = self.active
        text = (text or "").strip()
        if not t or not t.get("wf") or t["wf"]["accepted"] or not text:
            return "There's no workflow plan to edit."
        text, _ = self.ac.correct(text)
        self._unknown = self.unknown_apps(text)
        ch = self.choose_tool(text, timer)
        if ch.get("unavailable") or not ch["tool"]:
            return "I couldn't find a tool for that step, so the plan is unchanged."
        sid = f"s{max(int(s['id'][1:]) for s in t['steps']) + 1}"
        s = {"id": sid, "text": text, "cond": None, "loop": None, "link": "then", "args": {}, "arg_src": {}, "conf": {}, "status": "planned",
             "ranked": ch["ranked"], "apps": ch["apps"], "tool": ch["tool"], "tie": None, "ft_done": True}
        self.fill_args(s, text, timer)
        t["steps"].append(s)
        self.rewire(t, timer)
        return self._advance(t, timer)

    def approve(self, typed=False, timer=None):
        timer = timer if timer is not None else {}
        t = self.active
        if not t or t["status"] != "open" or not t.get("pending"):
            return "There's nothing waiting for approval."
        p = t["pending"]
        if p["kind"] == "choice":
            return "Please pick one of the options."
        if p["kind"] == "unavailable":
            return self.skip_unavailable(timer) if p["rest"] else self.reply_for(t, p)
        if p["kind"] == "workflow":
            return self.wf_accept(timer)
        if p["kind"] == "cards":
            return "Use the **Run** button on the cards once the red fields are filled (nothing runs from a typed yes)."
        if p["kind"] != "approve":
            return self.reply_for(t, p)
        if typed and p["kind"] == "approve" and (p["risky"] or p["writes"]):
            # safety: a typed "yes" is classified by a model and can be wrong; writes need the explicit button
            return "This plan changes something, so please press the **Approve** button to run it (dry run)."
        self.execute(t, timer)
        t["pending"] = None
        return self.reply_for(t, None)

    def skip_unavailable(self, timer):
        t = self.active
        for s in t["steps"]:
            if s["id"] in t["pending"]["blocked"]:
                s["status"] = "skipped"
        return self._advance(t, timer)

    # ------------------------------------------------------------------ step-card UI helpers
    def run_cards(self, timer=None):
        timer = timer if timer is not None else {}
        t = self.active
        if not t or t["status"] != "open" or not t.get("pending") or t["pending"]["kind"] != "cards":
            return "There's nothing to run."
        bad = [(s["id"], n) for s in t["steps"] if s["tool"] and s["status"] not in ("done", "skipped")
               for n, (st, _) in cardsmod.validate_step(self, s).items() if st != "ok"]
        if bad:
            return f"Not yet: {bad[0][1].replace('_', ' ')} (step {bad[0][0][1:]}) still needs a valid value."
        for s in t["steps"]:
            if s["tool"] and s["status"] not in ("done", "skipped"):
                for f in cardsmod.build_fields(self.index.by_name[s["tool"]], self):
                    if f["required"] and cardsmod._empty(s["args"].get(f["name"])) and f["default"] is not None:
                        s["args"][f["name"]] = f["default"]
        self.execute(t, timer)
        t["pending"] = None
        return self.reply_for(t, None)

    def swap_tool(self, sid, tool_name):
        """Card UI: use another tool for a step; keeps values for parameters the new tool also has."""
        t = self.active
        timer = {}
        s = next(x for x in t["steps"] if x["id"] == sid)
        s["tool"], s["tie"] = tool_name, None
        s["auto"], s["unresolved"], s["ft_done"] = {}, {}, False
        s["status"], s["result"], s["final_args"] = "planned", None, None
        self.fill_args(s, s["text"], timer, merge=True)
        self.rewire(t, timer)
        self._advance(t, timer)

    def set_arg(self, sid, name, value, src="you edited"):
        """Card UI: a widget changed. Does not bump rev (widgets keep their own state)."""
        t = self.active
        s = next(x for x in t["steps"] if x["id"] == sid)
        was_bound = cardsmod.is_bound(s["args"].get(name))
        if value is None or value == "" or value == []:
            s["args"].pop(name, None)
            s["arg_src"].pop(name, None)
            if was_bound:
                s.setdefault("nobind", []).append(name)      # the user unlinked it: do not re-suggest the same link
        else:
            s["args"][name] = value
            s["arg_src"][name] = src
        s.setdefault("auto", {}).pop(name, None)
        cardsmod.refresh_deps(t)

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
        named_by = {}
        if self.cards:         # "change the caption to X": only touch parameters the sentence names, if it names any
            named_by = {s["id"]: cardsmod.named_params(self.index.by_name[s["tool"]], text2) for s in t["steps"] if s["tool"]}
        any_named = any(named_by.values())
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
            if self.cards:
                direct = cardsmod.direct_edit(text2, tool)
                if direct:
                    dn, _ = self.normalise(tool, direct, timer, s)
                    norm = {**norm, **dn}
                norm = cardsmod.scope_edit(tool, norm, named_by.get(s["id"]) if any_named else None)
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
