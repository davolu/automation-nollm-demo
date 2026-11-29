"""App-name resolution derived from the catalogue itself (no per-app code).

Aliases come from toolkit metadata (display name, slug, slug without underscores, site name from app_url) plus the
optional hand-editable data/app_aliases.json ({"slug": ["alias", ...]}). Single-word aliases that are also very common
English words ("drive", "calendar", "task") only count as an app mention right after a preposition ("on drive",
"to calendar"), so ordinary sentences are not hijacked.
Unknown apps: GLiNER2 finds software/app/website entities in the request; one that matches no alias and is not an
ordinary English word is reported as "not in the catalogue".
"""
from __future__ import annotations

import json, os, re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
COMMON_COUNT = 2e7                  # single-word alias with a dictionary frequency above this needs a preposition cue
CUES = {"on", "in", "into", "onto", "via", "using", "through", "with", "to", "from", "at", "within", "inside"}
APP_LABEL = "software app, website or online service"
APP_ENTITY_CONF = 0.8

_EN = {}


def en_counts():
    if not _EN:
        import symspellpy
        p = os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt")
        for line in open(p):
            w, c = line.split()
            _EN[w] = int(c)
    return _EN


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


PREPS = {"on", "in", "via", "using", "with", "through", "to", "into", "from", "within", "at", "inside", "by"}
OBJECT_NOUNS = {"link", "links", "url", "urls", "video", "videos", "file", "files", "doc", "docs", "document", "documents", "image", "images",
                "audio", "clip", "clips", "recording", "summary", "report", "thumbnail", "id", "output", "result", "results", "post", "posts"}


class AppResolver:
    def __init__(self, apps):
        self.alias = {}                       # normalised alias -> set(slug)
        en = en_counts()
        extra = {}
        p = DATA / "app_aliases.json"
        if p.exists():
            extra = json.loads(p.read_text())
        urls = {}
        for a in apps:
            forms = {a["name"], a["slug"], a["slug"].replace("_", " "), a["slug"].replace("_", ""), a["name"].replace(" ", "")} \
                | set(extra.get(a["slug"], []))
            for f in forms:
                k = norm(f)
                if len(k.replace(" ", "")) >= 3 and not k.replace(" ", "").isdigit():
                    self.alias.setdefault(k, set()).add(a["slug"])
            u = norm(a.get("url") or "")
            if len(u) >= 3:
                urls.setdefault(u, set()).add(a["slug"])
        for u, sl in urls.items():          # site-name aliases only when they identify exactly one app ("google" does not)
            if len(sl) == 1 and u not in self.alias:
                self.alias[u] = set(sl)
        self.weak = {k for k in self.alias if " " not in k and en.get(k, 0) >= COMMON_COUNT}
        self.words = {w for k in self.alias for w in k.split()}
        self.maxn = max(len(k.split()) for k in self.alias)
        self.slugs = {a["slug"] for a in apps}
        # variants / bundles are kept out of default retrieval so they do not duplicate their base apps:
        #   "X_mcp" when "X" exists; any app whose own description names >= 3 other apps ("Google Super ... Drive, Calendar, Gmail")
        self.variants = {s for s in self.slugs if s.endswith("_mcp") and s[:-4] in self.slugs}
        self.bundles = set()

    def detect(self, text, verify=None, spans=None):
        """Slugs of apps the user named (set). A single-word alias that is also a common English word ("monday", "drive")
        needs a preposition before it AND, when `verify` is given, the context check verify(alias) -> bool (the entity
        model must label that word as a software app, not a date/place/thing)."""
        toks = re.findall(r"[a-z0-9]+", text.lower())
        found, i = set(), 0
        while i < len(toks):
            hit = None
            for n in range(min(self.maxn, len(toks) - i), 0, -1):
                k = " ".join(toks[i:i + n])
                if k in self.alias and len(self.alias[k]) <= 6:
                    if k in self.weak and (i == 0 or toks[i - 1] not in CUES or (verify is not None and not verify(k))):
                        continue
                    hit = n
                    found |= self.alias[k]
                    if spans is not None:
                        spans.append((set(self.alias[k]), i, n))
                    break
            i += hit or 1
        found = {x for x in found if not (x in self.variants and x[:-4] in found)}   # "canva" must not also pull "canva_mcp"
        if len(found) > 1:
            found = {x for x in found if x not in getattr(self, "bundles", set())} or found
        return found

    def detect_target(self, text, verify=None):
        """Like detect, but an app named only as a describer of an object ("post the YouTube link in #x on Slack": YouTube describes
        the link) is dropped when another app is named as the place the action happens (preposition + app)."""
        spans = []
        found = self.detect(text, verify, spans)
        if len(found) < 2:
            return found
        toks = re.findall(r"[a-z0-9]+", text.lower())
        cued, desc = set(), set()
        for slugs, i, n in spans:
            before = toks[max(0, i - 2):i]
            after = toks[i + n] if i + n < len(toks) else ""
            if any(w in PREPS for w in before):
                cued |= slugs
            elif after in OBJECT_NOUNS:
                desc |= slugs
        desc -= cued
        if cued and desc and (found - desc):
            return found - desc
        return found

    def is_alias_word(self, w):
        return w in self.words


def search_apps(apps, q, limit=8, alias=None, variants=None):
    """Lightweight catalogue autocomplete: toolkit slugs whose name, slug or alias starts with / contains q.
    Nothing is hardcoded per app. `apps` is the catalogue's app list (slug, name)."""
    qn = norm(q)
    if not qn:
        return []
    limit = max(1, min(int(limit or 8), 20))
    variants = variants or set()
    by_slug = {a["slug"]: a for a in apps}
    # alias -> slugs, for prefix matches against aliases too
    alias = alias or {}
    scores = {}
    def bump(slug, sc):
        if slug in by_slug:
            scores[slug] = max(scores.get(slug, -1), sc)

    for a in apps:
        slug, name = a["slug"], a["name"]
        forms = [norm(name), norm(slug), norm(slug.replace("_", " ")), norm((name or "").replace(" ", ""))]
        for f in forms:
            if not f:
                continue
            if f == qn:
                bump(slug, 100)
            elif f.startswith(qn):
                bump(slug, 80 - min(len(f), 40) * 0.2)
            elif qn in f:
                bump(slug, 35 - min(f.find(qn), 20) * 0.3)
    for form, slugs in alias.items():
        if not form:
            continue
        hit = None
        if form == qn:
            hit = 90
        elif form.startswith(qn):
            hit = 70 - min(len(form), 40) * 0.2
        elif qn in form:
            hit = 25
        if hit is not None:
            for slug in slugs:
                bump(slug, hit)
    ranked = sorted(scores.items(), key=lambda kv: (-(kv[1] - (5 if kv[0] in variants else 0)), by_slug[kv[0]]["name"].lower()))
    # prefer a base app over its _mcp / bundle variant when both matched
    out = []
    for slug, _ in ranked:
        base = slug[:-4] if slug.endswith("_mcp") else slug
        if slug in variants and base in scores:
            continue
        a = by_slug[slug]
        out.append({"slug": slug, "name": a["name"], "logo": f"https://logos.composio.dev/api/{slug}"})
        if len(out) >= limit:
            break
    return out
