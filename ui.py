"""Declarative UI pieces for the chat-style planner (A2UI-like: the server describes small UI parts, the client draws them).

Everything is derived from the task the engine built and from each tool's own Composio schema (parameter names, types,
descriptions, enums, defaults). Nothing here is specific to one app, tool or sentence. DRY RUN: nothing is executed.

Pieces (in order): summary, trigger (if any), question* (missing required inputs, by step), optional_fields* (per step), action_card.
"""
from __future__ import annotations

import json, re

import cards as C

BIND_ANY = re.compile(r"\{\{(s\d+)\.(\w+)\}\}")
UI_VAR = re.compile(r"(?<!\{)\{(trigger|s\d+)\.(\w+)\}(?!\})")
MESSAGE_WORDS = {"text", "body", "message", "markdown", "content", "caption", "comment", "html", "reply", "prompt", "bio"}
TITLE_WORDS = {"title", "name", "subject", "summary", "headline"}
DESC_WORDS = {"description", "desc", "notes", "note", "details"}
PEOPLE_WORDS = {"to", "recipient", "recipients", "email", "emails", "attendee", "attendees", "invitee", "invitees", "assignee", "assignees"}
SKIP_TOKENS = {"id", "ids", "uuid", "the", "a", "an"}
EITHER_RE = re.compile(r"\beither\s+`?([a-z][a-z0-9_]*)`?\s+or\s+`?([a-z][a-z0-9_]*)`?\s+(?:must|is required|should|has to)\b", re.I)
# record fields a read result commonly carries, found by scanning the tool's own description and parameter descriptions
FIELD_VOCAB = [
    ("sender", r"\b(from|sender|sent by)\b"), ("subject", r"\bsubject\b"), ("body", r"\b(body|message text|plain text|snippet)\b"),
    ("attachments", r"\battach(ment|ments|ed)?\b"), ("title", r"\btitle\b"), ("name", r"\bname\b"), ("email", r"\bemail address\b"),
    ("amount", r"\b(amount|total|price)\b"), ("status", r"\bstatus\b"), ("date", r"\b(date|received|created at|timestamp)\b"),
    ("text", r"\btext\b"),
]


# --------------------------------------------------------------------------------------------- helpers
def app_info(A, tool):
    a = A.catalog.apps[A.catalog.app_idx[tool["app"]]]
    logo = None if tool["app"] in getattr(A.catalog, "custom_apps", set()) else f"https://logos.composio.dev/api/{tool['app']}"
    return {"slug": a["slug"], "name": a["name"], "logo": logo}


def _noun(field_name):
    t = [w for w in C.toks(field_name) if w not in SKIP_TOKENS]
    return " ".join(t) if t else C.humanize(field_name).lower()


def _first_sentence(desc, n=160):
    d = re.sub(r"`", "", (desc or "")).strip()
    m = re.match(r"(.+?[.!?])(\s|$)", d)
    d = m.group(1) if m else d
    return d if len(d) <= n else d[:n - 1].rsplit(" ", 1)[0] + "…"


def names_other_thing(f, tool):
    """'sheet_name' on a create-row tool names WHERE it goes (another object), not the title of what is made."""
    t = C.toks(f["name"])
    other = {C.sing(w) for w in t if w not in TITLE_WORDS}
    return bool(set(t) & TITLE_WORDS) and bool(other) and not (other & C.entity_tokens(tool))


def plain_label(f, tool):
    """Plain-language question for a field, from its name, type and description (no per-app table)."""
    name, kind = f["name"], f["kind"]
    nt = set(C.toks(name))
    obj = C.object_head(tool) or "item"
    if kind == "id" or C.id_only(next((p for p in tool["params"] if p["name"] == name), None)):
        noun = _noun(name)
        return f"Which {noun}?"
    if kind == "email" or nt & PEOPLE_WORDS:
        if nt & {"cc"}:
            return "Who should be copied (cc)?"
        if nt & {"bcc"}:
            return "Who should be blind-copied (bcc)?"
        if nt & {"assignee", "assignees"}:
            return "Who should it be assigned to?"
        if nt & {"attendee", "attendees", "invitee", "invitees"}:
            return "Who should be invited?"
        return "Who should receive it?"
    if kind == "datetime":
        if nt & {"start"}:
            return "When does it start?"
        if nt & {"end"}:
            return "When does it end?"
        if nt & {"due", "deadline"}:
            return "When is it due?"
        return f"When ({_noun(name)})?"
    if nt & MESSAGE_WORDS and kind in ("text", "textarea", "array"):
        what = obj if obj not in ("item", "row", "event", "task") else "message"
        return f"What should the {what} say?"
    if nt & {"subject"}:
        return "What's the subject line?"
    if nt & TITLE_WORDS and kind in ("text", "textarea"):
        other = [w for w in C.toks(name) if w not in TITLE_WORDS]
        if other and names_other_thing(f, tool):
            return f"Which {' '.join(other)}?"
        return f"What should the {obj} be called?"
    if nt & DESC_WORDS:
        return "Any description or notes?"
    if kind == "bool":
        return f"{C.humanize(name)}?"
    if kind in ("int", "num"):
        if nt & {"max", "limit", "count", "number", "results", "size"}:
            return f"How many ({_noun(name)})?"
        return f"What {_noun(name)}?"
    if kind in ("select", "multiselect"):
        return f"Which {_noun(name)}?"
    if kind == "json":
        return f"What are the {obj} details?" if set(C.toks(name)) & {"data", "details", "detail", "body", "payload", "fields", "properties"} \
            else f"What {_noun(name)} should it use?"
    return f"What {_noun(name)}?"


def q_kind(f, tool=None):
    k = f["kind"]
    if tool is not None and names_other_thing(f, tool):
        return "text"
    if k in ("select", "multiselect"):
        return "choice"
    if k == "datetime":
        return "date"
    if k in ("int", "num", "array_num"):
        return "number"
    if k == "bool":
        return "boolean"
    if k == "json":
        return "object" if C.important_props(f.get("props") or []) else "text_with_variables"
    if k == "textarea" or (k == "text" and set(C.toks(f["name"])) & (MESSAGE_WORDS | TITLE_WORDS | DESC_WORDS)):
        return "text_with_variables"
    return "text"


def var_token(sid, field, trigger_id):
    return "{" + ("trigger" if sid == trigger_id else sid) + "." + field + "}"


def to_binding(value, trigger_id):
    """UI variable tokens ({trigger.sender}, {s2.url}) -> the engine's binding form ({{s1.sender}})."""
    if not isinstance(value, str):
        return value
    return UI_VAR.sub(lambda m: "{{" + (trigger_id if m.group(1) == "trigger" else m.group(1)) + "." + m.group(2) + "}}", value)


def to_ui(value, trigger_id):
    if isinstance(value, list):
        return [to_ui(x, trigger_id) for x in value]
    if isinstance(value, dict):
        return {k: to_ui(v, trigger_id) for k, v in value.items()}
    if not isinstance(value, str):
        return value
    return BIND_ANY.sub(lambda m: var_token(m.group(1), m.group(2), trigger_id), value)


def trigger_id_of(task):
    s = next((x for x in task["steps"] if x.get("kind") == "trigger"), None)
    return s["id"] if s else None


def step_outputs(A, s, trigger_id):
    """Output variables of a step. The catalogue has no response schemas, so this is a guess from the tool itself: every result has an id and
    a link; a read tool's records carry the fields its own description/parameters talk about; a write tool returns what it was given a name for."""
    if not s.get("tool"):
        return []
    tool = A.index.by_name[s["tool"]]
    ent = C.object_head(tool) or "item"
    out = [("id", f"{ent} id"), ("url", f"link to the {ent}")]
    if tool.get("cls") == "read":
        blob = " ".join([tool.get("desc") or ""] + [(p.get("desc") or "") + " " + p["name"].replace("_", " ") for p in tool["params"]]
                        + [s.get("text") or ""]).lower()
        for name, rx in FIELD_VOCAB:
            if re.search(rx, blob) and name not in dict(out):
                out.append((name, f"{name} of the {ent}"))
        out.append(("content", f"text content of the {ent}"))
    else:
        for p in tool["params"]:
            nt = set(C.toks(p["name"]))
            if nt & TITLE_WORDS and "name" not in dict(out):
                out.append(("name", f"name of the new {ent}"))
    return [{"token": var_token(s["id"], f, trigger_id), "field": f, "label": lbl, "step_id": s["id"]} for f, lbl in out]


def upstream_vars(A, task, j, trigger_id):
    res = []
    for i in range(j):
        p = task["steps"][i]
        if p.get("tool") and p["status"] != "skipped":
            res += step_outputs(A, p, trigger_id)
    return res


def suggest_template(A, task, j, f, trigger_id):
    """A starting value for a missing text field, built only from upstream variables (the user taps ✓ or edits it)."""
    ups = upstream_vars(A, task, j, trigger_id)
    if not ups:
        return None
    have = {(v["step_id"], v["field"]): v["token"] for v in ups}
    nt = set(C.toks(f["name"]))
    trig = task["steps"][[x["id"] for x in task["steps"]].index(trigger_id)] if trigger_id else None
    src = trigger_id or next((v["step_id"] for v in reversed(ups)), None)
    tok = lambda fld: have.get((src, fld))
    ent = C.object_head(A.index.by_name[trig["tool"]]) if trig else (C.object_head(A.index.by_name[task["steps"][j - 1]["tool"]]) if j else "item")
    title = tok("subject") or tok("title") or tok("name")
    if nt & TITLE_WORDS:
        return title or tok("id")
    if nt & DESC_WORDS:
        parts = [x for x in (title, tok("body") or tok("content"), tok("url")) if x]
        return "\n".join(parts) or None
    if nt & MESSAGE_WORDS or f["kind"] == "textarea":
        s = f"New {ent or 'item'}"
        if tok("sender"):
            s += f" from {tok('sender')}"
        if title:
            s += f": {title}"
        if tok("url") and not trig:
            s += f" {tok('url')}"
        return s
    return None


def _field_value_ui(v, trigger_id):
    return to_ui(v, trigger_id)


def _content_field(A, s, tool, fields):
    """A write tool whose schema marks no message/text field as required may still need one ("Provide exactly one content mode: ..."). The
    optional text field that is semantically closest to 'message body to send' is then asked for, if nothing like it is filled."""
    if C.tool_writes(tool) is False or tool.get("cls") not in ("create",):
        return None
    if any(f["required"] and f["kind"] == "textarea" for f in fields):
        return None
    cand = [f for f in fields if not f["required"] and f["kind"] == "textarea" and set(C.toks(f["name"])) & MESSAGE_WORDS]
    if not cand or any(not C._empty(s["args"].get(f["name"])) for f in fields if f["kind"] == "textarea"):
        return None
    sc = C._anchor_scores(cand)
    i = max(range(len(cand)), key=lambda k: sc[k])
    return cand[i] if sc[i] >= 0.6 else None


def missing_fields(A, s):
    """(field dict, reason) for every input of a step the user still has to give: required fields that are empty or invalid, one member of an
    unsatisfied at-least-one group, and a message field a send/post tool needs."""
    tool = A.index.by_name[s["tool"]]
    fields = C.build_fields(tool, A)
    by = {f["name"]: f for f in fields}
    v = C.validate_step(A, s)
    out, seen = [], set()
    for f in fields:
        st = v.get(f["name"], ("ok",))[0]
        if f["required"] and st != "ok":
            out.append((f, "required"))
            seen.add(f["name"])
    groups = list(C.anyof_groups(tool))
    for p in tool["params"]:
        m = EITHER_RE.search(p.get("desc") or "")
        if m and m.group(1) in by and m.group(2) in by:
            g = [m.group(1), m.group(2)]
            if g not in groups and g[::-1] not in groups:
                groups.append(g)
    for g in groups:
        if not any(not C._empty(s["args"].get(n)) for n in g) and not seen & set(g):
            f = by.get(g[0])
            pref = [by[n] for n in g if n in by and by[n]["kind"] in ("email", "textarea", "text") and not C.id_only(next(
                (p for p in tool["params"] if p["name"] == n), None))] or [by[n] for n in g if n in by and by[n]["kind"] in ("email", "textarea", "text")]
            f = pref[0] if pref else f
            if f:
                out.append((f, "one_of:" + ",".join(g)))
                seen.add(f["name"])
    cf = _content_field(A, s, tool, fields)
    if cf is not None and cf["name"] not in seen:
        out.append((cf, "content"))
    return out


# --------------------------------------------------------------------------------------------- pieces
def build(A, task):
    if not task:
        return []
    steps = task["steps"]
    tid = trigger_id_of(task)
    live = [s for s in steps if s["status"] != "skipped"]
    pieces, questions, strip, optional = [], [], [], []
    miss_by = {}
    for j, s in enumerate(steps):
        if s["status"] == "skipped":
            strip.append({"step_id": s["id"], "kind": s.get("kind", "action"), "status": "skipped", "text": s["text"]})
            continue
        if not s.get("tool"):
            strip.append({"step_id": s["id"], "kind": s.get("kind", "action"), "status": "no_tool", "text": s["text"], "app": None})
            continue
        tool = A.index.by_name[s["tool"]]
        miss = missing_fields(A, s)
        miss_by[s["id"]] = miss
        strip.append({"step_id": s["id"], "kind": s.get("kind", "action"), "app": app_info(A, tool), "tool": s["tool"],
                      "title": tool.get("title") or C.humanize(s["tool"]), "text": s["text"],
                      "status": "needs_input" if miss else "complete", "changes_things": C.tool_writes(tool),
                      "depends_on": list(s.get("deps") or [])})
        ups = upstream_vars(A, task, j, tid)
        for f, why in miss:
            qk = q_kind(f, tool)
            q = {"type": "question", "id": f"{s['id']}.{f['name']}", "step_id": s["id"], "field": f["name"], "kind": qk,
                 "label": plain_label(f, tool), "help": _first_sentence(f["desc"]), "required": why == "required" or why.startswith("one_of"),
                 "reason": why, "app": app_info(A, tool)["name"], "suggestion": None, "options": None, "variables": None,
                 "current": _field_value_ui(s["args"].get(f["name"]), tid)}
            if f.get("enum"):
                q["options"] = [{"value": e, "label": C.humanize(str(e))} for e in f["enum"]]
                q["kind"] = "choice"
            elif f["kind"] == "multiselect" and (f.get("item") or {}).get("enum"):
                q["options"] = [{"value": e, "label": C.humanize(str(e))} for e in f["item"]["enum"]]
            if qk in ("text_with_variables", "object"):
                q["variables"] = ups
                if f["kind"] == "json":
                    q.update(object_question(A, task, j, s, f, tool, tid, ups))
                else:
                    q["suggestion"] = suggest_template(A, task, j, f, tid)
            elif f["kind"] in ("text", "select") and C.example_for(f) is not None and not C.id_only(next(
                    (p for p in tool["params"] if p["name"] == f["name"]), None)):
                q["suggestion"] = C.example_for(f)
            elif f.get("default") is not None:
                q["suggestion"] = f["default"]
            if f.get("list_tool"):
                q["picker"] = {"list_tool": f["list_tool"], "note": "options come from this tool once the app is connected"}
            questions.append(q)
        asked = {f["name"] for f, _ in miss}
        opt = []
        for f in C.build_fields(tool, A):
            if f["required"] or f["name"] in asked:
                continue
            o = {"field": f["name"], "label": plain_label(f, tool), "kind": q_kind(f, tool), "type": f["type"], "help": _first_sentence(f["desc"]),
                 "default": f.get("default"), "options": [{"value": e, "label": C.humanize(str(e))} for e in (f.get("enum") or [])] or None,
                 "value": _field_value_ui(s["args"].get(f["name"]), tid),
                 "source": (s.get("arg_src") or {}).get(f["name"]) if f["name"] in s["args"] else None}
            if f["kind"] == "json":
                o.update(object_question(A, task, j, s, f, tool, tid, ups))
            opt.append(o)
        if opt:
            optional.append({"type": "optional_fields", "step_id": s["id"], "app": app_info(A, tool)["name"], "title": "More options",
                             "count": len(opt), "fields": opt})
    n_trig = sum(1 for s in live if s.get("kind") == "trigger")
    n_act = len([s for s in live if s.get("kind") != "trigger"])
    pieces.append({"type": "summary", "text": (f"{n_trig} trigger and " if n_trig else "") + f"{n_act} action{'s' if n_act != 1 else ''}",
                   "trigger_count": n_trig, "action_count": n_act, "complete": not questions, "steps": strip})
    if tid:
        s = next(x for x in steps if x["id"] == tid)
        if s.get("tool") and s["status"] != "skipped":
            tool = A.index.by_name[s["tool"]]
            pieces.append({"type": "trigger", "step_id": tid, "text": "When " + s["text"].rstrip(" .,"), "app": app_info(A, tool),
                           "tool": s["tool"], "title": tool.get("title") or C.humanize(s["tool"]), "watches_with": "read tool (polled)",
                           "changes_things": False, "variables": step_outputs(A, s, tid)})
    for k, q in enumerate(questions):
        q["active"] = k == 0
    pieces += questions
    pieces += optional
    writes = [s for s in live if s.get("tool") and C.tool_writes(A.index.by_name[s["tool"]])]
    risky = [s["id"] for s in live if s.get("tool") and A.index.by_name[s["tool"]].get("risky")]
    ready = not questions and all(s.get("tool") for s in live)
    pieces.append({"type": "action_card", "text": f"{len(writes)} step{'s' if len(writes) != 1 else ''} will change things in your apps",
                   "changes_count": len(writes), "change_steps": [s["id"] for s in writes], "risky_steps": risky,
                   "missing_count": len(questions), "ready": ready, "dry_run": True,
                   "buttons": [{"id": "save", "label": "Save automation", "enabled": ready},
                               {"id": "test_dry_run", "label": "Test run (dry)", "enabled": ready},
                               {"id": "cancel", "label": "Cancel", "enabled": True}]})
    return pieces


def next_question(pieces):
    return next((p for p in pieces if p["type"] == "question"), None)


# --------------------------------------------------------------------------------------------- answers and edits
class AnswerError(ValueError):
    """A user-facing problem with an answer: the API returns this as error_text, never a raw schema error."""
    def __init__(self, text):
        self.text = text
        super().__init__(text)


def _as_field(p, parent_tool):
    """Treat a sub-property as a regular field so labels and kinds stay generic."""
    p = dict(p)
    p.setdefault("desc", "")
    p.setdefault("enum", p.get("enum"))
    p.setdefault("default", None)
    p.setdefault("example", None)
    p.setdefault("item", p.get("item"))
    p["kind"] = C.kind_of(p)
    desc = p.get("desc") or ""
    if p["kind"] in ("text", "textarea") and re.search(r"yyyy-mm-dd|iso 8601", desc, re.I) and re.search(r"(^|_)(date|due|start|end|on|at)$", p["name"], re.I):
        p["kind"] = "datetime"
    p["label"] = p.get("title") or C.humanize(p["name"])
    return p


def object_question(A, task, j, s, f, tool, tid, ups):
    """Extra keys for an object-type question or optional field: readable suggestion, subfields the client can render."""
    props = f.get("props") or C.props_of(tool, f) or []
    important = C.important_props(props)
    key = C.best_text_prop(props)
    out = {"format": "object" if important else None, "subfields": None, "suggestion": None}
    current = s["args"].get(f["name"])
    if important:
        subs = []
        cur = current if isinstance(current, dict) else {}
        leftover = current if isinstance(current, str) and current.strip() else None
        for p in important:
            sf = _as_field(p, tool)
            qk = q_kind(sf, tool)
            item = {"field": sf["name"], "label": plain_label(sf, tool), "kind": qk,
                    "required": bool(p.get("required")), "help": _first_sentence(sf.get("desc")),
                    "suggestion": None, "options": [{"value": e, "label": C.humanize(str(e))} for e in (sf.get("enum") or [])] or None,
                    "current": _field_value_ui(cur.get(sf["name"]), tid)}
            if qk == "text_with_variables":
                item["suggestion"] = suggest_template(A, task, j, sf, tid)
            elif leftover and key == sf["name"] and item["current"] is None:
                item["current"] = leftover
            if sf.get("default") is not None and item["suggestion"] is None:
                item["suggestion"] = sf["default"]
            subs.append(item)
        out["subfields"] = subs
        # readable template = the primary text subfield's suggestion, never a raw JSON object
        primary = next((x for x in subs if x["field"] == key), subs[0])
        out["suggestion"] = primary.get("suggestion")
        if isinstance(current, str) and out.get("suggestion") is None:
            pass
    else:
        # no schema: still offer a readable sentence, not {"name": "..."}
        dummy = {"name": key or "name", "kind": "text"}
        out["suggestion"] = suggest_template(A, task, j, dummy, tid)
    return {k: v for k, v in out.items() if v is not None or k == "suggestion"}


def _bind_tree(value, trigger_id):
    if isinstance(value, list):
        return [_bind_tree(x, trigger_id) for x in value]
    if isinstance(value, dict):
        return {k: _bind_tree(v, trigger_id) for k, v in value.items()}
    return to_binding(value, trigger_id)


def coerce_object(f, value, trigger_id, tool=None):
    """Accept a dict of subfields, valid JSON, or plain text / variable tokens; wrap text into the best string sub-property."""
    if isinstance(value, (dict, list)):
        return _bind_tree(value, trigger_id)
    if not isinstance(value, str):
        raise AnswerError("I couldn't use that for this field. Try a short name or description.")
    text = value.strip()
    if not text:
        raise AnswerError("Please add a short name or description.")
    if text.lstrip()[:1] in "{[":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (dict, list)):
                return _bind_tree(parsed, trigger_id)
        except ValueError:
            pass
    bound = to_binding(text, trigger_id)
    props = f.get("props") or C.props_of(tool, f) or []
    key = C.best_text_prop(props)
    if key:
        return {key: bound}
    if props:
        labels = []
        for p in C.important_props(props) or props[:4]:
            labels.append(p.get("title") or C.humanize(p["name"]).lower())
        listed = ", ".join(labels[:5]) if labels else "the fields below"
        raise AnswerError(f"This needs a few specific details, not just a sentence. Please fill in: {listed}.")
    return {"name": bound}


def coerce(A, s, f, value, trigger_id):
    """User answer -> stored value by the field's type. Variable tokens become bindings."""
    k = f["kind"]
    if isinstance(value, str):
        value = value.strip()
    if k in ("int", "num", "array_num") and isinstance(value, str):
        n = A.parse_number(value)
        return n if n is not None else value
    if k == "bool" and isinstance(value, str):
        return value.lower() in ("true", "yes", "y", "1", "on")
    if k == "datetime" and isinstance(value, str) and not C.is_bound(value) and not re.match(r"^\d{4}-\d{2}-\d{2}", value):
        iso, _ = A.parse_time(value)
        return iso or value
    if k in ("array", "multiselect", "email") and f["type"] == "list" and isinstance(value, str):
        value = [x.strip() for x in re.split(r"\s*,\s*", value) if x.strip()]
    if k == "json":
        return coerce_object(f, value, trigger_id, A.index.by_name.get(s.get("tool")) if s else None)
    if isinstance(value, list):
        return [to_binding(x, trigger_id) for x in value]
    if f["type"] == "str" and isinstance(value, str) and "#" in value[:1] and "channel" in f["name"].lower():
        value = value.lstrip("#")
    return to_binding(value, trigger_id)


USER_SRC = ("you", "bound by you")


def rewire_keep(A, t, timer):
    """Engine re-wiring drops every binding; keep the ones the user chose (answers, edits)."""
    keep = {(s["id"], k): v for s in t["steps"] for k, v in s["args"].items()
            if C.is_bound(v) and str((s.get("arg_src") or {}).get(k, "")).startswith(USER_SRC)}
    A.rewire(t, timer)
    for s in t["steps"]:
        for (sid, k), v in keep.items():
            if sid == s["id"]:
                s["args"][k] = v
    C.refresh_deps(t)


def set_value(A, step_id, field, value, src):
    t = A.active
    s = next((x for x in t["steps"] if x["id"] == step_id), None)
    if s is None:
        raise KeyError(f"no step {step_id}")
    if not s.get("tool"):
        raise KeyError(f"step {step_id} has no tool")
    tool = A.index.by_name[s["tool"]]
    f = next((x for x in C.build_fields(tool, A) if x["name"] == field), None)
    if f is None:
        raise KeyError(f"{s['tool']} has no field {field}")
    v = coerce(A, s, f, value, trigger_id_of(t))
    A.set_arg(step_id, field, v, src=src)
    s["status"], s["result"] = "planned", None
    t["pending"] = A.gate(t)
    return f, v


REMOVE_RE = re.compile(r"\b(remove|delete|drop|skip|cut|get rid of|take out|leave out|no need for|don'?t|do not|without)\b", re.I)
ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5, "seventh": 6, "eighth": 7, "last": -1}


def _target_steps(A, t, text):
    """Steps a follow-up is about: named by app, by 'step N' / ordinal, or by the words of the step (tool title / object)."""
    import engine
    steps = [s for s in t["steps"] if s["status"] != "skipped"]
    apps = engine.detect_apps(text)
    hit = [s for s in steps if s.get("tool") and A.index.by_name[s["tool"]]["app"] in apps]
    if hit:
        return hit, apps
    m = re.search(r"\bstep\s*(\d+)\b", text, re.I)
    if m:
        k = int(m.group(1)) - 1
        return ([steps[k]] if 0 <= k < len(steps) else []), apps
    for w, k in ORDINALS.items():
        if re.search(rf"\b{w}\s+(step|one|action)\b", text, re.I):
            return [steps[k]] if steps else [], apps
    tt = {C.sing(w) for w in C.toks(text)} - C.GENERIC
    scored = []
    for s in steps:
        if not s.get("tool"):
            continue
        tool = A.index.by_name[s["tool"]]
        words = C.entity_tokens(tool) | {C.sing(w) for w in C.toks(tool.get("title") or "")} - C.GENERIC
        ov = len(tt & words)
        if ov:
            scored.append((ov, s))
    if scored:
        best = max(o for o, _ in scored)
        return [s for o, s in scored if o == best], apps
    return [], apps


def edit(A, text, timer):
    """Free-text change to an open plan. Remove intent -> drop the named step. Otherwise re-plan only the step(s) the sentence is about:
    a new app for that step ('use Outlook instead'), or new values for the parameters it names / implies ('#accounts' -> the channel field)."""
    import engine
    t = A.active
    if not t or t["status"] != "open":
        return {"ok": False, "message": "There's no open plan to change.", "changed": []}
    text2, _ = A.ac.correct(text)
    targets, apps = _target_steps(A, t, text2)
    if REMOVE_RE.search(text2) and targets:
        if len(targets) > 1:
            return {"ok": False, "message": "Which step should I remove? " + ", ".join(
                f"step {t['steps'].index(s) + 1} ({A.index.by_name[s['tool']]['app']})" for s in targets), "changed": []}
        gone = targets[0]
        t["steps"] = [s for s in t["steps"] if s["id"] != gone["id"]]
        for s in t["steps"]:
            for k in [k for k, v in s["args"].items() if isinstance(v, str) and f"{{{{{gone['id']}." in v]:
                s["args"].pop(k, None)
                s["arg_src"].pop(k, None)
                (s.get("auto") or {}).pop(k, None)
                s.setdefault("nobind", []).append(k)
            s["deps"] = [d for d in (s.get("deps") or []) if d != gone["id"]]
        if not [s for s in t["steps"] if s["status"] != "skipped"]:
            t["status"], t["pending"] = "cancelled", None
            return {"ok": True, "message": "That was the only step, so I cancelled the plan.", "changed": [gone["id"]], "removed": gone["id"]}
        rewire_keep(A, t, timer)
        A._advance(t, timer)
        what = A.index.by_name[gone["tool"]].get("title") if gone.get("tool") else gone["text"]
        return {"ok": True, "message": f"Removed the step “{what}”.", "changed": [gone["id"]], "removed": gone["id"]}
    # parameter / app changes
    changed = []
    tags = re.findall(r"#([\w-]+)", text2)
    emails = engine.EMAIL_RE.findall(text2)
    if not targets:
        # no step named: a #channel / email in the sentence points at the steps that have such a field
        for s in t["steps"]:
            if not s.get("tool") or s["status"] == "skipped":
                continue
            names = [p["name"] for p in A.index.by_name[s["tool"]]["params"]]
            if (tags and any("channel" in n.lower() for n in names)) or (emails and any(engine.PEOPLE_PARAM.search(n) for n in names)):
                targets.append(s)
        if len(targets) > 1:
            targets = targets[-1:]          # the latest step that can take it ("send it to #x instead" is about the step that sends)
    if not targets:
        return {"ok": False, "message": "I couldn't tell which step to change. Name the app or say “step 2”.", "changed": []}
    for s in targets:
        tool = A.index.by_name[s["tool"]]
        if apps and tool["app"] not in apps:
            ch = A.choose_trigger(s["text"], timer, restrict_apps=apps) if s.get("kind") == "trigger" else A.choose_tool(s["text"], timer, restrict_apps=apps)
            if ch.get("tool"):
                old = s["args"]
                s["tool"], s["tie"], s["ranked"], s["apps"] = ch["tool"], None, ch["ranked"], ch["apps"]
                tool = A.index.by_name[s["tool"]]
                s["args"] = {p["name"]: old[p["name"]] for p in tool["params"] if p["name"] in old}
                s["auto"], s["ft_done"] = {}, False
                A.fill_args(s, s["text"], timer, merge=True)
                changed.append(f"{s['id']}: tool -> {s['tool']}")
        named = C.named_params(tool, text2)
        vals = {}
        direct = C.direct_edit(text2, tool)
        vals.update(direct)
        for p in tool["params"]:
            if tags and "channel" in p["name"].lower() and p["type"] == "str":
                vals[p["name"]] = tags[-1]
            elif emails and engine.PEOPLE_PARAM.search(p["name"]) and not engine.TEXT_PARAM.search(p["name"]) and (p["required"] or p["name"] in named or engine.PRIMARY_PERSON.search(p["name"])):
                vals[p["name"]] = emails if p["type"] == "list" else emails[0]
        if not vals and named:
            ex, _ = A.extract(text2, tool, timer, only=named)
            vals.update({k: v for k, v in ex.items() if not C.junk_value(next(p for p in tool["params"] if p["name"] == k), v)})
        norm, _ = A.normalise(tool, vals, timer, s)
        for k, v in norm.items():
            s["args"][k] = v
            s["arg_src"][k] = "you changed it"
            (s.get("auto") or {}).pop(k, None)
            changed.append(f"{s['id']}.{k}")
        s["status"], s["result"] = "planned", None
    if not changed:
        return {"ok": False, "message": "I couldn't tell what to change. Try “change the message to …”, “send it to #channel instead” or "
                                       "“remove the Trello step”.", "changed": []}
    rewire_keep(A, t, timer)
    A._advance(t, timer)
    return {"ok": True, "message": "Updated " + ", ".join(changed) + ".", "changed": changed}
