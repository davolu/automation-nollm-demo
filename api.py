"""HTTP API around the no-LLM automation engine (planning only, DRY RUN).

The engine (engine.py / cards.py / workflow.py ...) is imported unchanged. This file only turns its task state into JSON.
Nothing here calls Composio or any third-party action API: a plan is a list of proposed tool calls with filled-in arguments.

Run:  uvicorn api:app --host 0.0.0.0 --port $PORT
Env:  AUTOMATION_API_KEY  optional. If set, every endpoint except /health needs the header  X-API-Key: <key>.
      NOLLM_SESSION_TTL   seconds a plan stays swappable (default 1800).   NOLLM_MAX_SESSIONS  (default 64).
      API_EXTRA_ORIGINS   comma separated extra CORS origins.
"""
from __future__ import annotations

import hmac
import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import cards as C
import engine
import apps as appsmod
import ui as UI

SESSION_TTL = float(os.environ.get("NOLLM_SESSION_TTL", "1800"))
MAX_SESSIONS = int(os.environ.get("NOLLM_MAX_SESSIONS", "64"))
MAX_TEXT = 4000

_LOCK = threading.RLock()            # the engine keeps shared caches and is not thread-safe: one request at a time (CPU-bound anyway)
_SESSIONS: "OrderedDict[str, dict]" = OrderedDict()
_STATE = {"ready": False, "load_s": None, "started": time.time()}


# ----------------------------------------------------------------------------------------------------------------- sessions
def _drop(sid):
    s = _SESSIONS.pop(sid, None)
    if s:
        try:
            os.unlink(s["agent"].memory.path)
        except Exception:
            pass


def _sweep():
    now = time.time()
    for sid in [k for k, v in _SESSIONS.items() if now - v["t"] > SESSION_TTL]:
        _drop(sid)
    while len(_SESSIONS) > MAX_SESSIONS:
        _drop(next(iter(_SESSIONS)))


def _new_session(workflow: bool) -> tuple[str, engine.Agent]:
    A = engine.Agent()
    A.cards = True                      # step-card mode: no one-by-one questions, arguments are prefilled from the tool schemas
    A.workflow = workflow
    sid = uuid.uuid4().hex
    _SESSIONS[sid] = {"agent": A, "t": time.time()}
    _sweep()
    return sid, A


def _get_session(sid: str) -> engine.Agent:
    s = _SESSIONS.get(sid)
    if not s or time.time() - s["t"] > SESSION_TTL:
        _drop(sid)
        raise HTTPException(404, "Unknown or expired session_id. Call /plan again.")
    s["t"] = time.time()
    _SESSIONS.move_to_end(sid)
    return s["agent"]


# ----------------------------------------------------------------------------------------------------------------- serialising
def _app_of(A, tool):
    a = A.catalog.apps[A.catalog.app_idx[tool["app"]]]
    return {"slug": a["slug"], "name": a["name"], "category": a.get("cat")}


def _tool_card(A, name, score=None):
    tl = A.index.by_name[name]
    d = {"tool": name, "title": tl.get("title") or C.humanize(name), "app": _app_of(A, tl), "writes": C.tool_writes(tl),
         "risky": bool(tl.get("risky"))}
    if score is not None:
        d["score"] = round(float(score), 1)
    return d


def _step(A, task, j, s, schema=False):
    out = {"id": s["id"], "index": j, "kind": s.get("kind", "action"), "text": s["text"], "status": s["status"], "link": s.get("link"), "condition": s.get("cond"),
           "loop": s.get("loop"), "depends_on": list(s.get("deps") or []), "tool": s.get("tool"), "dry_run": True}
    if s.get("unavailable"):
        out["unavailable"] = True
    if not s.get("tool"):
        return out
    tl = A.index.by_name[s["tool"]]
    ranked = s.get("ranked") or []
    out.update(_tool_card(A, s["tool"], ranked[0][1] if ranked and ranked[0][0] == s["tool"] else None))
    out["description"] = tl.get("desc")
    if s.get("kind") == "trigger":
        out["risky"] = False                        # a trigger only watches (read tool): never risky, never needs approval
    out["requires_approval"] = out["risky"] or out["writes"]
    out["args"] = {k: {"value": v, "source": (s.get("arg_src") or {}).get(k), "confidence": (s.get("conf") or {}).get(k),
                       "auto": (s.get("auto") or {}).get(k)} for k, v in (s.get("args") or {}).items()}
    try:
        out["missing"] = sorted(n for n, (st, _) in C.validate_step(A, s).items() if st != "ok")
    except Exception:
        out["missing"] = []
    out["scores"] = [{"tool": n, "score": round(float(sc), 1)} for n, sc in ranked[:5]]
    out["alternatives"] = [n for n, _ in ranked if n != s["tool"]][:4]
    if schema:
        out["fields"] = C.build_fields(tl, A)
    return out


def _plan(A, sid, reply, dbg, schema=False):
    t = A.active
    pend = (t or {}).get("pending") or {}
    res: dict[str, Any] = {"session_id": sid, "reply": reply, "dry_run": True, "executed": False,
                           "status": (t or {}).get("status"), "pending": pend.get("kind"),
                           "latency_ms": (dbg or {}).get("latency_ms", {}).get("total"),
                           "turn_type": (dbg or {}).get("turn_type")}
    if not t:
        res.update(steps=[], links=[], risky=False, requires_approval=False, ui=[], next_question=None)
        return res
    steps = [_step(A, t, j, s, schema) for j, s in enumerate(t["steps"])]
    order = {s["id"]: j for j, s in enumerate(t["steps"])}
    res["request"] = t["request"]
    res["steps"] = steps
    res["links"] = [{"from": a, "to": b} for a, b in (t.get("edges") or [])] or \
                   [{"from": d, "to": s["id"]} for s in t["steps"] for d in (s.get("deps") or [])]
    res["risky_steps"] = list(pend.get("risky") or [])
    res["write_steps"] = list(pend.get("writes") or [])
    res["risky"] = bool(pend.get("risky"))
    res["requires_approval"] = bool(pend.get("writes") or pend.get("risky"))
    if pend.get("kind") == "workflow":
        wf = t.get("wf") or {}
        res["offer"] = {"kind": "workflow", "subject": wf.get("subject"), "dropped": wf.get("dropped", []), "notes": wf.get("notes", []),
                        "needs_inputs": wf.get("inputs", []), "actions": ["accept", "remove", "add", "cancel"]}
    if pend.get("kind") == "unavailable":
        res["unavailable_steps"] = list(pend.get("blocked") or [])
    try:
        res["ui"] = UI.build(A, t) if t["status"] == "open" else []
    except Exception as e:                     # the card view must keep working even if a UI piece fails
        res["ui"], res["ui_error"] = [], f"{type(e).__name__}: {e}"
    nq = UI.next_question(res["ui"])
    res["next_question"] = nq["id"] if nq else None
    return res


# ----------------------------------------------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app):
    t = time.perf_counter()
    engine.get_shared()                                  # load models + the 112k-tool index before taking traffic (healthcheck waits for it)
    A = engine.Agent()                                   # touch the whole path once so the first real request is not slow
    A.cards = True
    A.handle("send an email to alex about the meeting")
    A.reset()                                            # and the trigger / multi-step path (spaCy split, read-tool trigger ranking)
    A.handle("When a new file is added to Dropbox, post a message on Slack and create a card in Trello")
    try:
        os.unlink(A.memory.path)
    except Exception:
        pass
    _STATE.update(ready=True, load_s=round(time.perf_counter() - t, 1))
    yield


app = FastAPI(title="Automation planner (no LLM, dry run)", version="1.0", lifespan=lifespan)

ORIGINS = ["https://agentdocker.io", "https://www.agentdocker.io", "http://localhost:3000", "http://localhost:5173",
           "http://localhost:8080", "http://127.0.0.1:3000", "http://127.0.0.1:5173", "http://127.0.0.1:8080"]
ORIGINS += [o.strip() for o in os.environ.get("API_EXTRA_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
                   allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type", "X-API-Key", "Authorization"], max_age=600)


def require_key(x_api_key: Optional[str] = Header(default=None)):
    key = os.environ.get("AUTOMATION_API_KEY")
    if key and not hmac.compare_digest((x_api_key or "").encode(), key.encode()):
        raise HTTPException(401, "Missing or invalid X-API-Key.")


class PlanIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    apps: Optional[list[str]] = Field(default=None, description="toolkit slugs from app autocomplete; each is a must-include hint")
    suggest_workflow: bool = True
    include_schema: bool = False         # attach each tool's full parameter list (fields) to every step


class SuggestIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    include_schema: bool = False


class SwapIn(BaseModel):
    session_id: Optional[str] = None
    step: str = Field(description="step id, e.g. s2")
    tool: Optional[str] = Field(default=None, description="tool slug to use for the step. Omit to just list alternatives")
    query: Optional[str] = Field(default=None, max_length=500, description="with no tool: search other tools, e.g. 'send a message on slack'")
    text: Optional[str] = Field(default=None, max_length=MAX_TEXT, description="original request; used to re-plan if the session expired")
    include_schema: bool = False


class WorkflowIn(BaseModel):
    session_id: str
    action: Literal["accept", "remove", "add", "cancel"]
    index: Optional[int] = Field(default=None, description="0-based step position, for remove")
    text: Optional[str] = Field(default=None, max_length=500, description="for add: what the new step should do")
    include_schema: bool = False


@app.get("/health")
def health():
    return {"status": "ok" if _STATE["ready"] else "loading", "ready": _STATE["ready"], "load_s": _STATE["load_s"],
            "uptime_s": round(time.time() - _STATE["started"]), "sessions": len(_SESSIONS), "dry_run": True,
            "auth_required": bool(os.environ.get("AUTOMATION_API_KEY"))}


@app.get("/apps", dependencies=[Depends(require_key)])
def list_apps(q: str = "", limit: int = 8):
    """Autocomplete over the live catalogue: apps whose name, slug or alias matches `q`.
    Returns `{slug, name, logo}` for each hit. Empty `q` returns an empty list."""
    sh = engine.get_shared()
    resolver = sh["resolver"]
    items = appsmod.search_apps(sh["catalog"].apps, q, limit=limit, alias=resolver.alias, variants=resolver.variants)
    return {"q": q, "items": items}


@app.post("/plan", dependencies=[Depends(require_key)])
def plan(body: PlanIn):
    """Request -> ordered, linked steps (tool slug, app, filled args, scores, risky/approval flags). Dry run: nothing is executed."""
    with _LOCK:
        sid, A = _new_session(body.suggest_workflow)
        reply, dbg = A.handle(body.text, hint_apps=body.apps)
        return _plan(A, sid, reply, dbg, body.include_schema)


@app.post("/suggest", dependencies=[Depends(require_key)])
def suggest(body: SuggestIn):
    """For vague requests ('I want to onboard customers'): returns the engine's proposed workflow (`offer`) when it has one.
    If the request was concrete enough, the normal plan comes back and `offer` is absent. Change the offer with /workflow."""
    with _LOCK:
        sid, A = _new_session(True)
        reply, dbg = A.handle(body.text)
        res = _plan(A, sid, reply, dbg, body.include_schema)
        res["is_offer"] = res.get("pending") == "workflow"
        return res


@app.post("/workflow", dependencies=[Depends(require_key)])
def workflow(body: WorkflowIn):
    """Act on a /suggest offer: accept (use this plan), remove a step, add a step, or cancel."""
    with _LOCK:
        A = _get_session(body.session_id)
        t = A.active
        if not t or not t.get("wf"):
            raise HTTPException(409, "This session has no workflow offer.")
        timer, dbg = {}, {}
        if body.action == "accept":
            reply = A.wf_accept(timer)
        elif body.action == "remove":
            if body.index is None:
                raise HTTPException(422, "index is required for remove")
            reply = A.wf_remove(body.index, timer)
        elif body.action == "add":
            if not body.text:
                raise HTTPException(422, "text is required for add")
            reply = A.wf_add(body.text, timer)
        else:
            reply = A.cancel()
        return _plan(A, body.session_id, reply, dbg, body.include_schema)


@app.post("/swap", dependencies=[Depends(require_key)])
def swap(body: SwapIn):
    """Use another tool for one step. With `tool`: swaps and returns the updated plan (args kept where the new tool has the same parameter).
    Without `tool`: returns alternatives for the step (and search hits for `query`)."""
    with _LOCK:
        if body.session_id:
            A = _get_session(body.session_id)
            sid = body.session_id
        elif body.text:
            sid, A = _new_session(True)
            A.handle(body.text)
        else:
            raise HTTPException(422, "session_id (or text, to re-plan) is required")
        t = A.active
        if not t:
            raise HTTPException(409, "No active plan in this session.")
        s = next((x for x in t["steps"] if x["id"] == body.step), None)
        if not s:
            raise HTTPException(404, f"No step {body.step!r}. Steps: {[x['id'] for x in t['steps']]}")
        if body.tool:
            if body.tool not in A.index.by_name:
                raise HTTPException(422, f"Unknown tool {body.tool!r}")
            if t["status"] != "open":
                raise HTTPException(409, "This plan is not open any more.")
            if t.get("pending") and t["pending"].get("kind") not in ("cards", "workflow", "unavailable"):
                raise HTTPException(409, f"Plan is waiting on: {t['pending'].get('kind')}")
            if s.get("kind") == "trigger" and A.index.by_name[body.tool].get("cls") != "read":
                raise HTTPException(422, "A trigger step watches for an event: pick a read/list/fetch tool.")
            A.swap_tool(body.step, body.tool)
            return _plan(A, sid, f"Step {body.step} now uses {body.tool}.", {}, body.include_schema)
        alts = [_tool_card(A, n, sc) for n, sc in (s.get("ranked") or []) if n != s.get("tool")][:4]
        found = []
        if body.query:
            found = [_tool_card(A, n, sc) for n, sc in (A.rank(body.query, None) or []) if n != s.get("tool")][:4]
        return {"session_id": sid, "step": body.step, "current": s.get("tool"), "alternatives": alts, "search": found, "dry_run": True}


class AnswerIn(BaseModel):
    session_id: str
    step_id: str
    field: str
    value: Any = Field(description="the answer; text may contain variables like {trigger.sender}")
    include_schema: bool = False


class EditIn(BaseModel):
    session_id: str
    text: str = Field(min_length=1, max_length=500)
    include_schema: bool = False


class RunIn(BaseModel):
    session_id: str


def _open_plan(A):
    t = A.active
    if not t or t["status"] != "open":
        raise HTTPException(409, "No open plan in this session.")
    if (t.get("pending") or {}).get("kind") == "workflow":
        raise HTTPException(409, "This is a workflow offer: accept it with /workflow first.")
    return t


def _set(body, src):
    with _LOCK:
        A = _get_session(body.session_id)
        _open_plan(A)
        try:
            f, v = UI.set_value(A, body.step_id, body.field, body.value, src)
        except UI.AnswerError as e:
            res = _plan(A, body.session_id, e.text, {}, body.include_schema)
            res["error_text"] = e.text
            return res
        except KeyError as e:
            raise HTTPException(422, str(e).strip("'\""))
        tid = UI.trigger_id_of(A.active)
        res = _plan(A, body.session_id, f"Set {f['name']} on {body.step_id}.", {}, body.include_schema)
        res["set"] = {"step_id": body.step_id, "field": f["name"], "value": UI.to_ui(v, tid)}
        return res


@app.post("/answer", dependencies=[Depends(require_key)])
def answer(body: AnswerIn):
    """Answer one question from the ui array: sets that input and returns the updated plan; `next_question` / the first `question` piece is
    what to ask next (none left -> the action card is ready)."""
    return _set(body, "you answered")


@app.post("/optional", dependencies=[Depends(require_key)])
def optional(body: AnswerIn):
    """Set one optional parameter (from an optional_fields piece). A null/empty value clears it."""
    return _set(body, "you set it (optional)")


@app.post("/edit", dependencies=[Depends(require_key)])
def edit(body: EditIn):
    """Free-text change: 'remove the Trello step', 'skip step 3', 'send it to #accounts instead', 'use Outlook instead',
    'change the subject to Invoice received'. Only the affected step is re-planned."""
    with _LOCK:
        A = _get_session(body.session_id)
        _open_plan(A)
        r = UI.edit(A, body.text, {})
        res = _plan(A, body.session_id, r["message"], {}, body.include_schema)
        res["edit"] = r
        return res


@app.post("/run", dependencies=[Depends(require_key)])
def run(body: RunIn):
    """Test run (dry): simulates every step with its current inputs. Nothing is sent to any app."""
    with _LOCK:
        A = _get_session(body.session_id)
        t = _open_plan(A)
        if (t.get("pending") or {}).get("kind") != "cards":
            raise HTTPException(409, f"Plan is waiting on: {(t.get('pending') or {}).get('kind')}")
        reply = A.run_cards({})
        res = _plan(A, body.session_id, reply, {}, False)
        res["results"] = [{"step_id": s["id"], "tool": s.get("tool"), "status": s["status"], "args": s.get("final_args"), "result": s.get("result")}
                          for s in A.active["steps"]]
        return res
