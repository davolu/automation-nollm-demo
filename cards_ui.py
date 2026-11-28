"""Streamlit rendering of the step cards (hybrid UI). All logic lives in cards.py / engine.py; this file only draws.
DRY RUN: nothing here calls a real API."""
from __future__ import annotations

import html, json, re

import streamlit as st

import cards as C

CSS = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 760px; margin: 0 auto;}
.sc-head {display:flex; align-items:center; gap:.65rem; margin:.1rem 0 .35rem 0;}
.sc-logo {position:relative; width:34px; height:34px; border-radius:9px; background:#eef0f4; color:#556;
  display:inline-flex; align-items:center; justify-content:center; font-weight:700; flex:0 0 34px; overflow:hidden;}
.sc-logo img {position:absolute; inset:3px; width:28px; height:28px; object-fit:contain; background:#fff; border-radius:6px;}
.sc-title {font-weight:650; font-size:1.02rem; line-height:1.15;}
.sc-sub {font-size:.74rem; color:#7a7f8a; word-break:break-all;}
.sc-n {font-size:.72rem; font-weight:700; color:#fff; background:#4b5bd6; border-radius:999px; padding:.05rem .5rem; margin-right:.35rem;}
.sc-warn {font-size:.7rem; color:#a15c00; background:#fff4e0; border-radius:6px; padding:.05rem .4rem; margin-left:.35rem;}
.sc-arrow {text-align:center; color:#8a90a0; font-size:.8rem; line-height:1.1; margin:.1rem 0;}
.sc-arrow b {display:block; font-size:1.3rem; color:#4b5bd6;}
.fl {font-size:.86rem; font-weight:600; margin:.55rem 0 .1rem 0;}
.fl .req {color:#d93025;}
.tag {font-size:.68rem; font-weight:600; border-radius:6px; padding:.04rem .38rem; margin-left:.35rem; white-space:nowrap;}
.t-miss {background:#fde8e6; color:#c5221f;}
.t-bad {background:#fde8e6; color:#c5221f;}
.t-auto {background:#e8f0fe; color:#1a56c4;}
.t-req {background:#e6f4ea; color:#137333;}
.t-link {background:#f3e8fd; color:#7b2cbf;}
.fd {font-size:.72rem; color:#7a7f8a; margin:-.15rem 0 .15rem 0;}
.fe {font-size:.76rem; color:#c5221f; margin:-.1rem 0 .2rem 0;}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] {padding: 1rem .7rem 6rem .7rem;}
  h1 {font-size: 1.45rem !important;}
  .sc-title {font-size:.98rem;}
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def _logo(A, tool):
    a = A.catalog.apps[A.catalog.app_idx[tool["app"]]]
    letter = html.escape((a["name"] or "?")[:1].upper())
    img = "" if tool["app"] in A.catalog.custom_apps else \
        f'<img src="https://logos.composio.dev/api/{html.escape(tool["app"])}" alt="" loading="lazy" onerror="this.style.display=\'none\'">'
    return f'<span class="sc-logo">{letter}{img}</span>', a["name"]


def _tag(kind, text):
    return f'<span class="tag t-{kind}">{html.escape(text)}</span>'


def _src_options(A, t, j, f):
    """Dropdown options linking a field to an earlier step's output: list of (value, label)."""
    pref = {"media_url": ["url", "content", "id", "name"], "file": ["url", "content", "id", "name"],
            "id": ["id", "url", "name", "content"]}.get(f["kind"], ["content", "url", "name", "id"])
    opts = []
    for i in range(j - 1, -1, -1):
        p = t["steps"][i]
        if not p.get("tool") or p["status"] == "skipped":
            continue
        title = A.index.by_name[p["tool"]].get("title") or C.humanize(p["tool"])
        for o in pref:
            opts.append((f"{{{{{p['id']}.{o}}}}}", f"Step {i + 1} · {title} → {o}"))
    return opts


def _bind_label(A, t, ref):
    m = C.BIND_RE.match(str(ref))
    if not m:
        return str(ref)
    sid, fld = m.groups()
    for i, p in enumerate(t["steps"]):
        if p["id"] == sid:
            title = A.index.by_name[p["tool"]].get("title") or C.humanize(p["tool"]) if p.get("tool") else sid
            return f"Step {i + 1} · {title} → {fld}"
    return str(ref)


def _cb_set(A, sid, name, key, kind, f=None):
    def cb():
        v = st.session_state.get(key)
        if kind in ("array", "array_num"):
            lines = [x.strip() for x in str(v or "").splitlines() if x.strip()]
            v = [float(x) if kind == "array_num" and re.fullmatch(r"-?\d+(\.\d+)?", x) and "." in x else
                 int(x) if kind == "array_num" and re.fullmatch(r"-?\d+", x) else x for x in lines]
            # array of {text} objects: stored as plain strings, wrapped when the call is made
        elif kind == "json":
            try:
                v = json.loads(v) if v and v.strip() else None
            except Exception:
                pass
        elif kind == "file":
            v = ({"upload": v.name, "size": v.size, "type": v.type} if v is not None else None)
        elif kind in ("int", "num") and v is not None:
            v = int(v) if kind == "int" else float(v)
        elif kind == "bool":
            v = bool(v)
        A.set_arg(sid, name, v)
    return cb


def _cb_media_upload(A, sid, name, key):
    def cb():
        v = st.session_state.get(key)
        A.set_arg(sid, name, {"upload": v.name, "size": v.size, "type": v.type} if v is not None else None)
    return cb


def _cb_bind(A, sid, name, key, back):
    def cb():
        v = st.session_state.get(key)
        A.set_arg(sid, name, v or None, src="bound by you" if v else "you edited")
    return cb


def _field(A, t, j, s, f, vstat, k):
    """One field: label with status tag, the widget for its kind, optional link-to-earlier-step control."""
    name, kind = f["name"], f["kind"]
    cur = s["args"].get(name)
    st_, msg = vstat.get(name, ("ok", ""))
    tags = ""
    if f["required"] or f["anyof"]:
        tags += ""
    if st_ == "missing":
        tags += _tag("miss", "needs a value")
    elif st_ == "invalid":
        tags += _tag("bad", "check this")
    elif C.is_bound(cur):
        tags += _tag("link", "linked")
    elif name in s.get("auto", {}):
        tags += _tag("auto", "auto")
    elif cur not in (None, "", []) and str(s["arg_src"].get(name, "")).startswith(("extracted", "from your", "contact", "changed", "Recogn", "dateparser")):
        tags += _tag("req", "from your request")
    star = ' <span class="req">*</span>' if f["required"] else ""
    st.markdown(f'<div class="fl">{html.escape(f["label"])}{star}{tags}</div>', unsafe_allow_html=True)
    if name in s.get("auto", {}) and st_ == "ok":
        st.markdown(f'<div class="fd">{html.escape(s["auto"][name])}</div>', unsafe_allow_html=True)
    kk = f"{A.rev}_{s['id']}_{name}"
    opts = _src_options(A, t, j, f) if j > 0 else []

    if C.is_bound(cur):
        vals = [""] + [v for v, _ in opts]
        if cur not in vals:
            vals.append(cur)
        labels = {"": "Type a value instead", **{v: l for v, l in opts}, cur: _bind_label(A, t, cur)}
        key = f"b_{kk}"
        st.selectbox("source", vals, index=vals.index(cur), format_func=lambda v: labels.get(v, v), key=key,
                     label_visibility="collapsed", on_change=_cb_bind(A, s["id"], name, key, f))
        return
    key = f"w_{kk}"
    cb = _cb_set(A, s["id"], name, key, kind, f)
    ph = f["desc"][:90] if f["desc"] else None
    if kind == "bool":
        st.toggle(f["label"], value=bool(cur if cur is not None else f["default"] or False), key=key,
                  label_visibility="collapsed", on_change=cb)
    elif kind in ("int", "num"):
        kw = {}
        if f["min"] is not None:
            kw["min_value"] = int(f["min"]) if kind == "int" else float(f["min"])
        if f["max"] is not None:
            kw["max_value"] = int(f["max"]) if kind == "int" else float(f["max"])
        try:
            v0 = (int(cur) if kind == "int" else float(cur)) if cur not in (None, "") else None
        except Exception:
            v0 = None
        if v0 is None and f["default"] is not None and not f["required"]:
            v0 = int(f["default"]) if kind == "int" else float(f["default"])
        for lim in ("min_value", "max_value"):
            if lim in kw and v0 is not None and ((lim == "min_value" and v0 < kw[lim]) or (lim == "max_value" and v0 > kw[lim])):
                v0 = None
        st.number_input(f["label"], value=v0, key=key, label_visibility="collapsed", on_change=cb,
                        step=1 if kind == "int" else None, placeholder=ph, **kw)
    elif kind == "select":
        o = list(f["enum"])
        st.selectbox(f["label"], o, index=o.index(cur) if cur in o else None, key=key, placeholder="Choose…",
                     label_visibility="collapsed", on_change=cb)
    elif kind == "multiselect":
        o = list((f["item"] or {}).get("enum") or [])
        st.multiselect(f["label"], o, default=[x for x in (cur or []) if x in o], key=key, label_visibility="collapsed", on_change=cb)
    elif kind in ("array", "array_num"):
        txt = "\n".join(str(x) for x in (cur if isinstance(cur, list) else ([cur] if cur not in (None, "") else [])))
        st.text_area(f["label"], value=txt, key=key, height=80, placeholder="one entry per line", label_visibility="collapsed", on_change=cb)
    elif kind == "json":
        txt = cur if isinstance(cur, str) else (json.dumps(cur, indent=1) if cur not in (None, "") else "")
        st.text_area(f["label"], value=txt, key=key, height=90, placeholder="JSON", label_visibility="collapsed", on_change=cb)
    elif kind == "file":
        if isinstance(cur, dict) and cur.get("upload"):
            st.caption(f"📎 {cur['upload']} ({cur.get('size', 0) // 1024 + 1} KB)")
        st.file_uploader(f["label"], key=key, label_visibility="collapsed", on_change=cb)
    elif kind == "media_url":
        st.text_input(f["label"], value=cur if isinstance(cur, str) else "", key=key, placeholder="https://… (or upload below)",
                      label_visibility="collapsed", on_change=cb)
        ukey = f"u_{kk}"
        if isinstance(cur, dict) and cur.get("upload"):
            st.caption(f"📎 {cur['upload']} ({cur.get('size', 0) // 1024 + 1} KB)")
        with st.expander("or upload a file", expanded=False):
            st.file_uploader(f["label"], key=ukey, label_visibility="collapsed", on_change=_cb_media_upload(A, s["id"], name, ukey))
    elif kind == "id" and f.get("list_tool"):
        rows = C.sim_list(f["list_tool"], name)
        ex = C.example_for(f)
        ids = [r["id"] for r in rows]
        lab = {r["id"]: f"{r['name']}  ·  {r['id']}" for r in rows}
        if ex is not None and str(ex) not in ids:
            ids.insert(0, str(ex))
            lab[str(ex)] = f"{ex}  ·  example"
        if cur not in (None, "") and str(cur) not in ids:
            ids.insert(0, str(cur))
            lab[str(cur)] = str(cur)
        st.selectbox(f["label"], ids, index=ids.index(str(cur)) if cur not in (None, "") else None, key=key,
                     format_func=lambda v: lab.get(v, v), placeholder="Pick one, or type an id…", accept_new_options=True,
                     label_visibility="collapsed", on_change=cb)
        st.markdown(f'<div class="fd">options from a simulated call to {html.escape(f["list_tool"])}</div>', unsafe_allow_html=True)
    elif kind == "textarea":
        st.text_area(f["label"], value=cur if isinstance(cur, str) else ("" if cur is None else str(cur)), key=key,
                     height=95, placeholder=ph, label_visibility="collapsed", on_change=cb)
    else:
        v0 = cur if isinstance(cur, str) else ("" if cur is None else (", ".join(map(str, cur)) if isinstance(cur, list) else str(cur)))
        st.text_input(f["label"], value=v0, key=key, placeholder=ph, label_visibility="collapsed", on_change=cb)
    if st_ == "invalid" and msg:
        st.markdown(f'<div class="fe">⚠ {html.escape(msg)}</div>', unsafe_allow_html=True)
    elif f["desc"] and kind not in ("text", "textarea", "email", "datetime", "array", "array_num", "json", "media_url"):
        st.markdown(f'<div class="fd">{html.escape(f["desc"][:140])}</div>', unsafe_allow_html=True)
    if opts and kind in ("text", "textarea", "media_url", "file", "id", "email"):
        with st.popover("🔗 Link to an earlier step", use_container_width=False):
            vals = [""] + [v for v, _ in opts]
            labels = {"": "Type a value", **{v: l for v, l in opts}}
            bkey = f"p_{kk}"
            st.selectbox("Take this from", vals, index=0, format_func=lambda v: labels[v], key=bkey,
                         on_change=_cb_bind(A, s["id"], name, bkey, f))


def _short(A, t, ref):
    m = C.BIND_RE.match(str(ref))
    if not m:
        return str(ref)
    sid, fld = m.groups()
    n = next((i + 1 for i, p in enumerate(t["steps"]) if p["id"] == sid), "?")
    return f"{fld} of Step {n}"


def _arrow(A, t, j):
    s = t["steps"][j]
    bound = [(n, v) for n, v in s["args"].items() if C.is_bound(v)]
    note = ""
    if bound:
        note = "uses " + ", ".join(f"{n.replace('_', ' ')} ← {_short(A, t, v)}" for n, v in bound[:3])
    st.markdown(f'<div class="sc-arrow"><b>↓</b>{html.escape(note)}</div>', unsafe_allow_html=True)


def _swap(A, t, s, j):
    alts = [n for n, _ in (s.get("ranked") or []) if n != s["tool"]][:4]
    with st.popover("⇄ Swap tool", use_container_width=False):
        if alts:
            st.caption("Other tools that fit this step")
        for n in alts:
            tl = A.index.by_name[n]
            app = A.catalog.apps[A.catalog.app_idx[tl["app"]]]["name"]
            if st.button(f"{tl.get('title') or n}  ·  {app}", key=f"sw_{A.rev}_{s['id']}_{n}", use_container_width=True):
                A.swap_tool(s["id"], n)
                st.rerun()
        q = st.text_input("Search another tool", key=f"sq_{A.rev}_{s['id']}", placeholder="e.g. send a message on slack")
        if q:
            for n, sc in (A.rank(q, None) or [])[:4]:
                if n == s["tool"]:
                    continue
                tl = A.index.by_name[n]
                app = A.catalog.apps[A.catalog.app_idx[tl["app"]]]["name"]
                if st.button(f"{tl.get('title') or n}  ·  {app}", key=f"sw2_{A.rev}_{s['id']}_{n}", use_container_width=True):
                    A.swap_tool(s["id"], n)
                    st.rerun()


def render_cards(A):
    t = A.active
    inject_css()
    steps = t["steps"]
    problems = []
    for j, s in enumerate(steps):
        if j:
            _arrow(A, t, j)
        with st.container(border=True):
            if s["status"] == "skipped":
                st.caption(f"⏭ Step {j + 1} skipped: “{s['text']}”")
                continue
            if not s.get("tool"):
                st.markdown(f"**Step {j + 1}** · no tool found for “{s['text']}”")
                continue
            tool = A.index.by_name[s["tool"]]
            logo, app = _logo(A, tool)
            risky = ' <span class="sc-warn">changes something</span>' if C.tool_writes(tool) else ""
            st.markdown(f'<div class="sc-head">{logo}<div><div class="sc-title"><span class="sc-n">{j + 1}</span>'
                        f'{html.escape(tool.get("title") or C.humanize(tool["name"]))}{risky}</div>'
                        f'<div class="sc-sub">{html.escape(app)} · {html.escape(tool["name"])}</div></div></div>',
                        unsafe_allow_html=True)
            st.caption(f"“{s['text']}”")
            _swap(A, t, s, j)
            fields = C.build_fields(tool, A)
            vstat = C.validate_step(A, s)
            main, more = [], []
            groups = C.anyof_groups(tool)
            satisfied = {n for g in groups if any(not C._empty(s["args"].get(x)) for x in g) for n in g}
            shown_group = set()
            has_text = any(f["kind"] in ("text", "textarea") and (f["required"] or not C._empty(s["args"].get(f["name"]))) for f in fields)
            for f in fields:
                v = s["args"].get(f["name"])
                filled = not C._empty(v)
                bad = vstat.get(f["name"], ("ok",))[0] != "ok"
                user_filled = filled and (f["name"] not in s.get("auto", {}) or C.is_bound(v))
                if f["required"] or bad or user_filled:
                    main.append(f)
                elif f["anyof"] and f["name"] not in satisfied and f["kind"] in ("media_url", "file") \
                        and not any(f["name"] in g and set(g) & shown_group for g in groups):
                    shown_group.add(f["name"])
                    main.append(f)
                elif f["kind"] == "textarea" and not has_text and not f["anyof"]:
                    has_text = True
                    main.append(f)
                else:
                    more.append(f)
            for f in main:
                _field(A, t, j, s, f, vstat, None)
                if vstat.get(f["name"], ("ok",))[0] != "ok":
                    problems.append((j + 1, f["label"]))
            for n, (stt, _) in vstat.items():
                if stt != "ok" and n not in [f["name"] for f in main]:
                    problems.append((j + 1, C.humanize(n)))
            if more:
                with st.expander(f"More options ({len(more)})", expanded=False):
                    for f in more:
                        _field(A, t, j, s, f, vstat, None)
    # ---------------------------------------------------------------- run bar
    pend = t.get("pending") or {}
    ready = not problems
    writes = bool(pend.get("writes"))
    st.markdown("&nbsp;", unsafe_allow_html=True)
    if problems:
        st.markdown("🔴 **Still needed:** " + ", ".join(f"{lbl} (step {n})" for n, lbl in problems[:6]) + ("…" if len(problems) > 6 else ""))
    if pend.get("risky"):
        st.warning("This plan includes a risky action. It is only simulated here.")
    c1, c2 = st.columns([3, 1])
    label = "✅ Approve & run (simulated)" if writes else "▶ Run (dry run)"
    if c1.button(label, type="primary", disabled=not ready, use_container_width=True, key=f"run_{A.rev}"):
        A.act("run")
        st.rerun()
    if c2.button("✖ Cancel", use_container_width=True, key=f"cx_{A.rev}"):
        A.act("cancel")
        st.rerun()


def render_workflow(A):
    """A proposed workflow (vague request): compact step cards, nothing to fill in yet. Use this plan -> the normal cards; Edit -> swap / remove / add."""
    t = A.active
    inject_css()
    editing = st.session_state.get("wf_edit", False)
    steps = t["steps"]
    for j, s in enumerate(steps):
        if j:
            _arrow(A, t, j)
        tool = A.index.by_name[s["tool"]]
        logo, app = _logo(A, tool)
        with st.container(border=True):
            risky = ' <span class="sc-warn">changes something</span>' if C.tool_writes(tool) else ""
            st.markdown(f'<div class="sc-head">{logo}<div><div class="sc-title"><span class="sc-n">{j + 1}</span>'
                        f'{html.escape(tool.get("title") or C.humanize(tool["name"]))}{risky}</div>'
                        f'<div class="sc-sub">{html.escape(app)} · {html.escape(tool["name"])}</div></div></div>', unsafe_allow_html=True)
            st.caption(f"for “{s['text']}”")
            if editing:
                c1, c2 = st.columns([1, 1])
                with c1:
                    _swap(A, t, s, j)
                if c2.button("✖ Remove step", key=f"wfrm_{A.rev}_{s['id']}", use_container_width=True):
                    A.act("wf_remove", j)
                    st.rerun()
    if editing:
        with st.container(border=True):
            q = st.text_input("Add a step", key=f"wfadd_{A.rev}", placeholder="e.g. post it on instagram")
            if st.button("➕ Add this step", key=f"wfaddb_{A.rev}", disabled=not q, use_container_width=True):
                A.act("wf_add", arg=q)
                st.rerun()
    st.markdown("&nbsp;", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([3, 2, 2])
    if c1.button("✅ Use this plan", type="primary", use_container_width=True, key=f"wfuse_{A.rev}"):
        st.session_state["wf_edit"] = False
        A.act("wf_accept")
        st.rerun()
    if c2.button("✔ Done editing" if editing else "✏ Edit", use_container_width=True, key=f"wfed_{A.rev}"):
        st.session_state["wf_edit"] = not editing
        st.rerun()
    if c3.button("✖ Cancel", use_container_width=True, key=f"wfcx_{A.rev}"):
        st.session_state["wf_edit"] = False
        A.act("cancel")
        st.rerun()
