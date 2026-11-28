"""Streamlit chat for the non-LLM automation assistant. DRY-RUN ONLY: no real API is ever called.

Conversation state and memory are per Streamlit session (one visitor = one Agent).
Shared across visitors: the pretrained models and the tool index only.
"""
import shutil
import tempfile

import streamlit as st

st.set_page_config(page_title="Automation assistant (no LLM, dry run)", page_icon="⚙️", layout="wide",
                   initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner="Loading CPU models (bge-small, MiniLM cross-encoder, GLiNER2)… first load can take a few minutes")
def _warm():
    import models
    models.get()
    import engine
    engine.get_shared()
    return True


_warm()
import engine  # noqa: E402


def _new_agent():
    """A fresh Agent with its own memory file, copied from the demo seed (fake contacts only)."""
    fd, path = tempfile.mkstemp(prefix="nollm_session_", suffix=".json")
    import os
    os.close(fd)
    shutil.copy(engine.DATA / "memory_seed.json", path)
    return engine.Agent(memory_path=path)


if "agent" not in st.session_state:
    st.session_state.agent = _new_agent()
if not hasattr(st.session_state.agent, "cards") or not hasattr(st.session_state.agent, "workflow"):       # a session created by an older build (hot reload): start a fresh agent
    st.session_state.agent = _new_agent()
A = st.session_state.agent

# Interface: classic chat (default, unchanged) or the step-card preview (?ui=cards or the sidebar toggle)
if "cards_ui" not in st.session_state:
    st.session_state.cards_ui = st.query_params.get("ui", "") == "cards"


def _switch_ui():
    A.cards = st.session_state.cards_ui
    A.reset()                      # a plan made in the other interface is not carried over
    if st.session_state.cards_ui:
        st.query_params["ui"] = "cards"
    elif "ui" in st.query_params:
        del st.query_params["ui"]


if A.cards != st.session_state.cards_ui:
    A.cards = st.session_state.cards_ui
if "wf_on" not in st.session_state:
    st.session_state.wf_on = A.workflow
A.workflow = st.session_state.wf_on


def render_steps(dbg, show_scores=True):
    for s in dbg.get("steps", []):
        head = f"**{s['id']}** · `{s['tool'] or 'no tool'}`"
        if s.get("cond"):
            head += f" · if *{s['cond']}*"
        if s.get("loop"):
            head += f" · for each *{s['loop']}*"
        if s.get("deps"):
            head += f" · uses output of {', '.join(s['deps'])}"
        st.markdown(head + f"  \n<span style='color:gray'>“{s['text']}”</span>", unsafe_allow_html=True)
        if s.get("args"):
            st.json({k: {"value": v, "source": s.get("arg_src", {}).get(k), "conf": s.get("conf", {}).get(k)}
                     for k, v in s["args"].items()}, expanded=False)
        if show_scores and s.get("ranked"):
            st.caption("top tools (fused score): " + ", ".join(f"{n} {sc:.1f}" for n, sc in s["ranked"][:3]))
        if s.get("result"):
            st.caption("simulated result:")
            st.json(s["result"], expanded=False)


def render_debug(dbg):
    with st.expander("debug: stages, scores, latency", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.write("**turn type:**", dbg.get("turn_type"), dbg.get("turn_scores"))
            if dbg.get("autocorrected"):
                st.write("**autocorrected:**", dbg["autocorrected"], dbg.get("corrections"))
            if dbg.get("memory_substitutions"):
                st.write("**memory used:**", dbg["memory_substitutions"])
            if dbg.get("edit_changed") is not None:
                st.write("**follow-up changed:**", dbg.get("edit_mode"), dbg.get("edit_changed"))
            if dbg.get("task"):
                st.write("**plan order:**", dbg["task"].get("order"), "edges:", dbg["task"].get("edges"))
        with c2:
            st.write("**latency (ms):**")
            st.json(dbg.get("latency_ms", {}))
        render_steps(dbg)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Automation assistant\n**No LLM · CPU only · DRY RUN**")
    st.warning("Every action is **simulated**. Nothing is sent to Gmail, Slack or any real API.")
    st.caption("Your chat and memory stay in this browser session only. They are not shared with other visitors.")
    if st.button("🔄 Reset conversation", use_container_width=True):
        A.reset(memory=True)
        st.rerun()
    last = next((d for r, _, d in reversed(A.history) if r == "assistant" and d), None)
    if last:
        st.markdown("#### Last turn")
        st.write("turn type:", f"`{last.get('turn_type')}`", "· total", f"**{last['latency_ms'].get('total', 0):.0f} ms**")
        st.bar_chart({k: v for k, v in last["latency_ms"].items() if k != "total"}, horizontal=True, height=220)
        render_steps(last)
    st.markdown("#### Memory (this session only)")
    st.json(A.memory.data, expanded=False)
    st.caption("Teach it: “remember my manager is Joe”, “remember Kemi's email is kemi@x.com”.")
    with st.expander("Models"):
        st.markdown("- symspellpy (MIT) autocorrect\n- BAAI/bge-small-en-v1.5 (MIT) retrieval + turn k-NN\n"
                    "- rank_bm25 (Apache)\n- cross-encoder/ms-marco-MiniLM-L6-v2 (Apache; MS MARCO data is non-commercial)\n"
                    "- fastino/gliner2-base-v1 (Apache) argument extraction\n- Recognizers-Text (MIT) / dateparser (BSD)\n"
                    "- networkx (BSD) plan DAG")
        st.caption(f"{A.catalog.n:,} Composio tools from {len(A.catalog.apps):,} apps loaded (plus any in data/custom_tools.json).")

st.title("Automation chat (no LLM)")
st.caption("Public dry-run demo. Try: “create a google doc titled Notes and email the link to joe with gmail” · "
           "“post 'deploy done' in #eng on slack” · then follow up with “change the channel to #ops”.")

st.toggle("🧩 Step-card interface (preview)", key="cards_ui", on_change=_switch_ui,
          help="Shows the plan as editable step cards: a form per tool, built from its input schema. Link: add ?ui=cards")

if st.session_state.cards_ui:
    st.toggle("💡 Suggest a workflow for vague requests", key="wf_on",
              help="When you describe something to set up (\"an agent that can …\") instead of a task, and I'd otherwise find no tool, I propose a multi-step plan. Requests that already resolve are unaffected.")

# ------------------------------------------------------------------ history
for i, (role, text, dbg) in enumerate(A.history):
    with st.chat_message(role):
        st.markdown(text.replace("\n", "  \n"))
        if dbg:
            render_debug(dbg)

# ------------------------------------------------------------------ action buttons for the open task
t = A.active
if t and t["status"] == "open" and t.get("pending"):
    p = t["pending"]
    if p["kind"] == "cards":
        import cards_ui
        cards_ui.render_cards(A)
    elif p["kind"] == "workflow":
        import cards_ui
        cards_ui.render_workflow(A)
    elif p["kind"] == "approve":
        with st.container(border=True):
            st.markdown("**Plan card** (dry run)" + ("  ⚠️ includes a risky action" if p.get("risky") else ""))
            for n, s in enumerate(t["steps"]):
                st.markdown(f"{n + 1}. {A.describe_step(s)}" + (f"  ← uses {', '.join(s['deps'])}" if s.get("deps") else ""))
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve (simulate)", type="primary", use_container_width=True):
                A.act("approve"); st.rerun()
            if c2.button("✖ Cancel", use_container_width=True):
                A.act("cancel"); st.rerun()
    elif p["kind"] == "unavailable":
        with st.container(border=True):
            st.markdown("**An app in your request isn't in my catalogue.**")
            c1, c2 = st.columns(2)
            if p.get("rest") and c1.button("▶ Continue with the steps I can do", type="primary", use_container_width=True):
                A.act("skip"); st.rerun()
            if c2.button("✖ Cancel", use_container_width=True):
                A.act("cancel"); st.rerun()
    elif p["kind"] == "choice":
        with st.container(border=True):
            st.markdown("**Which one did you mean?**")
            cols = st.columns(len(p["options"]) + 1)
            for i, o in enumerate(p["options"]):
                if cols[i].button(o, key=f"opt{i}", use_container_width=True):
                    A.act("choose", i); st.rerun()
            if cols[-1].button("✖ Cancel", use_container_width=True):
                A.act("cancel"); st.rerun()

msg = st.chat_input("Ask for an automation…")
if msg:
    A.handle(msg)
    st.rerun()
