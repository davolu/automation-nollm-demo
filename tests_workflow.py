"""Tests for (1) multi-tool chains (comma-separated action clauses, per-clause app) and (2) vague request -> proposed workflow.
Usage: venv/bin/python tests_workflow.py [baseline.json]   (baseline = snapshot.py output from before the change; used for the 'unchanged' checks)"""
import json, re, sys, tempfile
import engine

BASE = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else None
a = engine.Agent(memory_path=tempfile.mktemp(suffix=".json")); a.cards = True
ok = fail = 0
rows = []


def check(group, name, cond, info=""):
    global ok, fail
    ok, fail = ok + (1 if cond else 0), fail + (0 if cond else 1)
    rows.append((group, name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + f"[{group}] {name}" + (f"  [{info}]" if info and not cond else ""), flush=True)


def run(msg, wf=True, cards=True):
    a.cards, a.workflow = cards, wf
    a.reset(); a.handle(msg); return a.active


def tools(t): return [s["tool"] for s in t["steps"]]
def apps(t): return [(s["tool"] or "").split("_")[0].lower() for s in t["steps"]]
def args(t, i): return t["steps"][i]["args"]
def bound(t, i): return [v for v in args(t, i).values() if isinstance(v, str) and v.startswith("{{")]
def bound_to(t, i, j): return any(f"{{{{s{j + 1}." in v for v in bound(t, i))


# ---------------------------------------------------------------- 0. template-style descriptions: trigger clauses and several apps in one clause
G = "template"
t = run("Whenever you get a new email in Gmail with an attachment, this Zap will save it to the Google Drive folder you want")
check(G, "trigger clause + two apps: Gmail step first, then a Google Drive step", apps(t)[:1] == ["gmail"] and "googledrive" in apps(t) and len(t["steps"]) == 2, tools(t))
check(G, "trigger step is a read tool", t["steps"][0]["tool"] and "GET" in t["steps"][0]["tool"] or "FETCH" in (t["steps"][0]["tool"] or "") or "LIST" in (t["steps"][0]["tool"] or ""), tools(t))
t = run("With this Gmail integration, you can forward each new email in your Google inbox to a specified Slack channel!")
check(G, "two apps in one clause: Gmail step then Slack step", apps(t) == ["gmail", "slack"], tools(t))
t = run("Don't waste your time manually checking email. With this Gmail integration, you can forward each new email in your Google inbox to a specified Slack channel!")
check(G, "negated filler sentence is not a step", apps(t) == ["gmail", "slack"], tools(t))
t = run("With this workflow, you can automatically send an email and add lead details to a spreadsheet every time a new lead comes into Facebook Lead Ads.")
check(G, "'every time X' is its own first step (Facebook), then the two actions", len(t["steps"]) == 3 and apps(t)[0] == "facebook", tools(t))
t = run("Send a Slack message to #ops when the deployment fails")
check(G, "unchanged: single-app request with a 'when' clause", "SLACK" in (t["steps"][-1]["tool"] or ""), tools(t))
t = run("Post a message in #ops on Slack")
check(G, "unchanged: plain one-step request stays one step", len(t["steps"]) == 1 and apps(t) == ["slack"], tools(t))

# ---------------------------------------------------------------- 1. multi-tool chains
G = "chain"
t = run("Write a voiceover with ElevenLabs saying 'The ocean never stops moving', generate a 10 second Higgsfield video of waves crashing at sunset, upload it to YouTube as unlisted titled 'Keep Moving', then post the YouTube link in #content on Slack")
check(G, "david 4-tool: 4 cards, one per app, in order", apps(t) == ["elevenlabs", "higgsfield", "youtube", "slack"], tools(t))
check(G, "david: Higgsfield prompt + 10 s", "wave" in str(args(t, 1)).lower() and 10 in args(t, 1).values(), args(t, 1))
check(G, "david: voiceover text is 'The ocean never stops moving' somewhere in step 1", "ocean never stops moving" in str(args(t, 0)).lower(), args(t, 0))
check(G, "david: YouTube title + unlisted", args(t, 2).get("title") == "Keep Moving" and "unlisted" in str(args(t, 2)).lower(), args(t, 2))
check(G, "david: YouTube video comes from step 2", bound_to(t, 2, 1), args(t, 2))
check(G, "david: Slack channel content, message links step 3", str(args(t, 3).get("channel", "")).lstrip("#") == "content" and bound_to(t, 3, 2), args(t, 3))
check(G, "david: Slack step is a send-message tool (YouTube named only as the link's owner)", re.search(r"SLACK_SEND_(ME_)?MESSAGE", t["steps"][3]["tool"] or "") is not None, tools(t))
check(G, "david: step 1 is a text-to-speech tool", t["steps"][0]["tool"] in ("ELEVENLABS_TEXT_TO_SPEECH", "ELEVENLABS_TEXT_TO_SPEECH_STREAM"), tools(t)[0])
check(G, "david: Slack step is SLACK_SEND_MESSAGE (channel mentioned)", t["steps"][3]["tool"] == "SLACK_SEND_MESSAGE", tools(t)[3])

t = run("Create a Google Doc titled 'Launch plan', add a page for it in Notion, email the link to jane@acme.com with Gmail, then post the link in #team on Slack")
check(G, "docs->notion->gmail->slack: apps", apps(t) == ["googledocs", "notion", "gmail", "slack"], tools(t))
check(G, "docs chain: gmail recipient", "jane@acme.com" in str(args(t, 2)), args(t, 2))
check(G, "docs chain: slack channel team", str(args(t, 3).get("channel", "")).lstrip("#") == "team", args(t, 3))

t = run("Find the lead named Acme in HubSpot, create a task in Asana called 'Call Acme', send a Gmail email to jane@acme.com saying 'Task created', and add a row to my Google Sheet called Leads")
check(G, "hubspot->asana->gmail->sheets: apps", apps(t) == ["hubspot", "asana", "gmail", "googlesheets"], tools(t))
check(G, "crm chain: asana task name", "Call Acme" in str(args(t, 1)), args(t, 1))
check(G, "crm chain: gmail recipient + body", "jane@acme.com" in str(args(t, 2)) and "Task created" in str(args(t, 2)), args(t, 2))

t = run("Create a Trello card called 'Ship v2', upload the file report.pdf to Dropbox, share the Dropbox link in #dev on Slack, and email it to bob@acme.com using Outlook")
check(G, "trello->dropbox->slack->outlook: apps", apps(t) == ["trello", "dropbox", "slack", "outlook"], tools(t))
check(G, "ship chain: outlook recipient", "bob@acme.com" in str(args(t, 3)), args(t, 3))
check(G, "ship chain: slack channel dev", str(args(t, 2).get("channel", "")).lstrip("#") == "dev", args(t, 2))
check(G, "ship chain: trello card is a create-card tool", re.search(r"TRELLO_(CREATE|ADD)_CARD", t["steps"][0]["tool"] or "") is not None and "LABEL" not in t["steps"][0]["tool"], tools(t)[0])


# ---------------------------------------------------------------- 1b. long chains: no cap on the number of steps
G = "long"
LONG = {
    6: ("Find the lead named Acme in HubSpot, create a task in Asana called 'Call Acme', send a Gmail email to jane@acme.com saying 'Task created', add a row to my Google Sheet called Leads, create a Trello card called 'Follow up', then post 'done' in #sales on Slack",
        ["hubspot", "asana", "gmail", "googlesheets", "trello", "slack"]),
    8: ("Create a Google Doc titled 'Brief', add a page for it in Notion, create a Trello card called 'Review brief', create a task in Asana called 'Review brief', upload the file brief.pdf to Dropbox, email the link to jane@acme.com with Gmail, add an event to my Google Calendar called 'Brief review', then post the link in #team on Slack",
        ["googledocs", "notion", "trello", "asana", "dropbox", "gmail", "googlecalendar", "slack"]),
    10: ("Create a Google Doc titled 'Brief', add a page for it in Notion, create a Trello card called 'Review brief', create a task in Asana called 'Review brief', upload the file brief.pdf to Dropbox, email the link to jane@acme.com with Gmail, add an event to my Google Calendar called 'Brief review', create an issue called 'Brief follow-up' in Linear, add a row to my Google Sheet called Briefs, then post the link in #team on Slack",
         ["googledocs", "notion", "trello", "asana", "dropbox", "gmail", "googlecalendar", "linear", "googlesheets", "slack"]),
}
import time
for n, (msg, want) in LONG.items():
    t0 = time.time(); t = run(msg); ms = (time.time() - t0) * 1000
    check(G, f"{n}-step chain: {n} cards, one per app, in order", apps(t) == want, apps(t))
    check(G, f"{n}-step chain: all cards reach the cards screen (no step dropped, pending=cards)", t["pending"]["kind"] == "cards" and all(s["tool"] for s in t["steps"]))
    check(G, f"{n}-step chain: payloads per clause", "jane@acme.com" in str(args(t, want.index("gmail"))) and str(args(t, n - 1).get("channel", "")).lstrip("#") in ("sales", "team"), args(t, n - 1))
    check(G, f"{n}-step chain: latency under 12 s ({ms:.0f} ms)", ms < 12000, ms)
    print(f"   {n} steps -> {ms:.0f} ms")

# ---------------------------------------------------------------- 2. vague -> workflow
V = json.load(open("wf_extra.json"))
vague = {c["id"]: c["text"] for c in V["vague"]}
EXPECT = {   # id -> (must trigger, regexes that must each match some step tool, in order)
    "v_david": (True, [r"VIDEO", r"EDIT.*VIDEO|VIDEO.*EDIT"]),
    "v1_marketing": (True, [r"IMAGE", r"CAPTION"]),
    "v2_sales": (True, [r"LEAD|CONTACT|CRM|FOLLOW"]),
    "v3_faceless": (True, [r"VOICE|SPEECH|AUDIO", r"VIDEO"]),
    "v4_support": (True, [r"DRAFT|REPLY|EMAIL|MAIL", r"TICKET"]),
    "v5_hr": (True, [r"ONBOARD|ACCOUNT|EMPLOYEE|USER", r"EMAIL|MAIL"]),
    "v6_repurpose": (True, [r"VIDEO", r"TWEET|TWITTER|POST"]),
    "v7_finance": (False, []),
    "v8_ecom": (True, [r"SHIPPING|LABEL"]),
}
G = "vague"
for cid, (should, pats) in EXPECT.items():
    t = run(vague[cid])
    kind = (t.get("pending") or {}).get("kind")
    if should:
        check(G, f"{cid}: proposes a workflow (>= 2 steps)", kind == "workflow" and len(t["steps"]) >= 2, (kind, tools(t)))
        names = tools(t)
        pos = [next((i for i, n in enumerate(names) if re.search(p, n or "")), None) for p in pats]
        check(G, f"{cid}: steps map to expected capabilities", all(p is not None for p in pos), names)
        if cid == "v_david":
            vi = next((i for i, n in enumerate(names) if re.search(r"CREATE.*VIDEO", n)), 99)
            ei = next((i for i, n in enumerate(names) if re.search(r"EDIT.*VIDEO", n)), -1)
            check(G, "v_david: video is made before it is edited", vi < ei, names)
            check(G, "v_david: the '3-5 minutes' detail is a note, not a step", any("3-5" in n for n in t["wf"]["notes"]), t["wf"]["notes"])
    else:
        check(G, f"{cid}: already resolved with confident tools -> left alone (no proposal)", kind != "workflow", kind)

# the reply wording + buttons flow
t = run(vague["v_david"])
r = a.reply_for(t, t["pending"])
check("flow", "reply wording", "That sounds like a workflow to set up. Here is a plan:" in r, r[:80])
n0 = len(t["steps"])
a.act("wf_remove", 1)
check("flow", "remove a step", len(a.active["steps"]) == n0 - 1 and a.active["pending"]["kind"] == "workflow")
a.act("wf_add", arg="send a message to #demo on slack")
check("flow", "add a step", len(a.active["steps"]) == n0 and a.active["steps"][-1]["tool"].startswith("SLACK_"), tools(a.active))
a.act("wf_accept")
check("flow", "Use this plan -> normal cards", a.active["pending"]["kind"] == "cards" and not a.active["pending"].get("writes") is None, a.active["pending"])
a.act("cancel")
check("flow", "cancel", a.active["status"] == "cancelled")
t = run(vague["v_david"], wf=False)
check("flow", "toggle OFF: no proposal (previous behaviour)", (t.get("pending") or {}).get("kind") != "workflow" and not t.get("wf"))
t = run(vague["v_david"], cards=False)
check("flow", "classic UI: no proposal; reply never quotes a fragment", (t.get("pending") or {}).get("kind") != "workflow")

# ---------------------------------------------------------------- 3. negatives
G = "negative"
for cid in ("neg_capital", "neg_poem", "neg_cup"):
    txt = next(c["text"] for c in V["negatives"] if c["id"] == cid)
    for cards in (True, False):
        t = run(txt, cards=cards)
        r = a.reply_for(t, t["pending"])
        check(G, f"{cid} ({'cards' if cards else 'classic'}): still no-tool, answer is about the whole request + example", t["pending"]["kind"] == "no_tool" and txt in r and "I can run things like" in r, r[:120])
for cid in ("neg_joke", "neg_pizza", "neg_uber"):
    txt = next(c["text"] for c in V["negatives"] if c["id"] == cid)
    t = run(txt)
    same = True
    if BASE:
        b = BASE[f"cards|{cid}"][0]
        same = [s[0] for s in b[3]] == tools(t) and b[2] == t["pending"]["kind"]
    check(G, f"{cid}: not turned into a workflow; identical to the build before this change", (t["pending"] or {}).get("kind") != "workflow" and same, (tools(t), t["pending"]))
print(f"\n{ok} passed, {fail} failed")
json.dump(rows, open("tests_workflow_results.json", "w"))
sys.exit(1 if fail else 0)
