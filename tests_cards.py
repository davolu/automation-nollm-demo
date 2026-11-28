"""Logic tests for the step-card layer (no browser). Usage: venv/bin/python tests_cards.py"""
import tempfile, sys
import engine, cards

a = engine.Agent(memory_path=tempfile.mktemp(suffix=".json")); a.cards = True
ok = fail = 0


def check(name, cond, info=""):
    global ok, fail
    ok, fail = ok + (1 if cond else 0), fail + (0 if cond else 1)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info and not cond else ""))


def plan(msg):
    a.reset(); a.handle(msg); return a.active


# 1 validation: typed text is never a file; ranges and enums are enforced
F = lambda **k: {"name": "x", "label": "X", "required": True, "kind": "text", "desc": "", "enum": None, "min": None, "max": None, "maxlen": None, "fmt": None, "item": None, **k}
check("typed 'Binary' is not a file", cards.validate(F(kind="file"), "Binary")[0] == "invalid")
check("upload counts as a file", cards.validate(F(kind="file"), {"upload": "a.png", "size": 3})[0] == "ok")
check("binding counts as a file", cards.validate(F(kind="file"), "{{s1.url}}")[0] == "ok")
check("int range", cards.validate(F(kind="int", min=1, max=5), "9")[0] == "invalid" and cards.validate(F(kind="int", min=1, max=5), "3")[0] == "ok")
check("enum", cards.validate(F(kind="select", enum=["a", "b"]), "c")[0] == "invalid")
check("http link for media url", cards.validate(F(kind="media_url"), "not a url")[0] == "invalid" and cards.validate(F(kind="media_url"), "https://x.io/a.png")[0] == "ok")
check("email", cards.validate(F(kind="email"), "joe")[0] == "invalid" and cards.validate(F(kind="email"), "j@x.io")[0] == "ok")

# 2 two-step image -> instagram plan: link, request text, picker
t = plan("Generate an image of a sunset over Lagos then post it to my Instagram with the caption 'Lagos vibes'")
s1, s2 = t["steps"]
check("step 2 image link bound to step 1 url", any(cards.is_bound(v) and "s1.url" in v for v in s2["args"].values()), s2["args"])
check("edge s1->s2", ("s1", "s2") in t["edges"])
check("caption from request", "Lagos vibes" in str(s2["args"]), s2["args"])
check("prompt from request", "sunset" in str(s1["args"]).lower(), s1["args"])
check("ig user id is a picker with a list tool",
      any(f["name"] == "ig_user_id" and f["kind"] == "id" and f.get("list_tool") for f in cards.build_fields(a.index.by_name[s2["tool"]], a)))
check("run blocked while id missing", not cards.step_ready(a, s2))
bad = a.run_cards(); check("run_cards refuses", "Not yet" in bad, bad)
a.set_arg("s2", "ig_user_id", "ig_123")
check("run unlocked once ids are filled", cards.step_ready(a, s2) and cards.step_ready(a, s1))
r = a.act("run")[0]; check("run executes (simulated)", "dry run" in r.lower() and "INSTAGRAM" in r, r)

# 3 swapping a tool re-prefills from schema (enum single/example, list tool, file required)
t = plan("Generate an image of a sunset over Lagos")
a.swap_tool("s1", "DREAMSTUDIO_GENERATE_IMAGE_FROM_IMAGE")
s = a.active["steps"][0]; v = cards.validate_step(a, s)
check("engine id prefilled from the description example", s["args"].get("engine_id") == "stable-diffusion-v1-5", s["args"])
check("init image still required (needs upload/link)", v["init_image"][0] == "missing")
check("prompt list prefilled from request", s["args"].get("text_prompts") == ["sunset over Lagos"], s["args"])

# 4 other apps/wording: no app-specific code paths
t = plan("post 'deploy done' in #eng on slack")
s = t["steps"][0]; check("slack message + channel prefilled", s["args"].get("channel") == "eng" and "deploy done" in str(s["args"]), s["args"])
t = plan("create a google doc titled Notes and email the link to joe with gmail")
s1, s2 = t["steps"]
check("docs->gmail: body linked to the doc link", any(cards.is_bound(v) for v in s2["args"].values()), s2["args"])
check("recipient email field validated", cards.validate_step(a, s2)["recipient_email"][0] == "ok", s2["args"])

# 5 edit scoping: "change the caption" touches only the caption
t = plan("Generate an image of a sunset over Lagos then post it to my Instagram with the caption 'Lagos vibes'")
a.handle("change the caption to 'Hello'")
s1, s2 = a.active["steps"]
check("chat edit updates the caption only", s2["args"].get("caption") == "Hello" and "Hello" not in str(s1["args"]), (s1["args"], s2["args"]))
print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
