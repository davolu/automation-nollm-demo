# Automation assistant without an LLM (prototype, DRY RUN)

A Streamlit chat that turns natural-language requests into tool calls over the **full Composio catalogue: 112,051 tools
in 2,048 apps** (Canva, Instagram, Slack, Gmail, GitHub, Stripe, ... — fetched from the public Composio API, latest toolkit
versions). It uses only pretrained CPU models, with **no fine-tuning and no generative LLM**. You can add your own
tools/apps (see "Custom tools" below).

**Everything is simulated.** No real API is ever called, and no credentials are used or stored. Results are fake,
deterministic and labelled "simulated".

## Run
```bash
cd /workspace/automation-nollm
venv/bin/streamlit run app.py --server.port 8501 --server.address 127.0.0.1
# open http://127.0.0.1:8501 (local to the box only; no tunnel, no public deploy)
```
The first page load downloads/loads the models (about 8 s), after which they stay warm.
- Headless tests: `venv/bin/python run_tests.py --file=tests_heldout.json` (or `tests_blind.json`, `tests_new.json`).
- Demo transcripts: `venv/bin/python transcripts.py`.
- UI smoke test: `venv/bin/python smoke_app.py` (uses a temporary memory file).

## Pipeline (`engine.py`)
| Stage | What runs | Licence |
|---|---|---|
| autocorrect | symspellpy word lookup, with a domain dictionary built from the tool catalog. Protected: quotes, emails, URLs, IDs/digits, capitalised names, memory names. Rare real words next to a far more common domain word are fixed ("wether" → "weather"). | MIT |
| turn type | k-NN over bge-small embeddings of labelled example turns (`data/turn_examples.json`), scored by the per-class mean of the 2 nearest examples and masked by dialogue state (e.g. "answer" only when a question is open). Classes: new_request / edit / answer / yes / no / cancel / remember. | MIT |
| split | Candidate cuts at connectives (then, and, after that, ";", ".") **and wherever a new action verb starts** (spaCy `en_core_web_sm` dependency parse, MIT, ~12 MB, ~5 ms: the ROOT verb and every VERB conjunct of an action verb; quoted text is masked first, so verbs inside a payload never cut). A cut is **kept only if both sides independently retrieve a tool with a confident score**. Each clause is ranked with the apps it names (an app named only as the owner of an object, "the YouTube link", does not restrict the clause that posts it to Slack). Without spaCy the engine falls back to "a comma followed by a verb". `if X, Y` becomes a conditional step, `for each X, Y` a loop. | — |
| retrieve | **Two stages.** (1) App shortlist: if the request names an app (app names/aliases come from the catalogue metadata: slug, display name, URL), candidates are restricted to exactly those apps; otherwise the 30 best apps by best-tool similarity + app-description similarity. (2) Inside the shortlist: BM25 (sparse matrix built offline) + `BAAI/bge-small-en-v1.5` (int8 embeddings of "App: action words. Title." precomputed offline) fused by reciprocal-rank fusion, top 32. | MIT / Apache |
| rerank | `cross-encoder/ms-marco-MiniLM-L6-v2` on "how do I …?" queries, fused as `CE + 50 × bge cosine − action-class penalty`. Near-duplicate tools in different apps (cosine ≥ 0.93, e.g. bundle/`_mcp` variants) are collapsed to the app with fewer tools. Below a calibrated threshold the reply is "no tool"; a close top-2 makes it ask which one (buttons); your pick is saved as an app preference. | Apache (see caveat) |
| extract | `fastino/gliner2-base-v1` structured extraction, using each parameter's name + description as the field and the tool action as the structure name. Fallbacks: quoted text → message body, `#tag` → channel, known contacts/emails → required recipient. App names are never values. | Apache |
| normalise | Recognizers-Text (dates/times relative to now, Africa/Lagos), then dateparser on the extracted span, number parsing, contacts from memory for email-type params. | MIT / BSD |
| wire | networkx DAG. A later step that says "it / its link / the file / the results…" binds an unfilled (or reference-valued) parameter to an earlier step's output field (`id`, `url`, `name`, `content`), matched by embedding similarity and resolved at execution time (late binding). Conditions/loops add an ordering edge. | BSD |
| gate | Asks for missing required values (one at a time) and for unknown contacts' emails (then remembers them), asks when the top-2 tools are close, shows the plan, and requires the **Approve button** for any write/risky step or multi-step plan. A typed "yes" can only run read-only plans. | — |
| execute | DRY RUN: deterministic fake results (ids, links, item lists). Conditions are "assumed TRUE (simulated)". | — |
| reply | Templates. | — |

**Follow-ups** edit the stored task state. "actually cc Joe" appends to cc and never replaces the main recipient. "change the channel to #ops" or "make it 4pm instead" replace a value. "use outlook instead" re-ranks inside the new app. "send the same to Ada" copies the finished task, reuses unchanged steps' results and re-runs only what changed. "cancel / never mind" cancels.

**Memory** lives in `memory.json`, seeded from `data/memory_seed.json` with 3 fake demo contacts. Examples: "remember my manager is Joe" ("my manager" is then substituted) and "remember Kemi's email is kemi@x.com".

Tunables are at the top of `engine.py` and were set on the dev probes (`dev_probe.py`, `dev_retrieval.py`), not on the test files.

## Catalogue and generic checks (nothing is specific to one app or sentence)
- **Catalogue**: `data/full/` (about 79 MB): per-app gzip shards with full parameter schemas (loaded on demand), a compact tool
  table, a sparse BM25 matrix, int8 tool embeddings (43 MB) and app embeddings. Everything is precomputed offline, so start-up
  only loads files.
- **App names** are derived from catalogue metadata (plus a few extra aliases in `data/app_aliases.json`), added to the
  spell-checker dictionary and protected from autocorrect (so "canva" is never turned into "canvas"). Common-English-word
  apps (Monday, Notion, Zoom, ...) only count when the request uses them like an app name ("on monday", "in notion") and
  GLiNER2 tags the span as an app/service; "next monday" is a date.
- **Unknown app**: if the request names a service that is not in the catalogue, the reply says it is unavailable and offers to
  continue with the remaining steps (or skip it).
- **Action class** (read / create / update / delete): the request's verb is compared with each tool's class (from a verb lexicon
  `data/verb_seeds.json` + the catalogue's read-only/create/update hints). A mismatch is penalised, delete↔other most strongly,
  so "delete…" does not pick a "create…" tool and vice versa.
- **No-tool threshold** is calibrated on dev probes (`calibrate.py`); the separation is only moderate (see limits).
- **Intent text**: quoted text, #channels, emails, URLs and long numbers are removed before retrieval, so a message body or
  "#office" cannot pull in an unrelated app.

### Custom tools
Add your own tools/apps without touching the catalogue: put them in `data/custom_tools.json` (a list; see
`data/custom_tools.example.json`). Each entry has `name` (`APP_ACTION` upper-case), `app` (slug), `desc`, `params`
(list of `{name, type, required, desc}`), and optionally `title`, `app_name`, `app_desc`, `category`, `risky`, `cls`.
They are merged at load and embedded on the fly (a few ms per tool); a new `app` slug becomes a new app and its name is
protected from autocorrect and can be named in requests.

### Rebuilding the catalogue
```bash
export COMPOSIO_API_KEY=...          # environment variable only; it is never written to a file
python tools/fetch_composio_toolkits.py   # -> toolkits_raw.json
python tools/fetch_composio_tools.py      # -> tools_raw.jsonl.gz (per toolkit, toolkit_versions=latest)
python build_catalog.py                   # -> data/full/* (shards, BM25, verbs, vocab)
python embed_catalog.py                   # -> tool_emb.npy / app_emb.npy (about 6 min on 8 threads)
```

## Measured results (8-vCPU box, 2-4 torch threads, fp32, models warm)
Same test files as before. Tool-name patterns were updated only where the new catalogue renamed or restructured a tool
(originals kept as `*.orig.json`).

| set | old build (279 tools) | full catalogue (112,051 tools) |
|---|---|---|
| blind (20) | 17/20 | **18/20** |
| held-out (32) | 26/32 | **21/32** |
| new unseen (12, `tests_new.json`, written after the engine was fixed) | n/a | **11/12** |

Why held-out fell: 112k tools means far more look-alikes (real tools such as GIST_DELETE_GIST vs GITHUB_DELETE_GIST_COMMENT) and
different required parameters than the toy catalogue (3 "missing value" cases assume parameters the real schema does not
require; 3 "risky/delete" cases now pick a different but plausible tool or lack a risky flag); 2 no-tool cases (see limits).

**Memory** (Streamlit-like process): steady about 1.9-2.1 GB RSS, peak about 2.3 GB while models load (old build: 1.76 GB steady).
Streamlit Community Cloud allows 2.7 GB.

**Latency** per user turn on 2-4 threads: median about 0.5 s, p95 about 1.5 s (rerank ~200 ms, retrieve ~50 ms, extract ~250 ms).
Cold start about 9 s.

These are small hand-written sets. Treat the numbers as a rough signal, not a benchmark.


## Step-card interface (preview)
Open the app with `?ui=cards` (or flip the **🧩 Step-card interface (preview)** toggle under the title). The default chat UI is unchanged.

Chat still builds the plan, but each step is shown as a card (app logo, tool title, a ⇄ swap button with the next-best tools and a
search box) and the inputs are a form generated from that tool's JSON input schema, so nothing is asked one question at a time:

| schema | widget |
|---|---|
| string | text input; textarea for prompt/body/message/caption-like fields |
| enum / single option | select (a single option is filled in) |
| boolean, integer/number (min/max) | toggle, number input with limits |
| array | one entry per line (multi-select if the items are an enum) |
| binary / file-upload / base64 | file uploader or "output of Step N" (typed text such as "Binary" is rejected) |
| media URL | link, upload, or "output of Step N" |
| id | picker filled by a **simulated** call to a list/search tool of the same app (the tool named in the field description, or a read tool whose object noun matches the id's noun) |

Prefill (marked **auto** / **from your request** / **linked**): values extracted from the sentence, the sentence's own words into the
prompt/text/body/caption-like field (chosen by description similarity), defaults, single enum options, config-like examples from the schema or an
"e.g. 'x'" in the description (never emails, links or sentences; opaque ids are left for the picker). Missing required fields are red; optional
ones sit under **More options**. Any field can be linked to an earlier step's output (`url`, `id`, `name`, `content`) from a dropdown; links are
suggested when the earlier step's noun matches the field (image → image url). "At least one of a, b, c must be provided" in a description is
enforced. The Run button is disabled until every required field is valid (type-checked); plans that write something show **Approve & run (simulated)**.
Chat edits ("change the caption to 'X'") update the cards, touching only the field the sentence names.

Ranking also changed (both UIs): a candidate tool that needs an input nothing can supply (required binary/media field with no link or upload in
the request, a create tool with no declared inputs, a required existing-resource id) is penalised, and one that can consume what an earlier step makes
is rewarded. Code: `cards.py` (logic, no Streamlit), `cards_ui.py` (drawing), `enrich_shards.py` (adds enum/default/example/min/max/format to the
shards from the raw catalogue; run once after `build_catalog.py`), `tests_cards.py` (23 logic checks).

## Vague requests -> a proposed workflow (cards UI)
"an agent that can create videos, characters … and edit videos with prompts" is a description, not a task. When the sentence describes a capability
("an agent/app/bot/workflow that can …", "I want a system that …") **and** the normal path would answer no-tool or low confidence (a step scores below 35, the 25th
percentile of the test steps), the cards UI replies "That sounds like a workflow to set up. Here is a plan:" with step cards: the body is cut into capability
clauses (commas / and / can also …), verb-less clauses inherit the previous verb ("create videos, characters" → "create characters"), specification clauses ("it will
be 3-5 minutes long") become notes, each clause is ranked with the normal engine, steps are ordered by data flow (what makes X goes before what needs or edits X),
clauses nothing fits are listed as left out. Buttons: **Use this plan** (→ the normal cards), **Edit** (swap / remove / add a step), **Cancel**. Behind the
**💡 Suggest a workflow for vague requests** toggle (default on; `NOLLM_WORKFLOW=0` turns the default off). Requests that already resolve confidently never reach this code.
The no-tool reply now talks about the whole request (never a split fragment) and shows an example. Code: `workflow.py`, `Agent.propose_workflow`, `cards_ui.render_workflow`;
tests: `tests_workflow.py`.

## Known failures / limits
- **Look-alike tools remain the weakest link.** With 112k tools, many apps have near-twins ("send email" vs "send draft", Trello search vs get cards). Ties ask you to choose; sometimes the right tool is not among the options. Fine-tuning a cross-encoder on tool data with hard negatives is the real fix.
- **"No tool" detection is only moderate.** Negative probes score 17-31, positives 17.7-54, so the threshold (20) is a compromise: "order a pizza" / "book me an uber" can still map to some app's tool.
- "get rid of X" is read as a *get* (read) request, not delete (verb lexicon is word-based).
- GLiNER2 misses some fields; when it does, the assistant asks rather than guessing.
- Technical required params (ids, paths) are always asked for. No lookup step is auto-inserted.
- Conditions are not evaluated (simulated as true). Loops run over 3 fake items.

## Licence caveats
- `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0 weights) and the bge models list MS MARCO in their training data. MS MARCO terms say "non-commercial research purposes only". Before commercial use, fine-tune on your own tool data or get legal advice.
- Use only Apache-suffixed GLiNER variants: GLiNER v0/v1 and the unsuffixed `gliner_small/base/medium` are CC-BY-NC. GLiNER2 base v1 is Apache-2.0.
- Recognizers-Text Python is an alpha port and needs `emoji<2`, which is pinned in the venv.

Conversation state and memory are per Streamlit session (not a shared `memory.json`).
Deployed on Streamlit Community Cloud from github.com/davolu/automation-nollm-demo.

## HTTP API (Railway / Docker)

`api.py` wraps the engine (unchanged) in a FastAPI service, dry run only. See `Dockerfile.api`, `railway.json`, `requirements-api.txt`.
`GET /health`, `GET /apps?q=`, `POST /plan`, `POST /swap`, `POST /suggest`, `POST /workflow`. Optional `X-API-Key` header when `AUTOMATION_API_KEY` is set.
Streamlit Cloud is unaffected (it builds from `requirements.txt` and `app.py`).

### Chat-style planner (`ui` array, A2UI-like)
Every `/plan`, `/swap`, `/answer`, `/optional`, `/edit` response carries `ui` (declarative pieces the client renders in order)
and `next_question` (the id of the active question, or null):
`summary` (trigger/action counts + app strip with per-step status), `trigger` ("When ..." + variables like `{trigger.subject}`),
`question` (one per missing required field; kind text | choice | text_with_variables | date | number | boolean | object),
`optional_fields` (per step, nothing filled), `action_card` (save / test_dry_run / cancel).
- `GET /apps?q=` - catalogue autocomplete: `{slug, name, logo}` for toolkit names, slugs and aliases matching `q`.
- `POST /plan` accepts optional `apps: [toolkit slugs]` (from that autocomplete). Each is a must-include hint: a step is added for that app when a tool of it fits the request. Omitting `apps` leaves behaviour unchanged.
- `POST /answer {session_id, step_id, field, value}` - set a required field (`{trigger.x}` variables are accepted). Object fields accept plain text or a dict of `subfields` (plain text is wrapped into the best string sub-property from the schema); valid JSON is kept as-is. Failures return `error_text`, not a raw schema error.
- `POST /optional {session_id, step_id, field, value}` - set an optional field.
- `POST /edit {session_id, text}` - free-text edits: "remove the Trello step", "send it to #accounts instead", "use Outlook instead".
- `POST /run {session_id}` - dry test run (simulated, nothing is sent).
Triggers: an event clause (when / whenever / once / every time ...) becomes a `kind: "trigger"` step served by a read/list tool
(polled); the catalogue has no Composio trigger metadata or output schemas, so trigger variables are inferred from descriptions.
