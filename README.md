# Automation assistant without an LLM (dry-run demo)

A Streamlit chat that turns natural-language requests into tool calls over a 279-tool Composio-style catalog. It uses only pretrained **CPU** models — no generative LLM, no fine-tuning, and **no real APIs**. Every action is simulated and labelled "simulated".

Conversation state and memory are **per browser session**. Visitors do not share chats or remembered facts.

**Deploy this on [Streamlit Community Cloud](https://share.streamlit.io)** — see settings below.

Try:

- “create a google doc titled Meeting Notes and email the link to joe with gmail”
- “post 'deploy done' in #eng on slack”
- then “change the channel to #ops” or “send the same to ada”
- “remember my manager is Joe” then “email my manager on outlook saying I'm off on Friday”

Demo contacts (fake `.example` addresses): Sam, Joe, Ada.

Write and risky actions need the **Approve** button. A typed “yes” will not run them.

## Streamlit Community Cloud settings

On [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and create an app with:

| Setting | Value |
|---|---|
| Repository | `davolu/automation-nollm-demo` |
| Branch | `main` |
| Main file path | `app.py` |
| Python version (Advanced) | `3.12` (also pinned in `runtime.txt` as `python-3.12`) |
| App URL (you choose) | e.g. `automation-nollm-demo` |

No secrets are required. The app is dry-run only and never calls Gmail, Slack, or any live API.

First boot downloads three public Hugging Face models (bge-small, MiniLM cross-encoder, GLiNER2) and caches them with `st.cache_resource`. That first load can take several minutes.

## Memory warning (important)

Measured on an 8-vCPU Linux box, fp32, after the full stack was loaded and one request ran:

| Setup | RSS (resident) | Peak (HWM) |
|---|---|---|
| **Current stack (GLiNER2 base, 205M)** | **1758 MB** | **2253 MB** |
| Swap to `urchade/gliner_small-v2.1` (Apache, still a transformer NER) | 1486 MB | 1861 MB |
| Embed + rerank only + `deepset/minilm-uncased-squad2` (Apache/CC-BY, 33M QA) + Streamlit imported | 641 MB | 666 MB |

Streamlit Community Cloud’s free tier is about **1 GB of RAM**. The current GLiNER2 stack is **over that limit** and will likely be killed (OOM) on first load. `gliner_small-v2.1` is also over ~1 GB, so it is not a sufficient swap by itself.

A MiniLM-sized span/QA extractor is the realistic way to fit. That would need an engine change (GLiNER2’s schema API is not the same as a SQuAD model). I have not swapped the model in this repo.

Weight breakdown of the current stack: GLiNER2 ~795 MB, bge-small ~127 MB, MiniLM reranker ~87 MB, plus PyTorch/runtime overhead.

## Models (all run on CPU)

| Stage | Model / library | Licence |
|---|---|---|
| Autocorrect | [symspellpy](https://github.com/mammothb/symspellpy) | MIT |
| Retrieval + turn type | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) + BM25 | MIT / Apache-2.0 |
| Rerank | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Apache-2.0 (see caveat) |
| Argument extraction | [fastino/gliner2-base-v1](https://huggingface.co/fastino/gliner2-base-v1) | Apache-2.0 |
| Dates / numbers | Microsoft Recognizers-Text, dateparser | MIT / BSD-3-Clause |
| Plan wiring | networkx | BSD-3-Clause |

`requirements.txt` installs CPU-only PyTorch from `https://download.pytorch.org/whl/cpu`.

## Licence caveat (MS MARCO)

`cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0 weights) and some embedding models list [MS MARCO](https://microsoft.github.io/msmarco/) in their training data. MS MARCO terms describe the dataset as being for non-commercial research. This is a demo. Before any commercial use, fine-tune on your own tool data or get legal advice.

Use only Apache-suffixed GLiNER variants. GLiNER v0/v1 and unsuffixed `gliner_small` / `gliner_base` / `gliner_medium` are CC-BY-NC; **GLiNER2 base v1 is Apache-2.0**. `urchade/gliner_small-v2.1` is also Apache-2.0.

## Limits (honest)

Look-alike tools in the same app (e.g. Gmail send vs reply vs forward) are the weakest point. “No tool fits” detection is imperfect. Some technical IDs (Notion parent, GitHub SHA) are asked for rather than looked up. Conditions in plans are not evaluated (simulated as true).

This app never calls Gmail, Slack, or any live API, and stores no secrets.

## Run locally

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
