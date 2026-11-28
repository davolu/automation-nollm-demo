"""OFFLINE: embed every tool document + app description with bge-small (int8-quantised on disk). Resumable."""
import gzip, json, sys, time
from pathlib import Path
import numpy as np
import models
from catalog import FULL, tool_doc

apps = json.loads((FULL / "apps.json").read_text())
m = json.loads(gzip.open(FULL / "tools_meta.json.gz", "rt").read())
pn = {}
for a in apps:
    for t in json.loads(gzip.open(FULL / "shards" / f"{a['slug']}.json.gz", "rt").read()):
        pn[t["name"]] = [p["name"] for p in t["params"]]
docs = [tool_doc(apps[m["app"][i]]["name"], m["name"][i], m["title"][i], m["desc"][i], pn.get(m["name"][i], [])) for i in range(len(m["name"]))]
E = models.get()["embed"]
E.max_seq_length = 128
t = time.time()
# sort by length so batches are padded tightly
order = np.argsort([len(d) for d in docs])
out = np.zeros((len(docs), 384), np.int8)
B = 4096
for s in range(0, len(docs), B):
    ids = order[s:s + B]
    e = E.encode([docs[i] for i in ids], normalize_embeddings=True, batch_size=128)
    out[ids] = np.round(e * 127).astype(np.int8)
    print(s + len(ids), len(docs), f"{time.time() - t:.0f}s", flush=True)
np.save(FULL / "tool_emb.npy", out)
ae = E.encode([f"{a['name']}: {a['desc']}. Category: {a['cat']}" for a in apps], normalize_embeddings=True, batch_size=128)
np.save(FULL / "app_emb.npy", ae.astype(np.float32))
print("done", out.shape, ae.shape)
