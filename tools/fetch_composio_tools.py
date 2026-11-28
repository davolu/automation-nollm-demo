import os, json, requests, time, gzip
H={"x-api-key":os.environ["COMPOSIO_API_KEY"]}
out=gzip.open("tools_raw.jsonl.gz","wt");cur=None;n=0
while True:
    p={"limit":1000}
    if cur:p["cursor"]=cur
    for a in range(5):
        try:
            r=requests.get("https://backend.composio.dev/api/v3/tools",headers=H,params=p,timeout=180);r.raise_for_status();d=r.json();break
        except Exception as e: print("retry",a,type(e).__name__);time.sleep(3)
    for it in d["items"]:
        out.write(json.dumps({"slug":it["slug"],"name":it.get("name"),"description":it.get("description"),"human":it.get("human_description"),
          "toolkit":it["toolkit"]["slug"],"tags":it.get("tags"),"dep":it.get("is_deprecated"),"inp":it.get("input_parameters")})+"\n");n+=1
    cur=d.get("next_cursor");print(n,flush=True)
    if not cur or not d["items"]:break
out.close()
