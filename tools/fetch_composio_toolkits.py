import os, json, requests
H={"x-api-key":os.environ["COMPOSIO_API_KEY"]}
items=[];cur=None
while True:
    p={"limit":100}
    if cur:p["cursor"]=cur
    r=requests.get("https://backend.composio.dev/api/v3/toolkits",headers=H,params=p,timeout=60).json()
    items+=r["items"];cur=r.get("next_cursor")
    if not cur or not r["items"]:break
json.dump(items,open("toolkits_raw.json","w"))
print(len(items),sum(i["meta"].get("tools_count",0) for i in items))
