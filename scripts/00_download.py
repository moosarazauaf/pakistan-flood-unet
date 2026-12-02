"""Download the hand-labelled Sen1Floods11 subset (Bonafilia et al. 2020, CC BY 4.0) from its public bucket."""
import json, os, urllib.parse, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
API = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
for prefix in ("v1.1/data/flood_events/HandLabeled/S1Hand/", "v1.1/data/flood_events/HandLabeled/LabelHand/", "v1.1/splits/flood_handlabeled/", "v1.1/Sen1Floods11_Metadata.geojson"):
    token, n = None, 0
    while True:
        q = {"prefix": prefix, "maxResults": 1000, "fields": "items(name),nextPageToken"}
        if token:
            q["pageToken"] = token
        d = json.load(urllib.request.urlopen(API + "?" + urllib.parse.urlencode(q)))
        for it in d.get("items", []):
            dst = os.path.join(ROOT, it["name"].replace("v1.1/", "").replace("/", os.sep))
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            urllib.request.urlretrieve("https://storage.googleapis.com/sen1floods11/" + urllib.parse.quote(it["name"]), dst)
            n += 1
        token = d.get("nextPageToken")
        if not token:
            break
    print(prefix, n, "files", flush=True)
