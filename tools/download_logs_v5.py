import os, json
import requests, zipfile, io, os

url = "https://www.kaggle.com/api/v1/kernels/output/download_zip/353340049"
def _kaggle_auth():
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(kaggle_json):
        with open(kaggle_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return (cfg["username"], cfg["key"]), {}
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        raise RuntimeError(
            "Missing Kaggle credentials. Configure ~/.kaggle/kaggle.json "
            "or set the KAGGLE_API_TOKEN environment variable."
        )
    return None, {"Authorization": f"Bearer {token}"}

_auth, headers = _kaggle_auth()
r = requests.get(url, auth=_auth, headers=headers)
with zipfile.ZipFile(io.BytesIO(r.content)) as z:
    z.extractall("kaggle_logs_v5")
    print("Extracted files:", z.namelist())
