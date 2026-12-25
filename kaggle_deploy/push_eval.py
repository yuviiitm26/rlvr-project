import os
import requests
import json

with open("rlvr_eval.ipynb", "r", encoding="utf-8") as f:
    code_text = f.read()

url = "https://www.kaggle.com/api/v1/kernels/push"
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

_auth, _auth_headers = _kaggle_auth()
headers = {"Content-Type": "application/json", **_auth_headers}

payload = {
    "slug": "yuvrajgosainiitm/rlvr-project-phase-3-eval",
    "title": "RLVR Project Phase 3 Eval",
    "newTitle": "RLVR Project Phase 3 Eval",
    "text": code_text,
    "language": "python",
    "kernelType": "notebook",
    "isPrivate": True,
    "enableGpu": True,
    "enableInternet": True,
    "datasetDataSources": [],
    "competitionDataSources": [],
    "kernelDataSources": ["yuvrajgosainiitm/rlvr-project-phase-2-unsloth"],
    "modelDataSources": []
}

r = requests.post(url, auth=_auth, headers=headers, json=payload)
print("Pushing Eval Notebook to Kaggle...")
if r.status_code == 200:
    print("Success!")
    print(json.dumps(r.json(), indent=2))
else:
    print("Failed!", r.status_code)
    print(r.text)
