import os
import requests
import json
import base64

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
    "slug": "yuvrajgosainiitm/rlvr-project-eval",
    "title": "RLVR Project - Evaluation",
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

print("Pushing Eval Notebook to Kaggle...")
response = requests.post(url, auth=_auth, headers=headers, json=payload)

if response.status_code == 200:
    print("Success!")
    print(json.dumps(response.json(), indent=2))
else:
    print(f"Error {response.status_code}: {response.text}")
