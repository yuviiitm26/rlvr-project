import os, json
import requests, re

url = 'https://www.kaggle.com/code/yuvrajgosainiitm/rlvr-project-phase-5'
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
response = requests.get(url, auth=_auth, headers=headers)
print(response.status_code)
matches = set(re.findall(r'"kernelSessionId":\s*(\d+)', response.text))
print('kernelSessionIds:', matches)

if not matches:
    matches = set(re.findall(r'"id":\s*(\d+)', response.text))
    print('ids:', matches)
