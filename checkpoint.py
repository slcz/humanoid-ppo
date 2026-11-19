import os

os.environ.setdefault("HF_HOME", ".hf-cache")

from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from huggingface_hub.utils import disable_progress_bars

disable_progress_bars()

RUNS = Path("runs")


def load_env(path=".env"):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def push_file(path, remote):
    load_env()
    repo = os.environ.get("HF_MODEL_REPO")
    token = os.environ.get("HF_TOKEN")
    if not repo or not token:
        print("HF_MODEL_REPO or HF_TOKEN missing; checkpoint not uploaded")
        return False
    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=remote,
        repo_id=repo,
        repo_type="model",
    )
    print("uploaded", remote, "to", repo)
    return True


def pull_file(remote):
    load_env()
    repo = os.environ.get("HF_MODEL_REPO")
    token = os.environ.get("HF_TOKEN")
    if not repo or not token:
        return None
    try:
        return hf_hub_download(
            repo_id=repo, filename=remote, repo_type="model", token=token
        )
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    except Exception as error:
        print("checkpoint pull failed:", error)
        return None
