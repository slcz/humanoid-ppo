import os
import subprocess
import sys

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download

import checkpoint

checkpoint.load_env()
repo = os.environ["HF_MODEL_REPO"]
token = os.environ["HF_TOKEN"]
api = HfApi(token=token)

commits = api.list_repo_commits(repo_id=repo, repo_type="model")[:40]
indices = sorted(set(round(i * (len(commits) - 1) / 9) for i in range(10)))
selected = list(reversed(indices))

for order, index in enumerate(selected):
    commit = commits[index]
    sha = commit.commit_id
    local_dir = f"runs/history/{sha[:8]}"
    path = hf_hub_download(
        repo_id=repo,
        filename="latest.pt",
        repo_type="model",
        revision=sha,
        local_dir=local_dir,
        token=token,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    name = f"{order:02d}_{sha[:8]}_iter{state['iteration']}.npz"
    output = f"runs/history/{name}"
    subprocess.run([sys.executable, "record_eval.py", path, output], check=True)
    data = np.load(output)
    print(
        name,
        "frames", len(data["qpos"]),
        "x", round(float(data["qpos"][-1, 0] - data["qpos"][0, 0]), 2),
        flush=True,
    )
    api.upload_file(
        path_or_fileobj=output,
        path_in_repo=f"trajectories/{name}",
        repo_id=repo,
        repo_type="model",
    )
    print("uploaded", name, flush=True)
