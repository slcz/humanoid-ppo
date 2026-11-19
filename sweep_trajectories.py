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

COMMITS = [
    "3d8ef52266684d3ab11184837daaaaec81a4f84c",
    "202644bf70d076ee7d1d26cf85030c414702a9ed",
    "002ddb8e8f9a0de9a108584dc05dc59599d8a73c",
    "d6ec4ca75ecbe14d814e7493faaf1efc09dd5b15",
    "67d0ce93fe298e9774668210e88152bdcea266c4",
    "caad08c89197e4249b6a16668b2a322b9cfc3f21",
    "80bc6b0e4ab7dd687cc3fac6f97ac9df16bc786c",
    "a55b893ba3a64eb965b244e420b12c5c5ad82ffd",
    "934935fe41eac5adccb41cff3cb3e1e84dcdd10e",
    "fa5356a22a75404ebd55502a3d31d53de852f3a0",
]
for order, sha in enumerate(COMMITS):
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
