"""Create/update a Hugging Face Docker Space running the Damu public demo.

Env: HF_TOKEN (write token), HF_SPACE ("user/space"), optional ANTHROPIC_API_KEY / GEMINI_API_KEY.
Run from the repository root:  python deploy/huggingface/deploy.py
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
HEADER = """---
title: Damu
emoji: 🩻
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Draft radiotherapy tumour contours from CT + report
---

"""
# Public demo: synthetic patients only (no uploads => no patient data), open API, short retention.
DEMO_VARIABLES = {
    "DAMU_AUTH_DISABLED": "true",
    "DAMU_ALLOW_UPLOADS": "false",
    "DAMU_JOB_TTL_HOURS": "2",
    "DAMU_MAX_CONCURRENT_JOBS": "1",
    "DAMU_MAX_QUEUED_JOBS": "10",
    "DAMU_RATE_LIMIT_PER_HOUR": "20",
    "DAMU_MAX_MODEL_CALLS_PER_JOB": "120",
}


def main() -> None:
    token, space = os.environ["HF_TOKEN"], os.environ["HF_SPACE"]
    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    for k, v in DEMO_VARIABLES.items():
        api.add_space_variable(space, k, v)
    for secret in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        if os.environ.get(secret):
            api.add_space_secret(space, secret, os.environ[secret])

    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for item in ("damu", "pyproject.toml", "Dockerfile", ".dockerignore", "LICENSE"):
            src = ROOT / item
            if src.is_dir():
                shutil.copytree(src, dst / item, ignore=shutil.ignore_patterns("__pycache__"))
            elif src.exists():
                shutil.copy2(src, dst / item)
        (dst / "README.md").write_text(HEADER + (ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
        api.upload_folder(folder_path=str(dst), repo_id=space, repo_type="space",
                          commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'local')[:12]}",
                          delete_patterns=["damu/**"])  # drop stale modules, keep Space metadata
    owner, name = space.split("/")
    print(f"Deployed: https://huggingface.co/spaces/{space}  (app: https://{owner}-{name}.hf.space)".lower())


if __name__ == "__main__":
    main()
