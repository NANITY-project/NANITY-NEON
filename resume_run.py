#!/usr/bin/env python3
"""
Continue a run on a new or wiped machine, using only the resume repo.

1. Install the GPU stack (ROCm + a ROCm build of PyTorch), then:
     pip install -U transformers tokenizers huggingface_hub hf_xet numpy gguf
     hf auth login                       (or: export HF_TOKEN=...)
2.   hf download OWNER/RUN-REPO --include "code/*" --local-dir nectar-run
3.   python3 nectar-run/code/resume_run.py

It runs the saved command; --auto-resume then downloads the newest state. The package
versions of the original machine are listed in code/run.json.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

code = Path(__file__).resolve().parent
run = json.loads((code / "run.json").read_text())
os.chdir(code.parent)               # relative paths in the command live next to code/
argv = run["argv"]
if run.get("val_file"):
    v = run["val_file"]
    names = [a.split("=", 1)[0] for a in argv]
    repo = argv[argv.index("--resume-repo") + 1] if "--resume-repo" in argv else next(
        (a.split("=", 1)[1] for a in argv if a.startswith("--resume-repo=")), None)
    if repo is None:
        sys.exit("run.json has a local --val-data file but no --resume-repo to fetch it from")
    from huggingface_hub import hf_hub_download
    local = hf_hub_download(repo, v["repo_path"], repo_type="model", local_dir=".")
    argv = [local if a == v["local_path"] else
            (f"--val-data={local}" if a == "--val-data=" + v["local_path"] else a) for a in argv]
print("[resume_run] python3 train_nanity_fast.py " + " ".join(argv), flush=True)
sys.exit(subprocess.call([sys.executable, str(code / "train_nanity_fast.py"), *argv]))
