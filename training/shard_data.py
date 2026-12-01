#!/usr/bin/env python3
"""
hf_resume.py -- automatic resume-state sync to the Hugging Face Hub + auto-resume.

Used by train_nanity_fast.py via --auto-resume. Re-running the SAME command on a
fresh machine (or after a crash / preemption) picks up where the last upload left off.

What lands in the resume repo (a private *model* repo, separate from --hf-repo):
    state_0001500.pt    full fp32 master weights + AdamW state + step + config
                        (only the newest one is kept; older ones are deleted and the
                        repo history is squashed so old copies stop eating quota)
    train_state.json    step, loss, timestamp, host and the key CLI args of the run

The data position needs no file of its own: it is a pure function of (step, seed,
--batch, --grad-accum, data file), and PackedLoader already restarts from
start_micro = step * grad_accum. check_args() warns if those changed between runs.

Uploads run in ONE background worker, strictly in order. If a newer checkpoint
arrives while an upload is still running, the older pending one is dropped (only
the newest state matters). A failed upload is logged and retried implicitly by the
next save; training is never interrupted. Remote files only appear when HF's commit
is complete, so a half-finished upload can never be picked up by a resume.

Install:  pip install -U huggingface_hub hf_xet      (hf_xet = much faster big uploads)
Login:    hf auth login   (or export HF_TOKEN=...)

Data from the Hub:  --data hf://owner/dataset-repo/path/in/repo.bin   downloads (once)
into ./data/ and trains from that file.
"""
from __future__ import annotations

import json
import os
import platform
import re
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional

STATE_RE = re.compile(r"^state_(\d+)\.pt$")
META_NAME = "train_state.json"
ARGS_NAME = "train_args.json"

# args that must match between runs for the resume to be exact
KEY_ARGS = ("preset", "batch", "grad_accum", "max_seq_len", "lr", "min_lr_ratio",
            "warmup_steps", "steps", "tokens", "seed", "tokenizer", "phase", "weight_decay")
# a mismatch in these moves the data position / changes the schedule
DATA_POSITION_ARGS = {"batch", "grad_accum", "max_seq_len", "seed"}


def _hub():
    try:
        import huggingface_hub as h
        return h
    except ImportError:
        sys.exit("--auto-resume needs huggingface_hub:  pip install -U huggingface_hub hf_xet")


# --------------------------------------------------------------------------- #
# pure helpers (no network)
# --------------------------------------------------------------------------- #

def step_of(name) -> Optional[int]:
    m = STATE_RE.match(Path(str(name)).name)
    return int(m.group(1)) if m else None


def newest(names):
    """-> (step, name) of the highest-step state_*.pt in `names`, or None."""
    best = None
    for n in names:
        s = step_of(n)
        if s is not None and (best is None or s > best[0]):
            best = (s, str(n))
    return best


def args_dict(args) -> dict:
    d = {k: getattr(args, k, None) for k in KEY_ARGS}
    d["data"] = os.path.basename(args.data) if getattr(args, "data", None) else None
    return d


def diff_args(prev: dict, now: dict):
    """-> list of (key, old, new) for every key present in both that differs."""
    out = []
    for k in sorted(set(prev) & set(now)):
        a, b = prev[k], now[k]
        same = (abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
                if isinstance(a, (int, float)) and isinstance(b, (int, float))
                and not isinstance(a, bool) else a == b)
        if not same:
            out.append((k, a, b))
    return out


def write_local_args(out_dir, args):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ARGS_NAME).write_text(json.dumps(args_dict(args), indent=1))


def resolve_data(path, cache_dir="data", token=None):
    """hf://owner/repo/path/in/repo -> local file (downloaded once). Anything else unchanged."""
    if not path or not str(path).startswith("hf://"):
        return path
    parts = str(path)[5:].split("/")
    if len(parts) < 3:
        sys.exit(f"bad data path {path!r}; expected hf://owner/dataset-repo/path/in/repo")
    repo_id, filename = "/".join(parts[:2]), "/".join(parts[2:])
    print(f"[data] fetching {filename} from dataset repo {repo_id} (skipped if already in {cache_dir}/)")
    return _hub().hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset",
                                  local_dir=str(cache_dir), token=token)


# --------------------------------------------------------------------------- #
# graceful stop (SIGINT / SIGTERM -> save at the next step boundary, then exit)
# --------------------------------------------------------------------------- #

class StopFlag:
    def __init__(self):
        self.flag = False
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, self._handle)

    def _handle(self, signum, frame):
        if self.flag:                      # second signal = really stop now
            raise KeyboardInterrupt
        self.flag = True
        print(f"\n[stop] signal {signum}: finishing the current step, saving + uploading the "
              f"state, then exiting (send it again to force-quit)", flush=True)


# --------------------------------------------------------------------------- #
# Hub sync
# --------------------------------------------------------------------------- #

class ResumeSync:
    def __init__(self, repo_id: str, token: Optional[str] = None, private: bool = True,
                 squash: bool = True):
        h = _hub()
        self.h, self.repo_id, self.token, self.squash = h, repo_id, token, squash
        self.api = h.HfApi(token=token)
        self.api.create_repo(repo_id, token=token, private=private, repo_type="model", exist_ok=True)
        self.args: dict = {}                # set by the trainer; stored in train_state.json
        self._cv = threading.Condition()
        self._pending = None
        self._busy = False
        threading.Thread(target=self._run, daemon=True, name="hf-resume-sync").start()
        print(f"[resume-sync] resume state <-> https://huggingface.co/{repo_id}"
              f"{' (private)' if private else ''}")

    # ---- read side ---------------------------------------------------------
    def latest_remote(self):
        files = self.api.list_repo_files(self.repo_id, repo_type="model", token=self.token)
        return newest(files)

    def download(self, name: str, dest_dir) -> Path:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"[auto-resume] downloading {name} from {self.repo_id} ...")
        p = self.h.hf_hub_download(repo_id=self.repo_id, filename=name, repo_type="model",
                                   local_dir=str(dest_dir), token=self.token)
        return Path(p)

    def fetch_meta(self) -> Optional[dict]:
        try:
            p = self.h.hf_hub_download(repo_id=self.repo_id, filename=META_NAME, repo_type="model",
                                       token=self.token, force_download=True)
            return json.loads(Path(p).read_text())
        except Exception:
            return None

    # ---- write side ----------------------------------------------------------
    def submit(self, step: int, path, loss=None):
        """Queue state file `path` for upload. Returns immediately."""
        path = Path(path)
        link = path.with_name(path.name + ".upload")   # hard link: survives save_all()'s cleanup
        try:
            if link.exists():
                link.unlink()
            os.link(path, link)
            src = link
        except OSError:
            src = path
        job = {"step": int(step), "src": src, "orig": path, "loss": loss}
        with self._cv:
            if self._pending is not None:
                self._drop(self._pending)
            self._pending = job
            self._cv.notify_all()

    @staticmethod
    def _drop(job):
        if job["src"] != job["orig"]:
            try:
                job["src"].unlink()
            except OSError:
                pass

    def wait(self):
        with self._cv:
            if self._pending is not None or self._busy:
                print("[resume-sync] waiting for the last state upload to finish ...", flush=True)
            while self._pending is not None or self._busy:
                self._cv.wait(timeout=5)

    def _run(self):
        while True:
            with self._cv:
                while self._pending is None:
                    self._cv.wait()
                job, self._pending, self._busy = self._pending, None, True
            try:
                self._upload(job)
            except Exception as e:
                print(f"[resume-sync] WARNING: upload of step {job['step']} failed "
                      f"(state is still on local disk at {job['orig']}): {e!r}", flush=True)
            finally:
                self._drop(job)
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()

    def _upload(self, job):
        step, name = job["step"], f"state_{job['step']:07d}.pt"
        t0 = time.time()
        size = job["src"].stat().st_size / 1e9
        print(f"[resume-sync] uploading {name} ({size:.1f} GB) ...", flush=True)
        self.api.upload_file(path_or_fileobj=str(job["src"]), path_in_repo=name,
                             repo_id=self.repo_id, repo_type="model", token=self.token,
                             commit_message=f"resume state step {step}")
        meta = {"step": step, "state_file": name, "loss": job["loss"], "args": self.args,
                "uploaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "host": platform.node()}
        self.api.upload_file(path_or_fileobj=json.dumps(meta, indent=1).encode(),
                             path_in_repo=META_NAME, repo_id=self.repo_id, repo_type="model",
                             token=self.token, commit_message=f"train_state step {step}")
        print(f"[resume-sync] uploaded {name} in {time.time() - t0:.0f}s", flush=True)
        # new state is safely on the Hub -> drop older ones, then squash so their LFS blobs are freed
        olds = [f for f in self.api.list_repo_files(self.repo_id, repo_type="model", token=self.token)
                if (step_of(f) is not None and step_of(f) < step)]
        for f in olds:
            self.api.delete_file(f, repo_id=self.repo_id, repo_type="model", token=self.token,
                                 commit_message=f"drop old {f}")
        if olds and self.squash:
            try:
                self.api.super_squash_history(repo_id=self.repo_id, repo_type="model", token=self.token)
            except Exception as e:
                print(f"[resume-sync] (squash skipped: {e!r})", flush=True)


# --------------------------------------------------------------------------- #
# choose what to resume from
# --------------------------------------------------------------------------- #

def pick_resume(out_dir, sync: ResumeSync, args) -> Optional[str]:
    """Newest of {local out_dir/state_*.pt, Hub state}. Downloads the Hub one if it is newer.
    Returns a path for --resume, or None to start fresh."""
    out_dir = Path(out_dir)
    local = newest([p.name for p in out_dir.glob("state_*.pt")]) if out_dir.is_dir() else None
    remote, remote_err = None, None
    try:
        remote = sync.latest_remote()
    except Exception as e:
        remote_err = e
    if remote_err is not None and local is None:
        sys.exit(f"[auto-resume] cannot reach the Hub ({remote_err!r}) and there is no local state; "
                 f"refusing to start from scratch by accident. Fix the connection/login and re-run.")
    if remote_err is not None:
        print(f"[auto-resume] WARNING: Hub unreachable ({remote_err!r}); using local state only")
    if local is None and remote is None:
        print("[auto-resume] no saved state locally or on the Hub -> starting fresh")
        return None

    prev = None
    if remote is not None and (local is None or remote[0] > local[0]):
        path, step, src = sync.download(remote[1], out_dir), remote[0], f"Hub ({sync.repo_id})"
        meta = sync.fetch_meta()
        prev = (meta or {}).get("args")
    else:
        path, step, src = out_dir / local[1], local[0], "local disk"
    if prev is None and (out_dir / ARGS_NAME).is_file():
        try:
            prev = json.loads((out_dir / ARGS_NAME).read_text())
        except Exception:
            prev = None

    print(f"[auto-resume] resuming from step {step} ({src}): {path}")
    if prev:
        for k, old, new in diff_args(prev, args_dict(args)):
            tag = ("  <-- data position will NOT line up with the previous run"
                   if k in DATA_POSITION_ARGS and not getattr(args, "shards", None) else "")
            print(f"[auto-resume] WARNING: --{k.replace('_', '-')} changed: {old!r} -> {new!r}{tag}")
    return str(path)
