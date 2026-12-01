"""
shard_data.py -- train from the flat token shards written by stream_tokenize.py.

Source layout (a HF dataset repo, or a local folder with the same layout):
    <prefix>/meta.json                 dtype, vocab_size, eos_id, eos_token
    <prefix>/<prefix>_00000.bin ...    flat token ids, EOS after every document
    tokenizer.json                     optional, used for the tokenizer check

How it works
  * Shard files bigger than --shard-slice tokens are read as several PIECES, cut between
    documents, so one huge file cannot fill a whole group.
  * The shard list is a PLAN: a fixed list of groups of --shard-mix pieces. The prefixes
    are interleaved in proportion to how many TOKENS each one has.
  * The plan and the position are stored INSIDE state_*.pt, next to the weights.
    On resume, shards found since the last start are appended as new groups at the end;
    the existing groups never change.
  * One group at a time is split into documents, shuffled, packed into [T]-token rows and
    batched. The next group is downloaded and packed in the background. Finished files
    are deleted
    (a sliced file is kept until its last piece has been used).
  * Documents longer than T are cut into pieces of at most T (nothing is thrown away; only
    the one prediction across each cut is lost).
  * Plain pretraining: every token is a loss target, no token is marked "answer".
  * Optional stable -> decay: shards matching --decay-match are held back from the stable
    phase. Each phase has its own plan and position; the trainer switches at a fixed step.
  * One pass: nothing is repeated. When the plan runs out, the loader ends.
  * Rows left over at the end of a group (fewer than --batch) are not trained on.

Position = (group, batch inside the group). It depends on --batch, --max-seq-len and
--seed, so changing any of them on resume is an error. --grad-accum may change without
moving the position (but it changes what one optimizer step means for --steps).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import packed_data as pdata

DTYPES = {"uint16": np.uint16, "uint32": np.uint32}
FIXED = ("batch", "T", "seed")


# --------------------------------------------------------------------------- #
# where the shards live
# --------------------------------------------------------------------------- #

class ShardStore:
    """spec = hf://owner/repo[/subfolder]  or a local directory."""

    def __init__(self, spec: str, token=None):
        self.token = token
        self.is_hf = spec.startswith("hf://")
        if self.is_hf:
            from huggingface_hub import HfApi
            parts = spec[5:].strip("/").split("/")
            if len(parts) < 2:
                raise ValueError(f"bad --shards {spec!r}; expected hf://owner/dataset-repo[/subfolder]")
            self.repo = "/".join(parts[:2])
            self.sub = "/".join(parts[2:])
            self.api = HfApi(token=token)
            # pin one commit: listing and downloads of this run see the same files
            self.revision = self.api.dataset_info(self.repo, token=token).sha
            self.id = f"hf://{self.repo}" + (f"/{self.sub}" if self.sub else "")
        else:
            self.root = Path(spec)
            if not self.root.is_dir():
                raise ValueError(f"--shards {spec!r} is not a directory (use hf://owner/repo for the Hub)")
            self.id = str(self.root.resolve())

    def list(self) -> dict:
        """-> {relative path: size in bytes}"""
        if not self.is_hf:
            return {p.relative_to(self.root).as_posix(): p.stat().st_size
                    for p in self.root.rglob("*") if p.is_file()}
        out = {}
        pre = self.sub + "/" if self.sub else ""
        for e in self.api.list_repo_tree(self.repo, path_in_repo=self.sub or None, recursive=True,
                                         repo_type="dataset", revision=self.revision, token=self.token):
            size = getattr(e, "size", None)
            if size is not None and e.path.startswith(pre):
                out[e.path[len(pre):]] = size
        return out

    def fetch(self, rel: str, dest_dir: Path, retries: int = 6):
        """-> (local path, True if it is our own copy and may be deleted)"""
        if not self.is_hf:
            return self.root / rel, False
        from huggingface_hub import hf_hub_download
        name = f"{self.sub}/{rel}" if self.sub else rel
        for attempt in range(retries):
            try:
                p = hf_hub_download(self.repo, name, repo_type="dataset", revision=self.revision,
                                    local_dir=str(dest_dir), token=self.token)
                return Path(p), True
            except Exception as e:
                if attempt == retries - 1:
                    raise
                wait = min(300, 5 * 2 ** attempt)
                print(f"[shards] download of {name} failed ({e!r}); retrying in {wait}s", flush=True)
                time.sleep(wait)


# --------------------------------------------------------------------------- #
# the plan
# --------------------------------------------------------------------------- #

def scan(store: ShardStore, cache_dir: Path):
    """-> (meta shared by all prefixes, {shard path: token count})"""
    files = store.list()
    found = {}
    for rel, size in files.items():
        parts = rel.split("/")
        if len(parts) >= 2 and re.fullmatch(re.escape(parts[-2]) + r"_\d+\.bin", parts[-1]):
            found[rel] = size
    if not found:
        raise ValueError(f"no <prefix>/<prefix>_NNNNN.bin shards found in {store.id}")
    shared, shards = None, {}
    for d in sorted({r.rsplit("/", 1)[0] for r in found}):
        if f"{d}/meta.json" not in files:
            raise ValueError(f"{d}/ has shards but no meta.json")
        p, _ = store.fetch(f"{d}/meta.json", cache_dir / "meta")
        m = json.loads(p.read_text())
        cur = {k: m[k] for k in ("dtype", "vocab_size", "eos_id", "eos_token")}
        if shared is None:
            shared = cur
        elif cur != shared:
            raise ValueError(f"{d}/meta.json disagrees with the other prefixes: {cur} != {shared}. "
                             f"All shards must come from the same tokenizer.")
    width = DTYPES[shared["dtype"]]().itemsize
    for rel, size in found.items():
        if size == 0 or size % width:
            raise ValueError(f"{rel}: size {size} is not a whole number of {shared['dtype']} tokens")
        shards[rel] = size // width
    return shared, shards


def _natural(path):
    return path.rsplit("/", 1)[0], int(re.search(r"_(\d+)\.bin$", path).group(1))


def pieces(shards: dict, max_tokens: int) -> list:
    """-> [(unit, tokens)] in file order. A unit is "path" or "path@a:b" (token range;
    the real cut is moved to the next document boundary when the file is read)."""
    out = []
    for rel in sorted(shards, key=_natural):
        n = shards[rel]
        k = max(1, -(-n // max_tokens))
        if k == 1:
            out.append((rel, n))
        else:
            cuts = [n * i // k for i in range(k + 1)]
            out += [(f"{rel}@{a}:{b}", b - a) for a, b in zip(cuts, cuts[1:])]
    return out


def unit_path(unit: str) -> str:
    return unit.split("@", 1)[0]


def interleave(shards: dict, max_tokens: int) -> list:
    """Units ordered so that every prefix is spread evenly, by tokens, over the whole list."""
    by = {}
    for unit, n in pieces(shards, max_tokens):
        by.setdefault(unit_path(unit).rsplit("/", 1)[0], []).append((unit, n))
    keyed = []
    for d, units in by.items():
        total, done = sum(n for _, n in units), 0
        for i, (unit, n) in enumerate(units):
            keyed.append(((done + n / 2) / total, d, i, unit))
            done += n
    return [k[-1] for k in sorted(keyed)]


def split_decay(shards: dict, patterns):
    """-> (stable shards, decay shards). A pattern (shell wildcards) matches a shard's
    folder ("best-wiki", "best-*") or its path ("fineweb-edu/fineweb-edu_0015*.bin").
    Every pattern must match something, so a typo cannot leak the best data into stable."""
    decay, used = {}, set()
    for rel, n in shards.items():
        for pat in patterns:
            if fnmatch.fnmatchcase(rel.rsplit("/", 1)[0], pat) or fnmatch.fnmatchcase(rel, pat):
                decay[rel] = n
                used.add(pat)
    unused = [x for x in patterns if x not in used]
    if unused:
        raise ValueError(f"--decay-match {unused} matches no shard. Upload the decay shards first, "
                         f"or fix the pattern. Folders found: {sorted({r.rsplit('/', 1)[0] for r in shards})}")
    stable = {k: v for k, v in shards.items() if k not in decay}
    if not stable:
        raise ValueError("--decay-match matches every shard; nothing is left for the stable phase")
    return stable, decay


def make_plan(shards: dict, mix: int, meta: dict, batch: int, T: int, seed: int,
              slice_tokens: int = 110_000_000) -> dict:
    order = interleave(shards, slice_tokens)
    return {"version": 2, "slice": slice_tokens, "meta": meta, "mix": mix, "batch": batch, "T": T, "seed": seed,
            "groups": [order[i:i + mix] for i in range(0, len(order), mix)],
            "tokens": dict(shards)}


def update_plan(plan: dict, shards: dict, meta: dict, batch: int, T: int, seed: int) -> int:
    """Check a saved plan against what is there now; append new shards. -> number appended."""
    now = {"batch": batch, "T": T, "seed": seed}
    bad = [f"{k}: {plan[k]} -> {now[k]}" for k in FIXED if plan[k] != now[k]]
    if bad:
        raise ValueError("these settings move the saved data position and cannot change on resume: "
                         + ", ".join(bad))
    if plan["meta"] != meta:
        raise ValueError(f"shard tokenizer metadata changed: {plan['meta']} -> {meta}")
    for rel, n in plan["tokens"].items():
        if rel not in shards:
            raise ValueError(f"shard {rel} is in the saved plan but no longer in the source")
        if shards[rel] != n:
            raise ValueError(f"shard {rel} changed size ({n} -> {shards[rel]} tokens) since it was planned")
    added = {p: n for p, n in shards.items() if p not in plan["tokens"]}
    new = interleave(added, plan["slice"])
    plan["groups"] += [new[i:i + plan["mix"]] for i in range(0, len(new), plan["mix"])]
    plan["tokens"].update(added)
    return len(added)


def check_tokenizer(store: ShardStore, meta: dict, tok, model_vocab: int, cache_dir: Path):
    if meta["vocab_size"] > model_vocab:
        raise ValueError(f"shards use vocab {meta['vocab_size']} but the model has only {model_vocab}")
    hint = "  Pass the tokenizer used to make the shards with --tokenizer."
    if len(tok) != meta["vocab_size"] or tok.convert_tokens_to_ids(meta["eos_token"]) != meta["eos_id"]:
        raise ValueError(f"--tokenizer does not match the shards: vocab {len(tok)} vs {meta['vocab_size']}, "
                         f"{meta['eos_token']!r} -> {tok.convert_tokens_to_ids(meta['eos_token'])} "
                         f"vs {meta['eos_id']}." + hint)
    if "tokenizer.json" in store.list():
        from tokenizers import Tokenizer
        p, _ = store.fetch("tokenizer.json", cache_dir / "meta")
        if Tokenizer.from_file(str(p)).get_vocab() != tok.get_vocab():
            raise ValueError("--tokenizer has a different token->id table than the tokenizer.json "
                             "stored with the shards." + hint)


# --------------------------------------------------------------------------- #
# one group -> packed rows
# --------------------------------------------------------------------------- #

class _GroupDocs:
    """Documents (cut to <= T) of several flat shards, for packed_data._pack."""

    def __init__(self, arrays, eos_id: int, T: int, vocab: int):
        self.arrays = arrays
        spans = []
        for k, a in enumerate(arrays):
            if int(a.max()) >= vocab:
                raise ValueError(f"shard contains token id {int(a.max())} >= vocab_size {vocab}")
            ends = np.flatnonzero(a == eos_id) + 1
            if not len(ends) or ends[-1] != len(a):
                ends = np.append(ends, len(a))
            s = 0
            for e in ends.tolist():
                for c in range(s, e, T):
                    spans.append((k, c, min(c + T, e)))
                s = e
        self.spans = np.asarray(spans, np.int64)
        self._ones = np.ones(T, np.uint8)
        self._zeros = np.zeros(T, np.uint8)

    def __len__(self):
        return len(self.spans)

    def get(self, i):
        k, s, e = self.spans[i]
        return self.arrays[k][s:e], self._ones[:e - s], self._zeros[:e - s]


def _doc_start(a, pos: int, eos_id: int) -> int:
    """First document start at or after token `pos`."""
    if pos <= 0:
        return 0
    i, step = pos - 1, 1 << 16
    while i < len(a):
        hit = np.flatnonzero(a[i:i + step] == eos_id)
        if len(hit):
            return i + int(hit[0]) + 1
        i += step
    return len(a)


class _Group:
    def __init__(self, store, plan, g: int, pad_id: int, work: Path):
        self.dir = Path(tempfile.mkdtemp(prefix=f"group{g:05d}_", dir=work))
        meta, T = plan["meta"], plan["T"]
        # downloads are shared by the pieces of a file, and kept across restarts
        raw = work.parent / "raw" / hashlib.sha256(store.id.encode()).hexdigest()[:12]
        arrays, owned = [], {}
        for unit in plan["groups"][g]:
            rel = unit_path(unit)
            p, mine = store.fetch(rel, raw)
            a = np.memmap(p, dtype=DTYPES[meta["dtype"]], mode="r")
            if len(a) != plan["tokens"][rel]:
                raise ValueError(f"{rel}: expected {plan['tokens'][rel]} tokens, got {len(a)}")
            if "@" in unit:
                lo, hi = (int(x) for x in unit.split("@")[1].split(":"))
                a = a[_doc_start(a, lo, meta["eos_id"]):
                      len(a) if hi >= len(a) else _doc_start(a, hi, meta["eos_id"])]
            if len(a):                      # empty if one document spans the whole piece
                arrays.append(a)
            if mine:
                owned[rel] = p
        docs = _GroupDocs(arrays, meta["eos_id"], T, meta["vocab_size"])
        rng = np.random.default_rng([plan["seed"], g])
        pdata._pack(docs, rng.permutation(len(docs)), T, pad_id, self.dir / "rows",
                    log=lambda *_: None)
        self.rows = pdata.PackedRows(self.dir / "rows", T)
        self.order = rng.permutation(len(self.rows))
        del docs, arrays
        later = {unit_path(u) for group in plan["groups"][g + 1:] for u in group}
        for rel, p in owned.items():
            if rel not in later:            # last piece of this file has been used
                p.unlink(missing_ok=True)

    def close(self):
        self.rows = None
        shutil.rmtree(self.dir, ignore_errors=True)


class _Prefetch(threading.Thread):
    def __init__(self, *a):
        super().__init__(daemon=True)
        self.a, self.result, self.error = a, None, None
        self.start()

    def run(self):
        try:
            self.result = _Group(*self.a)
        except Exception as e:
            self.error = e

    def take(self):
        self.join()
        if self.error:
            raise self.error
        return self.result


# --------------------------------------------------------------------------- #
# loader
# --------------------------------------------------------------------------- #

def remove_stale_runs(cache_dir):
    """Delete scratch folders left by runs that were killed. Folders are named
    run_<pid>_*; one whose process is still alive is left alone."""
    for d in Path(cache_dir).glob("run_*_*"):
        try:
            pid = int(d.name.split("_")[1])
            if pid == os.getpid():
                continue
            os.kill(pid, 0)                     # signal 0: only checks that the pid exists
        except ProcessLookupError:
            print(f"[shards] removing scratch files of a dead run: {d}", flush=True)
            shutil.rmtree(d, ignore_errors=True)
        except (ValueError, PermissionError):
            pass

class ShardLoader:
    """Same batches as packed_data.PackedLoader. Each batch also carries b["data_pos"],
    the position to resume from once that batch has been trained on. (The loader reads
    ahead, so its own internal position must never be saved.)"""

    def __init__(self, store, plan, pad_id: int, cache_dir, position=None, doc_aware=False,
                 need_seg=False, pin=False, depth: int = 6):
        self.store, self.plan, self.pad_id = store, plan, pad_id
        self.doc_aware, self.need_seg, self.pin = doc_aware, need_seg, pin
        self.pos = dict(position or {"group": 0, "batch": 0})
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        remove_stale_runs(cache_dir)
        self.work = Path(tempfile.mkdtemp(prefix=f"run_{os.getpid()}_", dir=cache_dir))
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _put(self, item):
        while not self._stop.is_set():
            try:
                self.q.put(item, timeout=0.5)
                return
            except queue.Full:
                pass

    def _run(self):
        nxt = None
        try:
            g, start, n, B = self.pos["group"], self.pos["batch"], len(self.plan["groups"]), self.plan["batch"]
            while g < n and not self._stop.is_set():
                cur = nxt.take() if nxt else _Group(self.store, self.plan, g, self.pad_id, self.work)
                nxt = (_Prefetch(self.store, self.plan, g + 1, self.pad_id, self.work)
                       if g + 1 < n else None)
                count = len(cur.rows) // B
                if count == 0:
                    raise ValueError(f"group {g} packs into {len(cur.rows)} rows, fewer than --batch {B}; "
                                     f"use a larger --shard-mix or bigger shards")
                print(f"[shards] group {g + 1}/{n} ready ({count} batches, from batch {start}): "
                      f"{', '.join(self.plan['groups'][g])}", flush=True)
                for i in range(start, count):
                    if self._stop.is_set():
                        break
                    idx = np.sort(cur.order[i * B:(i + 1) * B])
                    b = pdata.batch_from_arrays(
                        np.asarray(cur.rows.ids[idx]), np.asarray(cur.rows.fl[idx]),
                        np.asarray(cur.rows.seg[idx]), self.doc_aware, self.need_seg)
                    if self.pin:
                        b = {k: (v.pin_memory() if hasattr(v, "pin_memory") else v) for k, v in b.items()}
                    b["data_pos"] = ({"group": g, "batch": i + 1} if i + 1 < count
                                     else {"group": g + 1, "batch": 0})
                    self._put(b)
                cur.close()
                g, start = g + 1, 0
            self._put(None)
        except Exception as e:
            self._put(e)
        finally:
            if self._stop.is_set():
                if nxt is not None:             # do not leave a half-built next group behind
                    nxt.join()
                    if nxt.result is not None:
                        nxt.result.close()
                shutil.rmtree(self.work, ignore_errors=True)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def close(self):
        self._stop.set()
        self._t.join()                          # may wait for a download that is in flight
        shutil.rmtree(self.work, ignore_errors=True)
