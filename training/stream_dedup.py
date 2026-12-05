#!/usr/bin/env python3
"""
stream_dedup.py

Global exact (normalized) document dedup for parquet datasets on the Hugging Face Hub:
pull shards -> dedup in parallel against one shared hash table -> push deduped shards
to another dataset repo. Same style as stream_tokenize.py: resumable, atomic commits,
nothing is kept on disk except the shard currently being processed.

How it is fast
* One worker process per shard-in-flight does download -> parquet batches -> hash -> filter
  -> zstd parquet -> upload, so network, CPU and upload all overlap across shards.
* All workers share ONE open-addressing table of 64-bit doc hashes (anonymous shared mmap,
  8 bytes/slot). Probing/insert is vectorised numpy over a whole batch (~131k docs) under a
  lock held for tens of ms; hashing (the expensive part) runs outside the lock.
* No sorting of the whole corpus, no Python set, no datasets-library row iteration.

Resume / consistency
* Each output shard is committed together with a sidecar `_hashes/<shard>.npy` holding the
  hashes of the docs it kept (8 B/doc). Presence of the sidecar == shard done.
* On start, all sidecars in the output repo are loaded into the table (this also makes
  several sources into one output repo dedup against each other: use different --out-prefix).
* Re-run the same command after a crash / Ctrl-C. Nothing partial is ever committed.

Which copy of a duplicate survives depends on worker timing (non-deterministic), which is fine.

Install:   pip install -U pyarrow numpy huggingface_hub xxhash hf_xet
Login:     hf auth login   (or HF_TOKEN)
Example:
    python stream_dedup.py \
        --dataset HuggingFaceFW/fineweb --data-files "sample/100BT/*.parquet" \
        --out-repo YOURNAME/fineweb-dedup --expected-docs 2e8
Defaults: --norm light (lowercase + collapse whitespace before hashing), --text-field text.
"""
import os

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")  # faster up/downloads with hf_xet

import argparse
import fnmatch
import json
import mmap
import multiprocessing as mp
import shutil
import sys
import time

import numpy as np

try:
    import xxhash

    _h64 = xxhash.xxh3_64_intdigest
    HASH_NAME = "xxh3_64"
except ImportError:  # slower fallback
    import hashlib

    def _h64(b):
        return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")

    HASH_NAME = "blake2b_64"

CTX = mp.get_context("fork")  # table + lock are inherited by workers (Linux)
G = {}  # shared state, populated BEFORE the pool forks


# ----------------------------------------------------------------------------
# shared hash table
# ----------------------------------------------------------------------------
def make_table(slots):
    buf = mmap.mmap(-1, slots * 8)  # anonymous MAP_SHARED, lazily allocated, zero-filled
    G["buf"] = buf
    G["table"] = np.frombuffer(buf, dtype=np.uint64)
    G["mask"] = slots - 1
    G["limit"] = int(slots * 0.75)
    G["lock"] = CTX.Lock()
    G["count"] = CTX.RawValue("q", 0)


def probe_insert(keys):
    """Vectorised linear-probing insert. keys: uint64, no zeros (0 = empty slot).
    Returns bool[n]: True where this key was not present before (first occurrence wins,
    also for duplicates inside `keys`). Caller holds the lock."""
    table, mask = G["table"], G["mask"]
    n = keys.size
    is_new = np.zeros(n, dtype=bool)
    idx = np.arange(n)
    kk = keys
    ss = (keys & np.uint64(mask)).astype(np.int64)
    while idx.size:
        cur = table[ss]
        hit = cur == kk
        empty = cur == 0
        claimed = np.zeros(idx.size, dtype=bool)
        e = np.flatnonzero(empty)
        if e.size:
            _, first = np.unique(ss[e], return_index=True)  # one winner per empty slot
            w = e[first]
            table[ss[w]] = kk[w]
            is_new[idx[w]] = True
            claimed[w] = True
        cont = ~(hit | claimed)
        # occupied by another key -> next slot; lost a claim -> re-check same slot (now filled)
        ss = np.where(empty, ss, (ss + 1) & mask)
        idx, kk, ss = idx[cont], kk[cont], ss[cont]
    return is_new


def dedup_hashes(h):
    h[h == 0] = 1
    with G["lock"]:
        if G["count"].value + h.size > G["limit"]:
            raise RuntimeError("hash table is >75% full: re-run with a larger --expected-docs")
        new = probe_insert(h)
        G["count"].value += int(new.sum())
    return new


def hash_texts(texts, norm):
    if norm == "none":
        it = (_h64((t or "").encode("utf-8", "replace")) for t in texts)
    else:
        it = (_h64(" ".join((t or "").lower().split()).encode("utf-8", "replace")) for t in texts)
    return np.fromiter(it, dtype=np.uint64, count=len(texts))


# ----------------------------------------------------------------------------
# worker: one shard end to end
# ----------------------------------------------------------------------------
def retry(fn, what, tries=8):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors, rate limits, ...
            wait = min(120, 3 * 2**i)
            print(f"[retry] {what} failed ({type(e).__name__}: {e}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {what}")


def work(rel):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    a = G["args"]
    pa.set_cpu_count(2)  # many workers: keep arrow's own thread pools small
    pa.set_io_thread_count(4)
    tmp = os.path.join(a.tmp, f"w{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    out_rel = f"{a.out_prefix}/{rel}" if a.out_prefix else rel
    out_local, side_local = os.path.join(tmp, "out.parquet"), os.path.join(tmp, "hashes.npy")
    local = None
    t0 = time.time()
    try:
        local = retry(lambda: hf_hub_download(a.dataset, rel, repo_type="dataset",
                                              local_dir=os.path.join(tmp, "in")), f"download {rel}")
        t_dl = time.time() - t0
        pf = pq.ParquetFile(local)
        if a.text_field not in pf.schema_arrow.names:
            raise RuntimeError(f"{rel}: no column {a.text_field!r}; columns: {pf.schema_arrow.names}")
        col = pf.schema_arrow.get_field_index(a.text_field)
        writer = pq.ParquetWriter(out_local, pf.schema_arrow, compression="zstd", compression_level=3)
        kept, n_in, n_out = [], 0, 0
        for rb in pf.iter_batches(batch_size=a.batch_rows):
            h = hash_texts(rb.column(col).to_pylist(), a.norm)
            new = dedup_hashes(h)
            kept.append(h[new])
            n_in += h.size
            k = int(new.sum())
            n_out += k
            if k:
                writer.write_batch(rb.filter(pa.array(new)) if k < h.size else rb)
        writer.close()
        np.save(side_local, np.concatenate(kept) if kept else np.empty(0, dtype=np.uint64))
        t_proc = time.time() - t0 - t_dl

        def commit():
            ops = [CommitOperationAdd(path_in_repo=out_rel, path_or_fileobj=out_local),
                   CommitOperationAdd(path_in_repo=f"_hashes/{out_rel}.npy", path_or_fileobj=side_local)]
            HfApi().create_commit(repo_id=a.out_repo, repo_type="dataset", operations=ops,
                                  commit_message=f"{out_rel}: {n_in:,} -> {n_out:,} docs")

        t1 = time.time()
        retry(commit, f"upload {out_rel}")
        return dict(rel=rel, n_in=n_in, n_out=n_out, bytes_in=os.path.getsize(local),
                    t_dl=t_dl, t_proc=t_proc, t_up=time.time() - t1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="source HF dataset id, e.g. HuggingFaceFW/fineweb")
    ap.add_argument("--data-files", default="*.parquet",
                    help='glob over repo file paths, e.g. "sample/100BT/*.parquet" or "data/CC-MAIN-2024-*/*"')
    ap.add_argument("--out-repo", required=True, help="destination HF dataset repo, e.g. you/fineweb-dedup")
    ap.add_argument("--out-prefix", default="", help="folder in the output repo (use one per source when sharing a repo)")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--norm", choices=["light", "none"], default="light",
                    help="light: lowercase + collapse whitespace before hashing; none: exact bytes")
    ap.add_argument("--expected-docs", type=lambda s: int(float(s)), default=200_000_000,
                    help="upper bound on docs kept across the whole output repo; table = 16 bytes/doc of RAM")
    ap.add_argument("--workers", type=int, default=min(32, (os.cpu_count() or 8) * 2),
                    help="shards in flight (I/O bound, so >cores is fine). Each needs ~2x shard size of --tmp disk")
    ap.add_argument("--batch-rows", type=int, default=131072)
    ap.add_argument("--tmp", default="/tmp/stream_dedup", help="scratch dir (try /dev/shm if RAM allows)")
    ap.add_argument("--max-files", type=int, default=0, help="only process the first N shards (testing)")
    ap.add_argument("--public", action="store_true", help="create the output repo as public (default: private)")
    return ap


def main():
    a = build_parser().parse_args()
    slots = 1 << (max(a.expected_docs * 2, 1 << 20) - 1).bit_length()
    print(f"[table] {slots:,} slots = {slots * 8 / 2**30:.1f} GiB RAM, capacity ~{G.get('limit', int(slots * .75)):,} docs", flush=True)
    os.makedirs(a.tmp, exist_ok=True)
    make_table(slots)
    G["args"] = a
    pool = CTX.Pool(a.workers)  # fork now, before any hub/arrow threads exist

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    api.create_repo(a.out_repo, repo_type="dataset", private=not a.public, exist_ok=True)

    # consistency guard: hash algo / normalisation must not change between runs
    meta = {"hash": HASH_NAME, "norm": a.norm}
    try:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(a.out_repo, "dedup_meta.json", repo_type="dataset", force_download=True)) as f:
            old = json.load(f)
        if old != meta:
            sys.exit(f"output repo was built with {old}, this run uses {meta}; refusing to mix")
    except Exception as e:
        if isinstance(e, SystemExit):
            raise
        api.upload_file(path_or_fileobj=json.dumps(meta).encode(), path_in_repo="dedup_meta.json",
                        repo_id=a.out_repo, repo_type="dataset")

    src = sorted(f for f in api.list_repo_files(a.dataset, repo_type="dataset")
                 if f.endswith(".parquet") and fnmatch.fnmatch(f, a.data_files))
    if a.max_files:
        src = src[: a.max_files]
    if not src:
        sys.exit(f"no parquet files in {a.dataset} match {a.data_files!r}")

    out_files = api.list_repo_files(a.out_repo, repo_type="dataset")
    sidecars = [f for f in out_files if f.startswith("_hashes/") and f.endswith(".npy")]
    done = {f[len("_hashes/"):-len(".npy")] for f in sidecars}
    pre = f"{a.out_prefix}/" if a.out_prefix else ""
    todo = [r for r in src if pre + r not in done]
    print(f"[plan] {len(src)} source shards, {len(src) - len(todo)} already done, {len(todo)} to do", flush=True)

    if sidecars:  # rebuild table from everything already committed
        t = time.time()
        d = snapshot_download(a.out_repo, repo_type="dataset", allow_patterns=["_hashes/*"],
                              local_dir=os.path.join(a.tmp, "side"), max_workers=16)
        loaded = 0
        for f in sidecars:
            arr = np.load(os.path.join(d, f))
            for i in range(0, arr.size, 1 << 23):
                dedup_hashes(arr[i: i + (1 << 23)].copy())
            loaded += arr.size
        shutil.rmtree(os.path.join(a.tmp, "side"), ignore_errors=True)
        print(f"[resume] loaded {loaded:,} hashes from {len(sidecars)} sidecars in {time.time() - t:.0f}s", flush=True)

    t0 = time.time()
    tot_in = tot_out = tot_bytes = 0
    try:
        for i, r in enumerate(pool.imap_unordered(work, todo, chunksize=1), 1):
            tot_in += r["n_in"]; tot_out += r["n_out"]; tot_bytes += r["bytes_in"]
            el = time.time() - t0
            print(f"[{i}/{len(todo)}] {r['rel']}: {r['n_in']:,} -> {r['n_out']:,} "
                  f"(dl {r['t_dl']:.0f}s, proc {r['t_proc']:.0f}s, up {r['t_up']:.0f}s) | "
                  f"total {tot_in / el / 1e6:.2f}M docs/s, {tot_bytes / el / 1e6:.0f} MB/s in, "
                  f"removed {100 * (1 - tot_out / max(tot_in, 1)):.1f}%", flush=True)
    except BaseException as e:
        pool.terminate()
        print(f"\n[abort] {type(e).__name__}: {e}\nNothing partial was committed; re-run the same command to resume.", flush=True)
        sys.exit(1)
    pool.close()
    pool.join()
    print(f"[finished] {tot_in:,} docs in, {tot_out:,} kept ({100 * (1 - tot_out / max(tot_in, 1)):.1f}% removed) "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
