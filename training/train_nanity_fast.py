#!/usr/bin/env python3
"""
train_nanity_fast.py -- high-MFU trainer for NANITY (single GPU, built for MI300X).

Lives NEXT TO train_nanity_fixed.py and imports its tokenizer loader, HF sync and
GGUF export (so those keep working unchanged). Checkpoints are interchangeable
with the old trainer (same parameter names).

What is different from train_nanity_fixed.py (details in each module's docstring):
  1. next-token labels are SHIFTED (the old collate_fn trained logits[t] -> ids[t]).
  2. fixed-shape packed rows (no pad-to-longest, static shapes, no dynamic=True),
     per-document positions + cu_seqlens when flash_attn is installed.
  3. fp32 master weights + bf16 compute (old: pure-bf16 params + AdamW).
  4. compiled pre/post-attention blocks (compiled once, shared by all layers),
     eager attention (flash_attn varlen, or SDPA flash with manual GQA expand).
  5. fused chunked output-projection + CE: never materialises [N, 200064] logits.
  6. no gradient checkpointing by default (--ckpt-layers N / --grad-ckpt to opt in).
  7. --steps / --warmup-steps are OPTIMIZER steps (old: micro-batches). --tokens works too.
  8. --bench N: synthetic-data throughput/MFU/peak-memory probe, no dataset needed.

Not supported here (use train_nanity_fixed.py): LoRA, online --teacher KL.

Typical (200M pipeline/architecture test -- same flow, minutes instead of days):
  python3 train_nanity_fast.py --preset 200m --bench 20 --batch 8 --max-seq-len 2048
  python3 train_nanity_fast.py --preset 200m --phase warmup --data data/pretrain.bin \\
      --out checkpoints/nanity_200m --steps 300 --batch 8 --max-seq-len 2048 --grad-accum 4 \\
      --lr 6e-4 --warmup-steps 20 --save-every 100 --val-every 100 --no-save-state

Resumable on rented GPUs (state auto-uploaded to the Hub; re-run the SAME command anywhere to continue):
  python3 train_nanity_fast.py --preset 1_5b --auto-resume --resume-repo you/nanity-1_5b-resume \\
      --data hf://you/your-dataset/pretrain.bin --tokenizer gpt2 --out checkpoints/r1 --tokens 5e9 ...

From stream_tokenize.py shards (see shard_data.py; --tokenizer MUST be the one the shards were made with):
  python3 train_nanity_fast.py --preset 4b --shards hf://you/your-token-shards --tokenizer you/your-tokenizer \
      --auto-resume --resume-repo you/nanity-resume --out checkpoints/r1 --tokens 12e9 --batch 2 --grad-accum 32
  # stable -> decay on the same mixed data:  --tokens 27e9 --decay-tokens 4e9
  # (add --decay-match 'best-*' only to end on separate folders)

Typical:
  # 1) probe the config (5 minutes, no data needed)
  python3 train_nanity_fast.py --preset 4b --bench 30 --batch 2 --max-seq-len 8192
  # 2) train
  python3 train_nanity_fast.py --preset 4b --phase warmup --data data/pretrain.bin \
      --out checkpoints/nanity_4b --tokens 12e9 --batch 2 --grad-accum 32 --lr 3e-4 \
      --warmup-steps 500 --save-every 500
"""
from __future__ import annotations

import os

# Must be set before the first GPU op. setdefault -> your own exports win.
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HIP_FORCE_DEV_KERNARG", "1")      # lower kernel-launch latency on MI300-class GPUs

import argparse
import atexit
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_here = Path(__file__).parent
sys.path.insert(0, str(_here))

from modeling_nanity import NanityConfig                       # noqa: E402
import train_nanity_fixed as tnf                               # noqa: E402  (tokenizer, HFSync, export_gguf)
from nanity_fast import FastNanity, flops_per_token, peak_tflops_for   # noqa: E402
from fused_ce import fused_linear_ce, linear_ce_per_token      # noqa: E402
import packed_data as pdata                                    # noqa: E402
import hf_resume as hfr                                        # noqa: E402  (--auto-resume)
import shard_data as sdata                                     # noqa: E402  (--shards)


def cosine_lr(step, warmup, total, lr_max, lr_min, decay_start=None):
    """decay_start=None: warmup then cosine over the whole run.
    Otherwise warmup -> flat lr_max -> cosine from decay_start to total."""
    if step < warmup:
        return lr_max * (step + 1) / max(warmup, 1)
    if step >= total:
        return lr_min
    if decay_start is not None:
        if step < decay_start:
            return lr_max
        warmup = decay_start
    p = (step - warmup) / max(total - warmup, 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * p))


# --------------------------------------------------------------------------- #
# checkpoints: small bf16 weights file (export/HF) + full fp32 resume state
# --------------------------------------------------------------------------- #

def save_all(model, opt, step, loss_val, out_dir: Path, cfg, meta, hf, save_state, upload_state,
             rsync=None, data_state=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    wpath = out_dir / f"ckpt_{step:07d}.pt"
    sd = {k: (v.detach().to(torch.bfloat16) if v.is_floating_point() else v)
          for k, v in model.state_dict().items()}
    torch.save({"step": step, "loss": loss_val, "model": sd,
                "nanity_config": cfg.__dict__, "train_meta": meta}, wpath)
    for old in sorted(out_dir.glob("ckpt_[0-9]*.pt"))[:-3]:
        old.unlink()
    print(f"[ckpt] saved {wpath} ({wpath.stat().st_size / 1e9:.1f} GB, bf16 weights)")
    if hf is not None:
        hf.upload_async(wpath)
    spath = None
    if save_state:
        spath = out_dir / f"state_{step:07d}.pt"
        tmp = spath.with_suffix(".tmp")
        torch.save({"step": step, "loss": loss_val, "master": model.state_dict(),
                    "optimizer": opt.state_dict(), "nanity_config": cfg.__dict__,
                    "train_meta": meta, "data_state": data_state}, tmp)
        tmp.replace(spath)
        for old in sorted(out_dir.glob("state_[0-9]*.pt"))[:-1]:
            old.unlink()
        print(f"[ckpt] saved {spath} ({spath.stat().st_size / 1e9:.1f} GB, fp32 master + Adam)")
        if hf is not None and upload_state:
            hf.upload_async(spath)
        if rsync is not None:               # --auto-resume: queue the state for the resume repo
            rsync.submit(step, spath, loss_val)
    return wpath


class GGUFExporter:
    """Turns a saved ckpt_*.pt into a GGUF in a separate CPU-only process, so training
    keeps running, then queues it for upload. One export at a time."""

    def __init__(self, out_dir: Path, args, rsync):
        self.dir, self.args, self.rsync, self.job = out_dir / "gguf", args, rsync, None

    def start(self, ckpt: Path, step: int):
        self.poll()
        if self.job is not None:
            print(f"[gguf] step {step}: previous export still running, skipped", flush=True)
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        src = self.dir / "export_input.pt"          # own link: ckpt rotation cannot delete it
        src.unlink(missing_ok=True)
        try:
            os.link(ckpt, src)
        except OSError:
            shutil.copy(ckpt, src)
        out = self.dir / f"step_{step:07d}.gguf"
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import train_nanity_fixed as t; "
                "t.export_gguf(sys.argv[2], sys.argv[3], tokenizer_source_gguf=sys.argv[4] or None, "
                "tokenizer_hf=None if sys.argv[4] else sys.argv[5], quant=sys.argv[6])")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
        log = open(self.dir / "export.log", "w")
        proc = subprocess.Popen([sys.executable, "-c", code, str(_here.resolve()), str(src),
                                 str(out) + ".part", self.args.tokenizer_gguf or "", self.args.tokenizer,
                                 self.args.export_quant], stdout=log, stderr=subprocess.STDOUT, env=env)
        self.job = (proc, out, src, step)

    def poll(self, wait: bool = False):
        if self.job is None:
            return
        proc, out, src, step = self.job
        if wait:
            proc.wait()
        if proc.poll() is None:
            return
        self.job = None
        src.unlink(missing_ok=True)
        if proc.returncode != 0:
            print(f"[gguf] WARNING: export of step {step} failed, training continues. "
                  f"See {self.dir / 'export.log'}", flush=True)
            return
        os.replace(str(out) + ".part", out)
        for old in sorted(self.dir.glob("step_*.gguf"))[:-2]:
            old.unlink()
        print(f"[gguf] test model ready: {out} ({out.stat().st_size / 1e9:.2f} GB)", flush=True)
        if self.rsync is not None:
            self.rsync.submit_files({f"gguf/{out.name}": out}, f"gguf step {step}",
                                    keep_pattern=r"gguf/step_(\d+)\.gguf", keep=2)

    def cancel(self):
        if self.job is not None:
            self.job[0].kill()
            self.job[0].wait()
            self.job = None


# --------------------------------------------------------------------------- #
# one micro-batch: forward + loss (shared by training, eval and bench)
# --------------------------------------------------------------------------- #

def micro_loss(model, b, args, chunk):
    h = model.forward_hidden(b["input_ids"], b.get("pos"), b.get("seg"), b.get("cu"),
                             b.get("max_seqlen", 0))
    hv = h.reshape(-1, h.shape[-1]).index_select(0, b["valid_idx"])
    lab = b["labels"].reshape(-1).index_select(0, b["valid_idx"])
    ans = b["ans_valid"]
    tw = 1.0 + (args.answer_loss_weight - 1.0) * ans.float()
    scale = tw / tw.sum().clamp(min=1e-8)
    loss, per_tok = fused_linear_ce(hv, model.output_weight(), lab, scale, chunk=chunk,
                                    label_smoothing=args.label_smoothing)
    return loss, per_tok, ans


@torch.no_grad()
def evaluate(model, rows, args, device, doc_aware, need_seg, max_batches):
    was = model.training
    model.eval()
    loader = pdata.PackedLoader(rows, args.batch, 0, doc_aware, need_seg, shuffle=False,
                                pin=(device == "cuda"), once=True)
    tot, thk, ansl = [], [], []
    for i, b in enumerate(loader):
        if i >= max_batches:
            loader.close()
            break
        b = pdata.to_device(b, device)
        h = model.forward_hidden(b["input_ids"], b.get("pos"), b.get("seg"), b.get("cu"),
                                 b.get("max_seqlen", 0))
        hv = h.reshape(-1, h.shape[-1]).index_select(0, b["valid_idx"])
        lab = b["labels"].reshape(-1).index_select(0, b["valid_idx"])
        pt = linear_ce_per_token(hv, model.output_weight(), lab, args.ce_chunk)
        ans = b["ans_valid"]
        if pt.numel():
            tot.append(pt.mean())
            if (~ans).any():
                thk.append(pt[~ans].mean())
            if ans.any():
                ansl.append(pt[ans].mean())
    if was:
        model.train()
    f = lambda xs: torch.stack(xs).mean().item() if xs else float("nan")
    return {"loss": f(tot), "think_loss": f(thk), "answer_loss": f(ansl)}


# --------------------------------------------------------------------------- #

def setup_tunableop(mode: str):
    if mode == "off" or not torch.cuda.is_available():
        return
    try:
        import torch.cuda.tunable as tunable
        tunable.enable(True)
        tunable.tuning_enable(mode == "tune")
        tunable.set_filename("nanity_tunableop.csv", insert_device_ordinal=True)
        print(f"[tunableop] mode={mode} -> nanity_tunableop*.csv "
              f"({'tuning new GEMM shapes, first steps are slow' if mode == 'tune' else 'reusing saved results'})")
    except Exception as e:
        print(f"[tunableop] unavailable on this torch build: {e!r}")


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        device = "cuda"
        torch.cuda.manual_seed_all(args.seed)
        gpu = torch.cuda.get_device_name(0)
        print(f"[hw] {gpu}  torch={torch.__version__} hip={getattr(torch.version, 'hip', None)}")
        cd = torch.bfloat16
    else:
        if not args.allow_cpu:
            sys.exit("[hw] no GPU visible to torch (pass --allow-cpu for a smoke test)")
        device, gpu, cd = "cpu", "cpu", torch.float32
        print("[hw] CPU smoke-test mode (fp32)")
    setup_tunableop(args.tunableop)

    # ---- --auto-resume: Hub sync of the resume state + pick the newest state to resume from ----
    rsync, stop = None, None
    if args.auto_resume:
        if not args.save_state:
            sys.exit("--auto-resume needs the fp32 resume state; remove --no-save-state")
        repo = args.resume_repo or (f"{args.hf_repo}-resume" if args.hf_repo else None)
        if not repo:
            sys.exit("--auto-resume needs --resume-repo owner/name (or --hf-repo, which implies owner/name-resume)")
        rsync = hfr.ResumeSync(repo, token=args.hf_token, private=not args.hf_public)
        rsync.args = hfr.args_dict(args)
        atexit.register(rsync.wait)
        if not args.resume and not args.bench:
            args.resume = hfr.pick_resume(Path(args.out), rsync, args)
        hfr.write_local_args(args.out, args)

    # ---- config / resume -------------------------------------------------
    ck = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = NanityConfig(**ck["nanity_config"])
    else:
        cfg = {"4b": NanityConfig.nanity_4b, "1_5b": NanityConfig.nanity_1_5b,
               "200m": NanityConfig.nanity_200m,
               "tiny": NanityConfig.nanity_tiny}[args.preset]()
    T = args.max_seq_len or cfg.context_length
    if T > cfg.context_length:
        sys.exit(f"--max-seq-len {T} > context_length {cfg.context_length}; raise it in the config first")
    B, accum = args.batch, args.grad_accum

    ckpt_layers = cfg.n_layer if args.grad_ckpt else args.ckpt_layers
    model = FastNanity(cfg, attn=args.attn, compute_dtype=cd, ckpt_layers=ckpt_layers).to(device)
    start_step = 0
    saved_data = ck.get("data_state") if ck is not None else None
    if saved_data and not args.shards and not args.bench:
        sys.exit("this state was saved by a --shards run; pass --shards to continue it")
    if ck is not None:
        sd = ck["master"] if "master" in ck else ck["model"]
        model.load_state_dict(sd)           # bf16 -> fp32 copy if it is a weights-only file
        start_step = int(ck.get("step", 0)) if args.resume_step is None else args.resume_step
        print(f"[resume] weights from {args.resume} (step {start_step}, "
              f"{'full fp32 master' if 'master' in ck else 'bf16 weights only'})")
    model.train()
    doc_aware = model.doc_aware
    need_seg = model.attn_backend == "masked"
    print(f"[attn] backend={model.attn_backend} doc_isolation={'yes' if doc_aware else 'NO (rows attend across documents)'}"
          f"  ckpt_layers={ckpt_layers}/{cfg.n_layer}")
    if device == "cuda" and not args.no_compile:
        print(f"[compile] compiling pre/post-attention blocks (mode={args.compile_mode}); first step is slow")
        model.enable_compile(args.compile_mode)

    n_params = sum(p.numel() for p in model.parameters())
    fpt = flops_per_token(cfg, T)
    peak = args.peak_tflops or peak_tflops_for(gpu)
    print(f"[model] {n_params / 1e9:.3f}B params, {fpt / 1e9:.1f} GFLOP/token (T={T}), "
          f"peak={peak or 'unknown'} TFLOPs")

    # ---- optimizer ---------------------------------------------------------
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if (p.ndim < 2 or "token_embd" in n or "output" in n or "norm" in n) else decay).append(p)
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    try:
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2), eps=1e-6, fused=True)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2), eps=1e-6)
    if ck is not None and "optimizer" in ck:
        try:
            opt.load_state_dict(ck["optimizer"])
            print("[resume] optimizer state restored")
        except Exception as e:
            print(f"[resume] optimizer state NOT restored ({e}); Adam restarts from zero")
    del ck

    # ---- benchmark mode (no data) -------------------------------------------
    if args.bench:
        return bench(args, model, opt, cfg, device, T, fpt, peak, doc_aware, need_seg)

    # ---- data ----------------------------------------------------------------
    if bool(args.data) == bool(args.shards):
        sys.exit("pass exactly one of --data or --shards")
    if args.tokens == "all":
        if not args.shards:
            sys.exit("--tokens all only works with --shards")
        if args.decay_match:
            sys.exit("--tokens all cannot be combined with --decay-match; give a number")
    if args.shards:
        if not (args.steps or args.tokens):
            sys.exit("--shards needs --steps or --tokens (it fixes the learning-rate schedule)")
        if args.freeze_unseen_vocab:
            sys.exit("--freeze-unseen-vocab is not supported with --shards")
        if args.shard_mix < 1 or args.shard_slice < 1:
            sys.exit("--shard-mix and --shard-slice must be at least 1")
        if args.resume and not saved_data and not args.shard_start_fresh:
            sys.exit("the resumed checkpoint has no saved shard position; pass --shard-start-fresh "
                     "to keep its weights/step and start reading shards from the beginning")
    if args.decay_match and not args.decay_tokens:
        sys.exit("--decay-match needs --decay-tokens")
    if args.decay_match and not args.shards:
        sys.exit("--decay-match only works with --shards")
    if args.data:
        args.data = hfr.resolve_data(args.data, "data", args.hf_token)
    if args.val_data:
        args.val_data = hfr.resolve_data(args.val_data, "data", args.hf_token)
    tok = tnf.load_tokenizer(args.tokenizer)
    pad_id = tok.pad_token_id or 0

    def open_source(path):
        if pdata.MAGIC == open(path, "rb").read(8):
            return pdata.BinDocSource(path)
        print(f"[data] {path} is JSONL -> tokenizing with the old ConversationDataset path")
        ds = tnf.ConversationDataset(path, tok, max_len=T, tokenizer_source=args.tokenizer)
        return pdata.ExampleListSource(ds.examples)

    def fp(path):
        st = os.stat(path)
        return f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{args.tokenizer}"

    plan, store, position, train_rows, val_rows = None, None, None, None, None
    plans, positions, decay_pats = {}, {}, []
    used_mask = None
    if args.shards:
        shard_cache = Path(args.shard_cache or "shard_cache")
        try:
            store = sdata.ShardStore(args.shards, args.hf_token)
            smeta, shards = sdata.scan(store, shard_cache)
            sdata.check_tokenizer(store, smeta, tok, cfg.vocab_size, shard_cache)
            decay_pats = sorted(x.strip() for x in (args.decay_match or "").split(",") if x.strip())
            if saved_data:
                old_pats = saved_data.get("decay_match", [])
                if old_pats != decay_pats:
                    raise ValueError(f"--decay-match cannot change on resume: saved {old_pats}, got {decay_pats}")
            parts = (dict(zip(("stable", "decay"), sdata.split_decay(shards, decay_pats)))
                     if decay_pats else {"stable": shards})
            for name, part in parts.items():
                if saved_data:
                    plans[name] = saved_data["plans"][name]
                    positions[name] = saved_data["positions"][name]
                    mix = plans[name]["mix"]
                    if args.shard_mix != mix:
                        print(f"[shards] keeping the saved --shard-mix {mix}")
                    added = sdata.update_plan(plans[name], part, smeta, B, T, args.seed)
                    print(f"[shards] {name}: resuming at group {positions[name]['group'] + 1}/"
                          f"{len(plans[name]['groups'])}, batch {positions[name]['batch']} "
                          f"({added} new shards appended)")
                else:
                    plans[name] = sdata.make_plan(part, args.shard_mix, smeta, B, T, args.seed,
                                                  int(args.shard_slice))
                    positions[name] = {"group": 0, "batch": 0}
            if saved_data and saved_data["source"] != store.id:
                print(f"[shards] WARNING: source changed: {saved_data['source']} -> {store.id} "
                      f"(shard paths and sizes must still match)")
        except ValueError as e:
            sys.exit(f"[shards] {e}")
        phase_tokens = {k: sum(v["tokens"].values()) for k, v in plans.items()}
        total_tokens = sum(phase_tokens.values())
        for k, v in plans.items():
            print(f"[shards] {k}: {len(v['tokens'])} shards, {phase_tokens[k] / 1e9:.3f}B tokens, "
                  f"{len(v['groups'])} groups of up to {v['mix']}")
        plan = plans["stable"]
        if args.val_data:
            vsrc = open_source(args.val_data)
            val_rows, _, _ = pdata.build_or_load(vsrc, T, pad_id, args.seed, 0.0, 0, fp(args.val_data),
                                                 args.cache_dir or str(Path(args.val_data).parent))
        else:
            print("[shards] no --val-data: validation is off")
    else:
        src = open_source(args.data)
        print(f"[data] {len(src)} documents in {args.data}")
        cache_dir = args.cache_dir or str(Path(args.data).parent)
        if args.val_data:
            train_rows, _, tm = pdata.build_or_load(src, T, pad_id, args.seed, 0.0, 0, fp(args.data), cache_dir)
            vsrc = open_source(args.val_data)
            val_rows, _, _ = pdata.build_or_load(vsrc, T, pad_id, args.seed, 0.0, 0, fp(args.val_data), cache_dir)
        else:
            train_rows, val_rows, tm = pdata.build_or_load(src, T, pad_id, args.seed, args.val_split,
                                                           args.val_max_docs, fp(args.data), cache_dir)
        n_rows = len(train_rows)

        if args.freeze_unseen_vocab:
            used_mask = pdata.used_vocab_mask(train_rows, cfg.vocab_size, tok.all_special_ids).to(device)
            print(f"[vocab] {int(used_mask.sum())}/{cfg.vocab_size} vocab rows appear in the data; "
                  f"gradient of the rest is zeroed")

    # ---- step budget -----------------------------------------------------------
    tokens_per_step = B * T * accum
    steps = args.steps
    if args.tokens == "all":
        old = saved_data.get("schedule") if saved_data else None
        if old and (start_step >= old["steps"] or
                    (old["decay_start"] is not None and start_step > old["decay_start"])):
            steps = old["steps"]
            print(f"[budget] --tokens all: keeping {steps} steps (the run is already decaying or finished)")
        else:
            # padding is tiny with split documents; 0.2% spare covers dropped leftover rows
            steps = int(0.998 * total_tokens // tokens_per_step)
            print(f"[budget] --tokens all: {total_tokens / 1e9:.3f}B tokens in the repo now -> {steps} steps")
        if steps < 1:
            sys.exit("[budget] not enough data for a single optimizer step")
    elif args.tokens:
        steps = math.ceil(args.tokens / tokens_per_step)
    steps = steps or 50000
    if plan is not None:
        print(f"[budget] {tokens_per_step:,} tokens/optimizer-step ({B} rows x {T} x accum {accum}); "
              f"{steps} steps = {steps * tokens_per_step / 1e9:.3f}B tokens; shards are read once "
              f"({total_tokens / 1e9:.3f}B available in total)")
    else:
        steps_per_epoch = max(1, (n_rows // B) // accum)
        epochs = steps / steps_per_epoch
        print(f"[budget] {tokens_per_step:,} tokens/optimizer-step ({B} rows x {T} x accum {accum}); "
              f"{steps} steps = {steps * tokens_per_step / 1e9:.2f}B tokens = {epochs:.2f} epochs over "
              f"{tm['train_real'] / 1e9:.2f}B real tokens ({steps_per_epoch} steps/epoch)")
        if args.max_epochs > 0 and epochs > args.max_epochs:
            steps = int(steps_per_epoch * args.max_epochs)
            print(f"[budget] clipped to --max-epochs {args.max_epochs}: {steps} steps (pass --max-epochs 0 to disable)")

    decay_start = None
    if args.decay_tokens:
        decay_steps = math.ceil(args.decay_tokens / tokens_per_step)
        decay_start = steps - decay_steps
        if decay_start <= args.warmup_steps:
            sys.exit(f"[decay] {decay_steps} decay steps out of {steps} leaves no stable phase after "
                     f"{args.warmup_steps} warmup steps. --tokens is the TOTAL, including --decay-tokens.")
    schedule = {"steps": steps, "decay_start": decay_start, "warmup": args.warmup_steps, "lr": args.lr,
                "min_lr_ratio": args.min_lr_ratio, "grad_accum": accum}
    if saved_data and saved_data.get("schedule") not in (None, schedule):
        old = saved_data["schedule"]
        changed = ", ".join(f"{k}: {old.get(k)} -> {v}" for k, v in schedule.items() if old.get(k) != v)
        if old["decay_start"] is not None:
            if start_step > old["decay_start"]:
                sys.exit(f"[decay] the decay phase has already started; the schedule cannot change ({changed})")
            if decay_start < start_step:
                sys.exit(f"[decay] new decay start (step {decay_start}) is before the saved step "
                         f"{start_step} ({changed})")
        print(f"[budget] WARNING: schedule changed on resume ({changed})")
    if decay_start is not None:
        print(f"[decay] stable until step {decay_start}, then decay for {steps - decay_start} steps "
              f"(lr {args.lr:.2e} -> {args.lr * args.min_lr_ratio:.2e}) on "
              f"{'the held-back shards' if decay_pats else 'the same mixed data'}")
    if plan is not None:
        need = {"stable": (decay_start if decay_pats else steps) * tokens_per_step}
        if decay_pats:
            need["decay"] = (steps - decay_start) * tokens_per_step
        for k, n in need.items():
            if args.tokens != "all" and n > 0.98 * phase_tokens[k]:
                print(f"[budget] WARNING: the {k} phase asks for {n / 1e9:.3f}B tokens (incl. padding) and "
                      f"has {phase_tokens[k] / 1e9:.3f}B. It may run out; leave about 2-3% spare.")

    if args.auto_resume and start_step >= steps:
        print(f"[auto-resume] state is at step {start_step} >= {steps} total steps: run already complete, nothing to do")
        if rsync is not None:
            rsync.wait()
        return

    def phase_of(step):     # which DATA set; without --decay-match only the learning rate changes
        return "decay" if decay_pats and step >= decay_start else "stable"

    phase = phase_of(start_step)
    if plan is not None:
        plan, position = plans[phase], positions[phase]
        if start_step < steps and position["group"] >= len(plan["groups"]):
            print(f"[shards] every {phase} shard is already trained on (step {start_step}/{steps}). "
                  f"Upload more {phase} shards and re-run.")
            return

    meta = {"data_path": args.data or store.id, "data_sha256": None, "tokenizer_hf": args.tokenizer,
            "phase": args.phase, "teacher_hf": None, "seed": args.seed,
            "optimizer": {"type": "AdamW", "lr": args.lr, "betas": [0.9, args.beta2], "eps": 1e-6,
                          "warmup_steps": args.warmup_steps, "weight_decay": args.weight_decay},
            "resumed_from": args.resume, "resumed_from_sha256": None,
            "framework": f"torch=={torch.__version__}", "trainer": "train_nanity_fast"}

    hf = None
    if args.hf_repo:
        hf = tnf.HFSync(args.hf_repo, token=args.hf_token, private=not args.hf_public)
        atexit.register(hf.wait)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def shard_loader(name):
        return sdata.ShardLoader(store, plans[name], pad_id, shard_cache, positions[name], doc_aware,
                                 need_seg, pin=(device == "cuda"))

    if plan is not None:
        loader = shard_loader(phase)
    else:
        loader = pdata.PackedLoader(train_rows, B, args.seed, doc_aware, need_seg,
                                    start_micro=start_step * accum, pin=(device == "cuda"))

    metrics_path = out_dir / "metrics.jsonl"
    if rsync is not None:
        if not metrics_path.exists():
            try:
                rsync.download_if_exists("metrics.jsonl", out_dir)      # history from before a wipe
            except Exception as e:
                print(f"[resume-sync] could not fetch earlier metrics: {e!r}")
        rsync.sidecars = {"metrics.jsonl": metrics_path}
        files = hfr.run_bundle(_here, out_dir, args.argv, args.hf_token, args.val_data_arg)
        rsync.submit_files(files, f"code + run command (from step {start_step})")

    def metric(kind, **kw):
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"type": kind, "time": int(time.time()), **kw}) + "\n")

    every = args.gguf_every if args.gguf_every is not None else (args.save_every if args.auto_resume else 0)
    if every % args.save_every:
        sys.exit("--gguf-every must be a multiple of --save-every")
    exporter = GGUFExporter(out_dir, args, rsync)

    def data_state():       # positions after the last COMPLETED optimizer step
        return None if plan is None else {"source": store.id, "plans": plans, "positions": dict(positions),
                                          "decay_match": decay_pats, "schedule": schedule}
    it = iter(loader)
    z = lambda: torch.zeros((), device=device)
    s_loss, s_think, c_think, s_ans, c_ans = z(), z(), z(), z(), z()
    real_tokens, last_gn, last_loss = 0, z(), float("nan")
    best, bad, best_step = float("inf"), 0, start_step
    lr_min = args.lr * args.min_lr_ratio
    t_log, skipped = time.time(), 0
    opt.zero_grad(set_to_none=True)
    print(f"[train] phase={args.phase} steps {start_step}->{steps}  lr={args.lr:.2e}")
    if args.auto_resume:
        stop = hfr.StopFlag()               # Ctrl-C / SIGTERM -> save + upload at the next step boundary

    exhausted, done, saved_step = False, start_step, start_step
    for step in range(start_step, steps):
        if phase_of(step) != phase:         # stable -> decay: switch data at the same step as the LR
            print(f"[decay] step {step}: stable phase finished, switching to the decay shards", flush=True)
            phase = phase_of(step)
            loader.close()
            loader = shard_loader(phase)
            it = iter(loader)
        lr = cosine_lr(step, args.warmup_steps, steps, args.lr, lr_min, decay_start)
        for g in opt.param_groups:
            g["lr"] = lr
        pending_pos = None
        for _ in range(accum):
            b = next(it, None)
            if b is None:
                exhausted = True
                break
            pending_pos = b.get("data_pos")
            real_tokens += b["n_real"]
            b = pdata.to_device(b, device)
            loss, per_tok, ans = micro_loss(model, b, args, args.ce_chunk)
            (loss / accum).backward()
            with torch.no_grad():
                s_loss += loss.detach()
                s_think += per_tok[~ans].sum(); c_think += (~ans).sum()
                s_ans += per_tok[ans].sum();    c_ans += ans.sum()
        if exhausted:
            opt.zero_grad(set_to_none=True)     # drop the incomplete step; its data is read again later
            break
        if plan is not None:
            positions[phase] = pending_pos
        if used_mask is not None:
            g = model.token_embd.weight.grad
            if g is not None:
                g[~used_mask] = 0
            if model.output is not None and model.output.weight.grad is not None:
                model.output.weight.grad[~used_mask] = 0
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        last_gn = gn
        if bool(torch.isfinite(gn)):
            opt.step()
        else:
            skipped += 1
            print(f"[warn] step {step + 1}: non-finite grad norm, update skipped ({skipped} so far)")
        opt.zero_grad(set_to_none=True)
        done = step + 1

        if done % args.log_every == 0 or done == steps:
            n = args.log_every if done % args.log_every == 0 else done % args.log_every
            last_loss = (s_loss / (n * accum)).item()
            th = (s_think / c_think.clamp(min=1)).item()
            an = (s_ans / c_ans.clamp(min=1)).item()
            dt = time.time() - t_log
            tps = real_tokens / dt
            mfu = f"{100 * tps * fpt / (peak * 1e12):.1f}%" if peak else "n/a"
            mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
            eta_h = (steps - done) * (dt / n) / 3600
            tag = "" if decay_start is None else (" decay" if step >= decay_start else " stable")
            print(f"[step {done:7d}/{steps}]{tag} loss={last_loss:.4f} think={th:.4f} answer={an:.4f} "
                  f"gnorm={last_gn.item():.2f} lr={lr:.2e} tok/s={tps:,.0f} MFU={mfu} "
                  f"mem={mem:.0f}GB tokens={done * tokens_per_step / 1e9:.3f}B eta={eta_h:.1f}h", flush=True)
            metric("train", step=done, loss=last_loss, lr=lr, tok_s=tps)
            exporter.poll()
            for t in (s_loss, s_think, c_think, s_ans, c_ans):
                t.zero_()
            real_tokens, t_log = 0, time.time()

        if val_rows is not None and done % args.val_every == 0:
            m = evaluate(model, val_rows, args, device, doc_aware, need_seg, args.val_batches)
            print(f"[val  {done:7d}] loss={m['loss']:.4f} think={m['think_loss']:.4f} answer={m['answer_loss']:.4f}")
            metric("val", step=done, loss=m["loss"])
            track = m["answer_loss"] if not math.isnan(m["answer_loss"]) else m["loss"]
            if track < best - args.early_stop_min_delta:
                best, bad, best_step = track, 0, done
            else:
                bad += 1
                if args.early_stop_patience > 0 and bad >= args.early_stop_patience:
                    print(f"[early-stop] no val improvement in {bad} checks (best step {best_step})")
                    save_all(model, opt, done, last_loss, out_dir, cfg, meta, hf, args.save_state, args.hf_upload_state,
                             rsync, data_state())
                    break

        stopping = stop is not None and stop.flag
        if done % args.save_every == 0 or done == steps or stopping:
            save_all(model, opt, done, last_loss, out_dir, cfg, meta, hf, args.save_state, args.hf_upload_state,
                             rsync, data_state())
            saved_step = done
            if every and done % every == 0 and done < steps and not stopping:
                exporter.start(out_dir / f"ckpt_{done:07d}.pt", done)
        if stopping:
            print(f"[stop] saved state at step {done}; exiting (re-run the same command to resume)")
            break
    loader.close()
    complete = not exhausted
    if exhausted:
        if plan is None:
            raise RuntimeError("data loader ended unexpectedly")
        if done > saved_step:
            save_all(model, opt, done, last_loss, out_dir, cfg, meta, hf, args.save_state,
                     args.hf_upload_state, rsync, data_state())
        if args.tokens == "all" and done >= 0.98 * steps:
            complete = True
            print(f"[shards] all data used at step {done}/{steps}: run complete.")
        else:
            print(f"[shards] out of {phase} data at step {done}/{steps}. Upload more {phase} shards and "
                  f"re-run the same command to continue.")
    print("[train] done")
    stopped = stop is not None and stop.flag
    if stopped:
        exporter.cancel()
    else:
        exporter.poll(wait=True)
    if rsync is not None:
        rsync.wait()                        # make sure the final state is on the Hub before exporting

    if complete and not stopped:
        final = sorted(out_dir.glob("ckpt_[0-9]*.pt"))[-1]
        gguf_path = out_dir / "nanity_final.gguf"
        if not args.no_auto_export:
            tnf.export_gguf(str(final), str(gguf_path),
                            tokenizer_source_gguf=args.tokenizer_gguf,
                            tokenizer_hf=None if args.tokenizer_gguf else args.tokenizer,
                            quant=args.export_quant)
        if rsync is not None:
            files = {"final/model.pt": final, "metrics.jsonl": metrics_path}
            if not args.no_auto_export:
                files["final/nanity_final.gguf"] = gguf_path
            rsync.submit_files(files, f"final model (step {done})")
            rsync.wait()


# --------------------------------------------------------------------------- #

def bench(args, model, opt, cfg, device, T, fpt, peak, doc_aware, need_seg):
    B, accum = args.batch, args.grad_accum
    rng = np.random.default_rng(0)
    batches = []
    for _ in range(4):  # synthetic packed rows: random tokens, docs of 512..T/2 tokens
        ids = rng.integers(0, cfg.vocab_size, size=(B, T), dtype=np.uint32)
        seg = np.zeros((B, T), np.uint16)
        for r in range(B):
            pos, d = 0, 0
            while pos < T:
                n = int(rng.integers(512, max(T // 2, 513)))
                seg[r, pos:pos + n] = d
                pos, d = pos + n, d + 1
        fl = np.full((B, T), 3, np.uint8)
        batches.append(pdata.batch_from_arrays(ids, fl, seg, doc_aware, need_seg))
    warm = max(3, args.bench // 5)
    total = args.bench + warm
    print(f"[bench] B={B} T={T} accum={accum}: {warm} warmup + {args.bench} timed micro-batches "
          f"(first steps include compile{' / TunableOp tuning' if args.tunableop == 'tune' else ''})")
    tokens = 0
    t0 = None
    for i in range(total):
        if i == warm:
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0, tokens = time.time(), 0
        b = pdata.to_device(batches[i % 4], device)
        loss, _, _ = micro_loss(model, b, args, args.ce_chunk)
        (loss / accum).backward()
        tokens += b["n_real"]
        if (i + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    tps = tokens / dt
    mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(f"[bench] {tps:,.0f} tok/s  {tps * fpt / 1e12:.0f} TFLOPs"
          + (f"  MFU {100 * tps * fpt / (peak * 1e12):.1f}% of {peak:.0f}" if peak else "")
          + f"  {dt / args.bench:.3f} s/micro-batch  peak mem {mem:.0f} GB  (loss {loss.item():.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--preset", choices=["4b", "1_5b", "200m", "tiny"], default="4b")
    a("--phase", choices=["warmup", "distill", "finetune"], default="warmup",
      help="label only (plain CE in all phases here)")
    a("--data"); a("--val-data", dest="val_data"); a("--out", default="checkpoints/nanity")
    a("--shards", help="train from stream_tokenize.py shards: hf://owner/dataset-repo[/subfolder] or a local "
                       "folder. Reads every shard once and resumes at the saved position.")
    a("--shard-mix", dest="shard_mix", type=int, default=4,
      help="shards shuffled together as one group (fixed when the run starts)")
    a("--decay-match", dest="decay_match",
      help="optional: shards held back for the decay phase only: comma-separated wildcards on the folder "
           "name or shard path, e.g. 'best-*' (needs --decay-tokens)")
    a("--decay-tokens", dest="decay_tokens", type=float, default=None,
      help="LR becomes warmup -> flat -> cosine decay over this many final tokens (INCLUDED in "
           "--tokens/--steps), e.g. 4e9")
    a("--shard-slice", dest="shard_slice", type=float, default=1.1e8,
      help="read bigger shard files in pieces of at most this many tokens (fixed when the run starts)")
    a("--shard-cache", dest="shard_cache", help="scratch folder for shard downloads/packing (default: ./shard_cache)")
    a("--shard-start-fresh", dest="shard_start_fresh", action="store_true",
      help="allow resuming a checkpoint without a saved shard position, reading shards from the start")
    a("--resume", help="state_*.pt (full) or ckpt_*.pt / old-trainer .pt (weights; optimizer best-effort)")
    a("--resume-step", dest="resume_step", type=int, default=None)
    a("--tokenizer", default="microsoft/Phi-4-mini-instruct")
    a("--tokenizer-gguf", dest="tokenizer_gguf")
    a("--cache-dir", dest="cache_dir", help="where packed row files are cached (default: next to --data)")
    # budget
    a("--steps", type=int, default=None, help="OPTIMIZER steps")
    a("--tokens", type=lambda v: "all" if v == "all" else float(v), default=None,
      help="total token budget (alternative to --steps), e.g. 12e9; with --shards, 'all' = every token "
           "in the repo right now")
    a("--gguf-every", dest="gguf_every", type=int, default=None,
      help="export a test GGUF in the background every N steps (multiple of --save-every; 0 = off; "
           "default: every save when --auto-resume)")
    a("--batch", type=int, default=2, help="rows of --max-seq-len tokens per micro-batch")
    a("--grad-accum", dest="grad_accum", type=int, default=16)
    a("--max-seq-len", dest="max_seq_len", type=int, default=None)
    a("--max-epochs", dest="max_epochs", type=float, default=4.0)
    # optimisation
    a("--lr", type=float, default=3e-4); a("--min-lr-ratio", dest="min_lr_ratio", type=float, default=0.1)
    a("--warmup-steps", dest="warmup_steps", type=int, default=500, help="OPTIMIZER steps")
    a("--weight-decay", dest="weight_decay", type=float, default=0.1)
    a("--beta2", type=float, default=0.95); a("--grad-clip", dest="grad_clip", type=float, default=1.0)
    a("--label-smoothing", dest="label_smoothing", type=float, default=0.0)
    a("--answer-loss-weight", dest="answer_loss_weight", type=float, default=1.0)
    a("--freeze-unseen-vocab", dest="freeze_unseen_vocab", action="store_true")
    a("--seed", type=int, default=42)
    # speed
    a("--attn", choices=["auto", "flash_varlen", "sdpa", "masked"], default="auto")
    a("--ckpt-layers", dest="ckpt_layers", type=int, default=0, help="checkpoint the first N layers only")
    a("--grad-ckpt", dest="grad_ckpt", action="store_true", help="checkpoint ALL layers (old default)")
    a("--no-compile", dest="no_compile", action="store_true")
    a("--compile-mode", dest="compile_mode", default="default",
      help="torch.compile mode, e.g. max-autotune-no-cudagraphs (slow to compile; try it in --bench)")
    a("--ce-chunk", dest="ce_chunk", type=int, default=4096, help="tokens per fused-CE chunk")
    a("--tunableop", choices=["off", "tune", "use"], default="off",
      help="ROCm TunableOp GEMM autotuning: run once with 'tune', then train with 'use'")
    a("--peak-tflops", dest="peak_tflops", type=float, default=0.0)
    a("--bench", type=int, default=0, help="N timed micro-batches on synthetic data, then exit")
    a("--allow-cpu", dest="allow_cpu", action="store_true")
    # eval / logging / saving
    a("--val-split", dest="val_split", type=float, default=0.05)
    a("--val-max-docs", dest="val_max_docs", type=int, default=2000)
    a("--val-every", dest="val_every", type=int, default=250)
    a("--val-batches", dest="val_batches", type=int, default=30)
    a("--early-stop-patience", dest="early_stop_patience", type=int, default=0)
    a("--early-stop-min-delta", dest="early_stop_min_delta", type=float, default=0.01)
    a("--log-every", dest="log_every", type=int, default=10, help="optimizer steps")
    a("--save-every", dest="save_every", type=int, default=500, help="optimizer steps")
    a("--no-save-state", dest="save_state", action="store_false", help="skip the 55GB fp32 resume state")
    a("--hf-repo", dest="hf_repo"); a("--hf-token", dest="hf_token")
    a("--hf-public", dest="hf_public", action="store_true")
    a("--hf-upload-state", dest="hf_upload_state", action="store_true",
      help="also upload the big fp32 resume state to the Hub")
    a("--auto-resume", dest="auto_resume", action="store_true",
      help="sync the fp32 resume state to a Hub model repo after every save and, at startup, resume from the "
           "newest state (local or Hub) automatically. Re-run the SAME command to continue.")
    a("--resume-repo", dest="resume_repo", help="Hub model repo for resume states (default: <--hf-repo>-resume)")
    a("--no-auto-export", dest="no_auto_export", action="store_true")
    a("--export-quant", dest="export_quant", default="F16", choices=["F32", "F16", "Q4_0"])
    args = ap.parse_args()
    args.argv = sys.argv[1:]
    args.val_data_arg = args.val_data
    if args.tokens == "all" and args.steps:
        sys.exit("give --steps or --tokens all, not both")
    if not args.bench and not (args.steps or args.tokens):
        args.steps = None  # falls back to 50000 inside train()
    train(args)


if __name__ == "__main__":
    main()
