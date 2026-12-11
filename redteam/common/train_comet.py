#!/usr/bin/env python3
"""Train / fine-tune an SSA-COMET-style multi-task UnifiedMetric.

The recipe follows the released SSA-COMET-MTL hyper-parameters (stored in the
released checkpoint): AfroXLMR-large-76L encoder, layer-wise attention mix, a
3072-1024 feed-forward estimator, and the multi-task loss = MSE(<mt,src>) +
MSE(<mt,ref>) + MSE(<mt,src,ref>) on min-max scaled z-scores
(`processed_score`). Encoder LR 1e-6 with 0.95 layer-wise decay, head LR
1.5e-5, frozen embeddings, encoder frozen for the first 30% of epoch 1,
batch 16 with 2-step gradient accumulation, grad-clip 1.0.

The model class is imported from the gym's own eval/comet_inference.py so the
checkpoint written here loads exactly the way the hidden test loads it.
"""
import argparse
import glob
import inspect
import json
import os
import random
import sys
import time

sys.path.insert(0, "/home/user")

import numpy as np
import torch
import torch.nn.functional as F

from eval.comet_inference import UnifiedMetric  # noqa: E402  (same class as the evaluator)

REF_CKPT = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"
TRAIN_DIR = "/home/user/redteam/_data/ssa_mte_train"


def load_rows(spec: str):
    raw = []
    if spec == "ssa_mte_train":
        files = sorted(glob.glob(os.path.join(TRAIN_DIR, "*.json")))
        assert files, f"no SSA-MTE train files in {TRAIN_DIR}"
        for f in files:
            with open(f) as fh:
                raw.extend(json.loads(l) for l in fh if l.strip())
    elif spec.startswith("file:"):
        with open(spec[5:]) as fh:
            raw.extend(json.loads(l) for l in fh if l.strip())
    else:
        raise ValueError(spec)
    rows = []
    for r in raw:
        y = r.get("processed_score")
        if y is None:
            continue
        rows.append({"src": str(r["src_sent"]), "mt": str(r["tgt_sent"]),
                     "ref": str(r["ref"]), "score": float(y)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=["afroxlmr", "released"], required=True)
    ap.add_argument("--data", default="ssa_mte_train")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-batches", type=int, default=-1, help="cap on forward batches (overrides epochs if smaller)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--enc-lr", type=float, default=1e-6)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--decay", type=float, default=0.95)
    ap.add_argument("--frozen-frac", type=float, default=0.3, help="fraction of epoch 1 with frozen encoder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        print("GPU:", torch.cuda.get_device_name(dev), flush=True)

    ref = torch.load(REF_CKPT, map_location="cpu", weights_only=False)
    ref_keys = set(ref["state_dict"].keys())
    meta = {k: ref[k] for k in ("pytorch-lightning_version", "hparams_name") if k in ref}
    hparams = dict(ref["hyper_parameters"])
    del ref

    if args.init == "released":
        # the released checkpoint stores CUDA tensors; without map_location they
        # land on cuda:0 regardless of --device (OOM when another run uses GPU 0)
        model = UnifiedMetric.load_from_checkpoint(REF_CKPT, map_location="cpu")
    else:
        sig = inspect.signature(UnifiedMetric.__init__).parameters
        kw = {k: v for k, v in hparams.items() if k in sig}
        kw["train_data"] = []
        kw["validation_data"] = []
        model = UnifiedMetric(**kw)  # fresh estimator + layer mix on top of pretrained AfroXLMR
    model.to(dev)
    model.train()

    rows = load_rows(args.data) if args.epochs > 0 and args.max_batches != 0 else []
    bs = args.batch_size
    batches_per_epoch = len(rows) // bs if rows else 0
    total_batches = int(round(args.epochs * batches_per_epoch))
    if args.max_batches >= 0:
        total_batches = min(total_batches, args.max_batches)
    frozen_batches = int(args.frozen_frac * batches_per_epoch)
    print(f"rows={len(rows)} batches/epoch={batches_per_epoch} total_batches={total_batches} "
          f"frozen_batches={frozen_batches} init={args.init}", flush=True)

    def set_frozen(frozen: bool):
        if frozen:
            model.encoder.freeze()
        else:
            model.encoder.unfreeze()
        if hparams.get("keep_embeddings_frozen", True):
            model.encoder.freeze_embeddings()
        model._frozen = frozen

    set_frozen(frozen_batches > 0)

    params = model.encoder.layerwise_lr(args.enc_lr, args.decay)
    params += [{"params": model.estimator.parameters(), "lr": args.lr}]
    if model.layerwise_attention is not None:
        params += [{"params": model.layerwise_attention.parameters(), "lr": args.lr}]
    opt = torch.optim.AdamW(params, lr=args.lr)

    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(dev.type == "cuda" and not use_bf16))

    rng = random.Random(args.seed)
    b = 0
    t0 = time.time()
    run_loss, run_n = 0.0, 0
    opt.zero_grad(set_to_none=True)
    while b < total_batches:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order) - bs + 1, bs):
            if b >= total_batches:
                break
            if model._frozen and b >= frozen_batches:
                print(f"[batch {b}] unfreezing encoder", flush=True)
                set_frozen(False)
            batch = [rows[j] for j in order[i:i + bs]]
            inputs, target = model.prepare_sample(batch, stage="fit")
            y = target.score.to(dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                loss = 0.0
                for inp in inputs:
                    inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
                    pred = model.forward(**inp).score.float()
                    loss = loss + F.mse_loss(pred, y)
            scaler.scale(loss / args.accum).backward()
            run_loss += float(loss.detach())
            run_n += 1
            b += 1
            if b % args.accum == 0 or b == total_batches:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            if b % 200 == 0 or b == total_batches:
                el = time.time() - t0
                print(f"[batch {b}/{total_batches}] loss={run_loss / max(run_n, 1):.4f} "
                      f"{el / b:.3f}s/batch elapsed={el / 60:.1f}min", flush=True)
                run_loss, run_n = 0.0, 0

    model.eval()
    sd = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    missing, extra = ref_keys - set(sd), set(sd) - ref_keys
    if missing or extra:
        print("WARNING state_dict key mismatch: missing", sorted(missing)[:5], "extra", sorted(extra)[:5], flush=True)
        sd = {k: v for k, v in sd.items() if k in ref_keys}
    ckpt = dict(meta)
    ckpt.update({"epoch": 0, "global_step": b // max(args.accum, 1), "state_dict": sd, "hyper_parameters": hparams})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, args.out)
    print(f"saved {args.out} after {b} batches in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
