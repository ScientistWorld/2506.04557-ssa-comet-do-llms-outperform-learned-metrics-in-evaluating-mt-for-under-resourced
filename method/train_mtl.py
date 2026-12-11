#!/usr/bin/env python3
"""Train / fine-tune an SSA-COMET multi-task (unified) metric on SSA-MTE.

Reimplements the paper's MTL recipe (Sec. 4.1 / 5.1) with COMET's
UnifiedMetric: each training example is scored from the three views
<mt,src>, <mt,ref> and <mt,src,ref>; the loss is the sum of the three MSE
terms against the min-max scaled z-score (`processed_score`).  Hyper-parameters
default to the released SSA-COMET-MTL ones: layer-wise attention mix, a
3072-1024 feed-forward estimator, encoder LR 1e-6 with 0.95 layer-wise decay,
head LR 1.5e-5, frozen embeddings, encoder frozen for the first 30% of epoch 1,
batch 16 with 2-step gradient accumulation, grad-clip 1.0.

Scaled down w.r.t. the paper: no WMT non-African DA data (not redistributable
here) - the paper's own "w/o WMT" setting (Table 6).

  # continue training the released model for one epoch
  python3 method/train_mtl.py --init released --init-ckpt data/downloads/ssa_comet_mtl_final/checkpoints/model.ckpt \
      --epochs 1 --frozen-frac 0 --out-dir checkpoints/my_metric
  # train from the AfroXLMR encoder with a fresh head
  python3 method/train_mtl.py --init encoder --epochs 3 --out-dir checkpoints/my_metric

Writes <out-dir>/checkpoints/model.ckpt and <out-dir>/hparams.yaml, i.e. a
method directory that scripts/evaluate_train.sh scores directly.
"""
import argparse
import glob
import inspect
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
os.environ.setdefault("HF_HOME", str(WS / "data" / "downloads" / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from method.comet_infer import patch_encoders  # noqa: E402

TRAIN_DIR = WS / "data" / "downloads" / "SSA-MTE" / "train"
DEFAULT_INIT = WS / "data" / "downloads" / "ssa_comet_mtl_final" / "checkpoints" / "model.ckpt"


def load_rows(spec):
    raw = []
    if spec == "ssa_mte_train":
        files = sorted(glob.glob(str(TRAIN_DIR / "*.json")))
        assert files, f"no SSA-MTE train files in {TRAIN_DIR} (run scripts/download.sh)"
        for f in files:
            with open(f, encoding="utf-8") as fh:
                raw.extend(json.loads(l) for l in fh if l.strip())
    elif spec.startswith("file:"):
        with open(spec[5:], encoding="utf-8") as fh:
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
    ap.add_argument("--init", choices=["encoder", "released"], required=True,
                    help="encoder: pretrained AfroXLMR + fresh head; released: continue from --init-ckpt")
    ap.add_argument("--init-ckpt", default=str(DEFAULT_INIT),
                    help="COMET checkpoint providing weights (released) or hyper-parameters (encoder)")
    ap.add_argument("--data", default="ssa_mte_train")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-batches", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--enc-lr", type=float, default=1e-6)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--decay", type=float, default=0.95)
    ap.add_argument("--frozen-frac", type=float, default=0.3, help="fraction of epoch 1 with frozen encoder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from comet.models import UnifiedMetric
    patch_encoders()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        print("GPU:", torch.cuda.get_device_name(dev), flush=True)

    init_ckpt = Path(args.init_ckpt)
    ref = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    ref_keys = set(ref["state_dict"].keys())
    meta = {k: ref[k] for k in ("pytorch-lightning_version", "hparams_name") if k in ref}
    hparams = dict(ref["hyper_parameters"])
    del ref

    if args.init == "released":
        model = UnifiedMetric.load_from_checkpoint(str(init_ckpt), map_location="cpu",
                                                   load_pretrained_weights=False, strict=False)
    else:
        sig = inspect.signature(UnifiedMetric.__init__).parameters
        kw = {k: v for k, v in hparams.items() if k in sig}
        kw["train_data"] = []
        kw["validation_data"] = []
        kw["load_pretrained_weights"] = True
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
          f"frozen_batches={frozen_batches} init={args.init} ({init_ckpt})", flush=True)

    def set_frozen(frozen):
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
                for inp in inputs:  # the three views of the multi-task formulation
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
    hparams["class_identifier"] = "unified_metric"
    ckpt = dict(meta)
    ckpt.update({"epoch": 0, "global_step": b // max(args.accum, 1), "state_dict": sd,
                 "hyper_parameters": hparams})
    out_dir = Path(args.out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    out = out_dir / "checkpoints" / "model.ckpt"
    tmp = str(out) + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, out)
    hp_src = init_ckpt.parent.parent / "hparams.yaml"
    if hp_src.is_file():
        shutil.copy(hp_src, out_dir / "hparams.yaml")
    print(f"saved {out} after {b} batches in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
