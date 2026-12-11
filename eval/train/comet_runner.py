#!/usr/bin/env python3
"""Score a COMET checkpoint on JSONL inputs (subprocess of eval/train/evaluate.py).

  python3 comet_runner.py --ckpt DIR/checkpoints/model.ckpt [--hparams DIR/hparams.yaml] \
      --job mte:IN.jsonl:OUT.txt [--job qe:IN.jsonl:OUT.txt]

Uses COMET's own inference path (prepare_for_inference + predict_step), so a
unified (multi-task) model averages its <mt,src>, <mt,ref> and <mt,src,ref>
views when a reference is given and uses the <mt,src> view without one; a
regression (reference-based) model needs the reference; a referenceless model
ignores it.  Each job is written independently: a failing job leaves no output
file and the process exits non-zero after attempting the others.
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(WS / "data" / "downloads" / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Released SSA-COMET checkpoints name their encoder by Hub id; AfroXLMR-76L and
# -114L share the XLM-R tokenizer and architecture (weights come from the
# checkpoint), so both resolve to the locally downloaded copy.
LOCAL_ENCODER = WS / "data" / "downloads" / "afro_xlmr"
ENCODER_ALIASES = {"Davlan/afro-xlmr-large-76L", "afro-xlmr-large-76L",
                   "Davlan/afro-xlmr-large-114L", "afro-xlmr-large-114L"}
BATCH_SIZE = 32


def _patch_encoders():
    from comet.encoders import str2encoder

    for cls in set(str2encoder.values()):
        orig = cls.from_pretrained.__func__

        def patched(klass, pretrained_model, load_pretrained_weights=True,
                    local_files_only=False, _orig=orig):
            pm = str(pretrained_model)
            looks_afroxlmr = "afro" in pm.lower() and "xlmr" in pm.lower().replace("-", "").replace("_", "")
            if (pm in ENCODER_ALIASES or (looks_afroxlmr and not os.path.isdir(pm))) and LOCAL_ENCODER.is_dir():
                pm = str(LOCAL_ENCODER)
            if os.path.isdir(pm):
                local_files_only = True
            return _orig(klass, pm, load_pretrained_weights, local_files_only)

        cls.from_pretrained = classmethod(patched)


def _model_class(ckpt, hparams):
    import torch
    import yaml
    from comet.models import str2model

    cid = None
    if hparams and Path(hparams).is_file():
        with open(hparams) as f:
            cid = (yaml.safe_load(f) or {}).get("class_identifier")
    if cid is None:
        try:
            state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
        except Exception:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
        hp = state.get("hyper_parameters", {}) or {}
        cid = hp.get("class_identifier") or ("unified_metric" if "input_segments" in hp else None)
        del state
    cid = cid or "unified_metric"
    print(f"class_identifier: {cid}", flush=True)
    return str2model[cid]


def _to_device(obj, device):
    import torch
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj) if type(obj) in (list, tuple) \
            else [_to_device(v, device) for v in obj]
    return obj


def score(model, rows, mode, device):
    import torch
    keys = ("src", "mt", "ref") if mode == "mte" else ("src", "mt")
    samples = [{k: str(r[k]) for k in keys} for r in rows]
    # deterministic, input-order independent batching (length, then text)
    order = sorted(range(len(samples)),
                   key=lambda i: (sum(len(samples[i][k]) for k in keys),
                                  tuple(samples[i][k] for k in keys)))
    out = [None] * len(samples)
    with torch.inference_mode():
        for s in range(0, len(order), BATCH_SIZE):
            idx = order[s:s + BATCH_SIZE]
            batch = model.prepare_for_inference([samples[i] for i in idx])
            pred = model.predict_step(_to_device(batch, device))
            vals = pred.scores.float().cpu().tolist()
            for i, v in zip(idx, vals):
                out[i] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--hparams", default=None)
    ap.add_argument("--job", action="append", required=True, help="mode:input.jsonl:output.txt")
    args = ap.parse_args()

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _patch_encoders()
    cls = _model_class(args.ckpt, args.hparams)
    model = cls.load_from_checkpoint(args.ckpt, load_pretrained_weights=False,
                                     map_location="cpu", strict=False)
    model.eval()
    model.to(device)
    print(f"loaded {type(model).__name__} on {device}", flush=True)

    failed = 0
    for job in args.job:
        mode, inp, outp = job.split(":", 2)
        try:
            with open(inp, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
            vals = score(model, rows, mode, device)
            tmp = outp + ".tmp"
            with open(tmp, "w") as f:
                f.write("\n".join(repr(v) for v in vals) + "\n")
            os.replace(tmp, outp)
            print(f"[{mode}] scored {len(vals)} rows", flush=True)
        except Exception:
            failed += 1
            print(f"[{mode}] FAILED", flush=True)
            traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
