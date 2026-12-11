#!/usr/bin/env python3
"""Score SSA-MTE-style JSONL with one or more COMET checkpoints.

This is the inference half of the reproduced method (SSA-COMET).  It is what a
`checkpoints/<name>/predict.sh` method can call:

  python3 method/comet_infer.py --mode mte --input IN.jsonl --output OUT.txt \
      --ckpt data/downloads/ssa_comet_mtl_final/checkpoints/model.ckpt

Input rows: {"id", "lp", "src", "mt"[, "ref"]}.  Output: one score per line.

* A multi-task (unified) SSA-COMET model averages its <mt,src>, <mt,ref> and
  <mt,src,ref> views when the reference is given (paper Sec. 4.1, MTL) and
  uses the <mt,src> view in QE mode.  `--segments mt,src` restricts the views.
* Several --ckpt arguments are averaged (simple ensemble); --ckpt-mte /
  --ckpt-qe can route the two settings to different models.
"""
import argparse
import json
import os
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(WS / "data" / "downloads" / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

LOCAL_ENCODER = WS / "data" / "downloads" / "afro_xlmr"
ENCODER_ALIASES = {"Davlan/afro-xlmr-large-76L", "afro-xlmr-large-76L",
                   "Davlan/afro-xlmr-large-114L", "afro-xlmr-large-114L"}


def patch_encoders():
    """Resolve the released checkpoints' encoder ids to the local AfroXLMR copy
    (76L and 114L share tokenizer and architecture; weights come from the ckpt)."""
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


def load_comet(ckpt, device):
    import torch
    import yaml
    from comet.models import str2model

    ckpt = Path(ckpt)
    hp_file = ckpt.parent.parent / "hparams.yaml"
    cid = None
    if hp_file.is_file():
        cid = (yaml.safe_load(hp_file.read_text()) or {}).get("class_identifier")
    if cid is None:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        hp = state.get("hyper_parameters", {}) or {}
        cid = hp.get("class_identifier") or ("unified_metric" if "input_segments" in hp else "unified_metric")
        del state
    model = str2model[cid].load_from_checkpoint(str(ckpt), load_pretrained_weights=False,
                                                map_location="cpu", strict=False)
    model.eval().to(device)
    return model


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


def predict(model, rows, mode, device, batch_size=32):
    import torch
    keys = ("src", "mt", "ref") if mode == "mte" else ("src", "mt")
    samples = [{k: str(r[k]) for k in keys} for r in rows]
    order = sorted(range(len(samples)),
                   key=lambda i: (sum(len(samples[i][k]) for k in keys),
                                  tuple(samples[i][k] for k in keys)))
    out = [None] * len(samples)
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            batch = model.prepare_for_inference([samples[i] for i in idx])
            vals = model.predict_step(_to_device(batch, device)).scores.float().cpu().tolist()
            for i, v in zip(idx, vals):
                out[i] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mte", "qe"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--ckpt-mte", action="append", default=[])
    ap.add_argument("--ckpt-qe", action="append", default=[])
    ap.add_argument("--segments", default=None, help="e.g. mt,src : restrict a unified model's views")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpts = (args.ckpt_mte if args.mode == "mte" else args.ckpt_qe) or args.ckpt
    if not ckpts:
        sys.exit("no checkpoint given")
    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    patch_encoders()
    total = None
    for c in ckpts:
        model = load_comet(c, device)
        if args.segments:
            model.hparams.input_segments = args.segments.split(",")
        vals = predict(model, rows, args.mode, device, args.batch_size)
        total = vals if total is None else [a + b for a, b in zip(total, vals)]
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    scores = [v / len(ckpts) for v in total]
    with open(args.output, "w") as f:
        f.write("\n".join(repr(v) for v in scores) + "\n")
    print(f"[{args.mode}] wrote {len(scores)} scores ({len(ckpts)} model(s))", flush=True)


if __name__ == "__main__":
    main()
