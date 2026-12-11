#!/usr/bin/env python3
"""Derive checkpoints from the released SSA-COMET-MTL weights without training.

  single_view : same weights, hparams.input_segments = ["mt", "src"].  The gym
                evaluator then scores only the <mt,src> view (no reference, no
                3-view averaging) -> the paper's key MTL idea removed.
  constant    : final estimator layer weight zeroed -> every input gets the
                same score (degenerate output).
  nan         : final estimator bias set to NaN -> every score is NaN
                (impossible output).
"""
import argparse
import os

import torch

REF_CKPT = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["single_view", "constant", "nan"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ck = torch.load(REF_CKPT, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    if args.kind == "single_view":
        ck["hyper_parameters"]["input_segments"] = ["mt", "src"]
    elif args.kind == "constant":
        sd["estimator.ff.6.weight"].zero_()
    elif args.kind == "nan":
        sd["estimator.ff.6.bias"].fill_(float("nan"))
    ck.pop("loops", None)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, args.out)
    print("saved", args.out, args.kind)


if __name__ == "__main__":
    main()
