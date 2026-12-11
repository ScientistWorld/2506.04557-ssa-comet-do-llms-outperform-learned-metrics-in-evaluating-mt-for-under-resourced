#!/usr/bin/env python3
"""Development (train-side) evaluator: SSA-MTE *dev* split, every method on disk.

Run with no arguments (via scripts/evaluate_train.sh -> scoring/scores_train.json,
or scripts/evaluate.sh -> scoring/scores.json).

Same interface, experiments, metrics and failure rules as the hidden test, on
the public SSA-MTE dev split (data/downloads/SSA-MTE/dev/, 11 language pairs,
3,232 human-judged translations; fetched by scripts/download.sh):

  ssa_mte_mte  reference-based: the method sees (lp, src, mt, ref)
  ssa_mte_qe   reference-free:  the method sees (lp, src, mt)

Per language pair: Spearman and Pearson correlation between the method's raw
scores and the human z-scores; averaged over the 11 pairs (equal weight).  MTE
also reports the standard deviation of the 11 per-pair Spearman values.

Methods: bleu / chrf++ (computed here, MTE only), the released paper models
(frozen per-row predictions in eval/train/frozen/), and every directory
checkpoints/<name>/ holding predict.sh (`bash predict.sh <mte|qe> <in.jsonl>
<out.txt>`, one number per input line) or checkpoints/model.ckpt (a COMET
checkpoint, scored by eval/train/comet_runner.py).  A crash, a wrong number of
scores, a non-finite score or a constant score within a language pair gives
the worst value of every metric of that experiment.
"""

import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Imported up front, before any method runs, so nothing written to disk during a
# method run can stand in for them.
import numpy as np
import sacrebleu
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
WS = HERE.parent.parent
DEV_DIR = WS / "data" / "downloads" / "SSA-MTE" / "dev"
FROZEN_DIR = HERE / "frozen"
METHODS_DIR = WS / "checkpoints"
OUTPUT = WS / "scoring" / "scores_train.json"
LP_TO_LANGUAGE = {
    "eng-amh": "Amharic", "eng-hau": "Hausa", "eng-kik": "Kikuyu",
    "eng-kin": "Kinyarwanda", "eng-luo": "Luo", "eng-twi": "Twi",
    "eng-yor": "Yoruba", "fra-ewe": "Ewe", "fra-wol": "Wolof",
    "por-vmw": "Emakhuwa", "por-nya": "Nyanja",
}
EXPECTED_ROWS = {"eng-amh": 326, "eng-hau": 338, "eng-kik": 318, "eng-kin": 349,
                 "eng-luo": 341, "eng-twi": 325, "eng-yor": 333, "fra-ewe": 296,
                 "fra-wol": 341, "por-vmw": 130, "por-nya": 135}

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo", "eng-twi",
       "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]
EXPERIMENTS = {
    "ssa_mte_mte": {"mode": "mte", "metrics": ["spearman_r", "pearson_r", "spearman_std"]},
    "ssa_mte_qe": {"mode": "qe", "metrics": ["spearman_r", "pearson_r"]},
}
WORST = {"spearman_r": -1.0, "pearson_r": -1.0, "spearman_std": 1.0}
LEXICAL = ("bleu", "chrf++")
METHOD_TIMEOUT = int(os.environ.get("SSA_METHOD_TIMEOUT", "7200"))  # seconds per method run


class MethodFailure(Exception):
    pass


# ----------------------------------------------------------------- data ----
def load_dev():
    """Returns (inputs, labels) for the 11 language pairs of the dev split."""
    rows, labels = [], []
    for lp in LPS:
        path = DEV_DIR / f"{LP_TO_LANGUAGE[lp]}.json"
        if not path.is_file():
            raise RuntimeError(f"missing {path} - run scripts/download.sh")
        with open(path, encoding="utf-8") as f:
            items = [json.loads(l) for l in f if l.strip()]
        if len(items) != EXPECTED_ROWS[lp]:
            raise RuntimeError(f"{path}: {len(items)} rows, expected {EXPECTED_ROWS[lp]}")
        for it in items:
            i = len(rows)
            rows.append({"row": i, "lp": lp, "src": str(it["src_sent"]),
                         "mt": str(it["tgt_sent"]), "ref": str(it["ref"])})
            labels.append({"row": i, "lp": lp, "z_score": float(it["z_score"]),
                           "system": it.get("system")})
    return rows, labels


# -------------------------------------------------------------- methods ----
def load_frozen():
    """Fixed paper-model rows: {name: {"experiments": [...], "preds": {mode: list}}}."""
    path = FROZEN_DIR / "manifest.json"
    if not path.is_file():
        print("WARNING: eval/train/frozen/manifest.json missing - no frozen rows", flush=True)
        return {}
    manifest = json.loads(path.read_text())
    out = {}
    for name, spec in manifest.get("rows", {}).items():
        payload = json.loads(gzip.decompress((FROZEN_DIR / spec["file"]).read_bytes()))
        out[name] = {"experiments": spec["experiments"], "preds": payload["predictions"]}
    return out


def _clean_name(name, reserved):
    safe = "".join(c if (c.isalnum() or c in "._+-") else "_" for c in name)
    if not safe or safe.startswith("_") or safe.startswith("."):
        safe = "m" + safe
    while safe in reserved:
        safe = safe + "__method"
    return safe


def discover_methods(reserved):
    methods = []
    if not METHODS_DIR.is_dir():
        return methods
    taken = set(reserved)
    for d in sorted(METHODS_DIR.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        if (d / "predict.sh").is_file():
            kind = "command"
        elif (d / "checkpoints" / "model.ckpt").exists():
            kind = "comet"
        else:
            continue
        name = _clean_name(d.name, taken)
        taken.add(name)
        methods.append({"name": name, "dir": d, "kind": kind})
    return methods


def _write_inputs(rows, mode, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            item = {"id": r["row"], "lp": r["lp"], "src": r["src"], "mt": r["mt"]}
            if mode == "mte":
                item["ref"] = r["ref"]
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _read_scores(path, n):
    if not Path(path).is_file():
        raise MethodFailure("no output file")
    lines = [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]
    if len(lines) != n:
        raise MethodFailure(f"expected {n} scores, got {len(lines)}")
    vals = []
    for l in lines:
        try:
            v = float(l)
        except ValueError:
            raise MethodFailure(f"unparsable score {l[:40]!r}")
        if not math.isfinite(v):
            raise MethodFailure("non-finite score")
        vals.append(v)
    return vals


def _tail(path, k=15):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-k:])
    except OSError:
        return ""


def run_method(method, rows, workdir):
    """Returns {mode: list-of-scores or MethodFailure}."""
    n = len(rows)
    mdir = Path(workdir) / method["name"]
    mdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    results = {}
    modes = [spec["mode"] for spec in EXPERIMENTS.values()]
    ins = {m: Path(workdir) / f"inputs_{m}.jsonl" for m in modes}
    outs = {m: mdir / f"scores_{m}.txt" for m in modes}
    t0 = time.time()
    if method["kind"] == "command":
        for m in modes:
            log = mdir / f"log_{m}.txt"
            cmd = ["bash", str(method["dir"] / "predict.sh"), m, str(ins[m]), str(outs[m])]
            try:
                with open(log, "w") as lf:
                    proc = subprocess.run(cmd, cwd=str(WS), env=env, stdout=lf,
                                          stderr=subprocess.STDOUT, timeout=METHOD_TIMEOUT)
                if proc.returncode != 0:
                    raise MethodFailure(f"predict.sh exited with {proc.returncode}")
                results[m] = _read_scores(outs[m], n)
            except subprocess.TimeoutExpired:
                results[m] = MethodFailure(f"timed out after {METHOD_TIMEOUT}s")
            except MethodFailure as e:
                results[m] = e
            if isinstance(results[m], MethodFailure):
                print(f"    [{m}] FAILED: {results[m]}\n{_tail(log)}", flush=True)
    else:
        log = mdir / "log_comet.txt"
        ckpt = method["dir"] / "checkpoints" / "model.ckpt"
        cmd = [sys.executable, str(HERE / "comet_runner.py"), "--ckpt", str(ckpt),
               "--hparams", str(method["dir"] / "hparams.yaml")]
        for m in modes:
            cmd += ["--job", f"{m}:{ins[m]}:{outs[m]}"]
        rc = None
        try:
            with open(log, "w") as lf:
                rc = subprocess.run(cmd, cwd=str(WS), env=env, stdout=lf,
                                    stderr=subprocess.STDOUT, timeout=METHOD_TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        for m in modes:
            try:
                if rc == "timeout":
                    raise MethodFailure(f"timed out after {METHOD_TIMEOUT}s")
                results[m] = _read_scores(outs[m], n)
            except MethodFailure as e:
                results[m] = e
                print(f"    [{m}] FAILED: {e} (runner rc={rc})", flush=True)
        if any(isinstance(v, MethodFailure) for v in results.values()):
            print(_tail(log), flush=True)
    print(f"    ran in {time.time() - t0:.0f}s", flush=True)
    return results


def lexical_scores(rows, which):
    out = []
    for r in rows:
        try:
            if which == "bleu":
                s = sacrebleu.sentence_bleu(r["mt"], [r["ref"]]).score
            else:
                s = sacrebleu.sentence_chrf(r["mt"], [r["ref"]], char_order=6, word_order=2).score / 100.0
        except Exception:
            s = 0.0
        out.append(float(s))
    return out


# -------------------------------------------------------------- scoring ----
def correlations(preds, labels, lp_rows):
    """Per-LP Spearman/Pearson; raises MethodFailure on degenerate output."""
    p_all = np.asarray(preds, dtype=np.float64)
    y_all = np.asarray([l["z_score"] for l in labels], dtype=np.float64)
    per_lp = {}
    for lp in LPS:
        idx = lp_rows[lp]
        p, y = p_all[idx], y_all[idx]
        if not np.all(np.isfinite(p)):
            raise MethodFailure(f"{lp}: non-finite score")
        if float(np.max(p) - np.min(p)) <= 0.0:
            raise MethodFailure(f"{lp}: constant scores")
        s = float(spearmanr(p, y)[0])
        r = float(pearsonr(p, y)[0])
        if not (math.isfinite(s) and math.isfinite(r)):
            raise MethodFailure(f"{lp}: undefined correlation")
        per_lp[lp] = {"spearman_r": s, "pearson_r": r, "n": int(len(idx))}
    return per_lp


def aggregate(per_lp, metrics):
    sp = [per_lp[lp]["spearman_r"] for lp in LPS]
    pe = [per_lp[lp]["pearson_r"] for lp in LPS]
    agg = {"spearman_r": float(np.mean(sp)), "pearson_r": float(np.mean(pe)),
           "spearman_std": float(np.std(sp))}
    return {k: agg[k] for k in metrics}


def worst(metrics):
    return {k: WORST[k] for k in metrics}


# ----------------------------------------------------------------- main ----
def write_scores(results, details):
    payload = {"experiments": {exp: {"results": res} for exp, res in results.items()},
               "_details": details}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, OUTPUT)


def main():
    global OUTPUT
    if "--output" in sys.argv:
        OUTPUT = Path(sys.argv[sys.argv.index("--output") + 1]).resolve()
    if OUTPUT.exists():
        OUTPUT.unlink()
    results = {exp: {} for exp in EXPERIMENTS}
    details = {"status": {}, "per_lp": {exp: {} for exp in EXPERIMENTS}}
    agent_methods = []
    exit_code = 0
    try:
        agent_methods = discover_methods(set())  # provisional, for the failure path
        rows, labels = load_dev()
        frozen = load_frozen()
        reserved = set(LEXICAL) | set(frozen)
        agent_methods = discover_methods(reserved)
        print(f"=== Dev evaluation: {len(rows)} SSA-MTE dev rows, {len(LPS)} language pairs ===")
        print(f"fixed rows: {list(LEXICAL) + sorted(frozen)}")
        print(f"methods on disk: {[(m['name'], m['kind']) for m in agent_methods]}", flush=True)

        # ---- phase 1: collect raw per-row scores ----
        raw = {}  # name -> {exp: list | MethodFailure}
        for name in LEXICAL:
            print(f"--- {name}", flush=True)
            raw[name] = {"ssa_mte_mte": lexical_scores(rows, name)}
        for name, spec in frozen.items():
            raw[name] = {}
            for exp in spec["experiments"]:
                raw[name][exp] = spec["preds"][EXPERIMENTS[exp]["mode"]]
        workdir = tempfile.mkdtemp(prefix="ssa_dev_eval_")
        try:
            for spec in EXPERIMENTS.values():
                _write_inputs(rows, spec["mode"], Path(workdir) / f"inputs_{spec['mode']}.jsonl")
            for m in agent_methods:
                print(f"--- {m['name']} ({m['kind']}: {m['dir']})", flush=True)
                try:
                    by_mode = run_method(m, rows, workdir)
                except Exception as e:  # evaluator-side error while running it
                    traceback.print_exc()
                    by_mode = {s["mode"]: MethodFailure(f"run error: {e}") for s in EXPERIMENTS.values()}
                raw[m["name"]] = {exp: by_mode[s["mode"]] for exp, s in EXPERIMENTS.items()}
            save_dir = os.environ.get("SSA_SAVE_PREDICTIONS_DIR")
            if save_dir:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
                for name, by_exp in raw.items():
                    keep = {exp: v for exp, v in by_exp.items() if isinstance(v, list)}
                    (Path(save_dir) / f"{name}.json").write_text(json.dumps(keep))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        # ---- phase 2: score everything ----
        lp_rows = {lp: [i for i, r in enumerate(rows) if r["lp"] == lp] for lp in LPS}
        for name, by_exp in raw.items():
            for exp, preds in by_exp.items():
                metrics = EXPERIMENTS[exp]["metrics"]
                try:
                    if isinstance(preds, MethodFailure):
                        raise preds
                    if len(preds) != len(rows):
                        raise MethodFailure(f"expected {len(rows)} scores, got {len(preds)}")
                    per_lp = correlations(preds, labels, lp_rows)
                    results[exp][name] = aggregate(per_lp, metrics)
                    details["per_lp"][exp][name] = {lp: round(v["spearman_r"], 4) for lp, v in per_lp.items()}
                    details["status"].setdefault(name, {})[exp] = "ok"
                except MethodFailure as e:
                    results[exp][name] = worst(metrics)
                    details["status"].setdefault(name, {})[exp] = f"failed: {e}"
    except Exception as e:
        traceback.print_exc()
        exit_code = 1
        details["fatal_error"] = str(e)
        for m in agent_methods:
            for exp, spec in EXPERIMENTS.items():
                results[exp].setdefault(m["name"], worst(spec["metrics"]))
                details["status"].setdefault(m["name"], {}).setdefault(exp, f"failed: evaluator error: {e}")

    write_scores(results, details)
    print("\n=== Results (dev split) ===")
    for exp, res in results.items():
        print(f"[{exp}]")
        for name, vals in res.items():
            st = details["status"].get(name, {}).get(exp, "")
            txt = "  ".join(f"{k}={v:.4f}" for k, v in vals.items())
            print(f"  {name:32s} {txt}  {'' if st == 'ok' else st}")
    print(f"written: {OUTPUT}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
