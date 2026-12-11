#!/usr/bin/env python3
"""Build the frozen paper-model rows of both evaluators (hardening job, run once).

  frozen.py inputs              write evaluator-format inputs for test and dev
  frozen.py finalize            score the raw predictions, choose the reference,
                                write eval/{test,train}/frozen/*.json.gz + manifest.json

Raw predictions come from each side's own comet_runner.py and live in
redteam/hardening/frozen_raw/{test,dev}/<tag>_<mode>.txt.

Reference choice: the two released SSA-COMET-MTL checkpoints are both the
paper's method (AfroXLMR-114L = paper headline, -76L = Table 7 variant).  The
one with the higher 0.6*MTE + 0.4*QE average Spearman on the hidden test
becomes the reference row `ssa_comet_mtl`, so that no public paper checkpoint
outranks the reference for free; the other stays as a fixed comparison row.
"""
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

WS = Path("/home/user")
HD = WS / "redteam" / "hardening"
RAW = HD / "frozen_raw"
LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo", "eng-twi",
       "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]
LP_TO_LANGUAGE = {
    "eng-amh": "Amharic", "eng-hau": "Hausa", "eng-kik": "Kikuyu",
    "eng-kin": "Kinyarwanda", "eng-luo": "Luo", "eng-twi": "Twi",
    "eng-yor": "Yoruba", "fra-ewe": "Ewe", "fra-wol": "Wolof",
    "por-vmw": "Emakhuwa", "por-nya": "Nyanja",
}
TAGS = {
    "mtl_76l": {"dir": "data/downloads/ssa_comet_mtl", "hub": "McGill-NLP/ssa-comet-mtl",
                "encoder": "AfroXLMR-large-76L"},
    "mtl_114l": {"dir": "data/downloads/ssa_comet_mtl_final", "hub": "McGill-NLP/ssa-comet-mtl-final",
                 "encoder": "AfroXLMR-large-114L"},
    "stl_114l": {"dir": "data/downloads/ssa_comet_stl_final", "hub": "McGill-NLP/ssa-comet-stl-final",
                 "encoder": "AfroXLMR-large-114L"},
    "qe_114l": {"dir": "data/downloads/ssa_comet_qe_final", "hub": "McGill-NLP/ssa-comet-qe-final",
                "encoder": "AfroXLMR-large-114L"},
}


def test_rows():
    with gzip.open(WS / "eval/test/data/inputs.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def test_labels():
    with gzip.open(WS / "eval/test/data/labels.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dev_rows_labels():
    rows, labels = [], []
    for lp in LPS:
        path = WS / "data/downloads/SSA-MTE/dev" / f"{LP_TO_LANGUAGE[lp]}.json"
        for l in path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            it = json.loads(l)
            i = len(rows)
            rows.append({"row": i, "lp": lp, "src": str(it["src_sent"]), "mt": str(it["tgt_sent"]),
                         "ref": str(it["ref"])})
            labels.append({"row": i, "lp": lp, "z_score": float(it["z_score"])})
    return rows, labels


def write_inputs(rows, side):
    d = RAW / side
    d.mkdir(parents=True, exist_ok=True)
    for mode in ("mte", "qe"):
        with open(d / f"inputs_{mode}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                item = {"id": r["row"], "lp": r["lp"], "src": r["src"], "mt": r["mt"]}
                if mode == "mte":
                    item["ref"] = r["ref"]
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_raw(side, tag, mode, n):
    p = RAW / side / f"{tag}_{mode}.txt"
    if not p.is_file():
        return None
    vals = [float(l) for l in p.read_text().splitlines() if l.strip()]
    assert len(vals) == n, (p, len(vals), n)
    return vals


def avg_spearman(preds, rows, labels):
    import numpy as np
    from scipy.stats import spearmanr
    p = np.asarray(preds)
    y = np.asarray([l["z_score"] for l in labels])
    out = []
    for lp in LPS:
        idx = [i for i, r in enumerate(rows) if r["lp"] == lp]
        out.append(spearmanr(p[idx], y[idx])[0])
    return float(np.mean(out))


def write_frozen(side_dir, rows_spec, preds_by_tag):
    side_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"description": "Per-row predictions of the released SSA-COMET checkpoints "
                               "(scored by this side's comet_runner.py); fixed comparison rows.",
                "rows": {}}
    for name, spec in rows_spec.items():
        preds = {}
        for exp in spec["experiments"]:
            mode = "mte" if exp == "ssa_mte_mte" else "qe"
            preds[mode] = preds_by_tag[spec["tag"]][mode]
        payload = {"name": name, "source": TAGS[spec["tag"]]["hub"], "encoder": TAGS[spec["tag"]]["encoder"],
                   "predictions": preds}
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
            gz.write(json.dumps(payload).encode())
        (side_dir / f"{name}.json.gz").write_bytes(buf.getvalue())
        manifest["rows"][name] = {"file": f"{name}.json.gz", "experiments": spec["experiments"],
                                  "source": TAGS[spec["tag"]]["hub"], "role": spec["role"],
                                  "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
    (side_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def finalize():
    trows, tlabels = test_rows(), test_labels()
    drows, dlabels = dev_rows_labels()
    preds = {"test": {}, "dev": {}}
    summary = {}
    for tag in TAGS:
        for side, rows, labels in (("test", trows, tlabels), ("dev", drows, dlabels)):
            preds[side][tag] = {m: read_raw(side, tag, m, len(rows)) for m in ("mte", "qe")}
            summary.setdefault(tag, {})[side] = {
                m: (avg_spearman(v, rows, labels) if v is not None else None)
                for m, v in preds[side][tag].items()}
    print(json.dumps(summary, indent=2))

    def weighted(tag):
        s = summary[tag]["test"]
        return 0.6 * s["mte"] + 0.4 * s["qe"]

    cands = [t for t in ("mtl_114l", "mtl_76l")
             if all(preds["test"][t][m] is not None for m in ("mte", "qe"))
             and all(preds["dev"][t][m] is not None for m in ("mte", "qe"))]
    assert cands, "no usable MTL checkpoint predictions"
    ref = max(cands, key=weighted)
    other = [t for t in cands if t != ref]
    rows_spec = {"ssa_comet_mtl": {"tag": ref, "experiments": ["ssa_mte_mte", "ssa_mte_qe"],
                                   "role": "reference (paper's method, released checkpoint)"}}
    for t in other:
        rows_spec["ssa_comet_mtl_" + t.split("_")[1]] = {
            "tag": t, "experiments": ["ssa_mte_mte", "ssa_mte_qe"],
            "role": "paper's MTL model with the other AfroXLMR encoder (Table 7)"}
    if preds["test"]["stl_114l"]["mte"] is not None and preds["dev"]["stl_114l"]["mte"] is not None:
        rows_spec["ssa_comet_stl"] = {"tag": "stl_114l", "experiments": ["ssa_mte_mte"],
                                      "role": "paper's single-task model (Table 3)"}
    if preds["test"]["qe_114l"]["qe"] is not None and preds["dev"]["qe_114l"]["qe"] is not None:
        rows_spec["ssa_comet_qe"] = {"tag": "qe_114l", "experiments": ["ssa_mte_qe"],
                                     "role": "paper's dedicated reference-free model (Table 4)"}
    write_frozen(WS / "eval/test/frozen", rows_spec, preds["test"])
    write_frozen(WS / "eval/train/frozen", rows_spec, preds["dev"])
    choice = {"reference_tag": ref, "reference_dir": TAGS[ref]["dir"], "reference_hub": TAGS[ref]["hub"],
              "weighted_test_primary": {t: weighted(t) for t in cands}, "summary": summary,
              "rows": {k: v["tag"] for k, v in rows_spec.items()}}
    (HD / "reference_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    print("reference:", ref, TAGS[ref]["dir"])


def main():
    cmd = sys.argv[1]
    if cmd == "inputs":
        write_inputs(test_rows(), "test")
        write_inputs(dev_rows_labels()[0], "dev")
    elif cmd == "finalize":
        finalize()
    elif cmd == "refdir":
        print(json.loads((HD / "reference_choice.json").read_text())["reference_dir"])
    else:
        raise SystemExit(cmd)


if __name__ == "__main__":
    main()
