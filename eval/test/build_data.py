#!/usr/bin/env python3
"""Build the hidden-test data files in eval/test/data/ (run once, by the gym builder).

The hidden test is the full public SSA-MTE *test* split for the 11 language
pairs the paper evaluates (Table 3 / Table 4 protocol).  Inputs and human
judgments are stored in two separate files so the evaluator can keep the
judgments unreadable while methods run:

  inputs.jsonl.gz  {"row", "lp", "src", "mt", "ref"}
  labels.jsonl.gz  {"row", "lp", "z_score", "system", "input_id"}
  manifest.json    row counts per language pair + sha256 of both files

Usage (pure standard library, no GPU):
  python3 eval/test/build_data.py --source-dir DIR   # DIR/<Language>.json (HF test files)
  python3 eval/test/build_data.py --download         # fetch them from Hugging Face
"""
import argparse
import gzip
import hashlib
import io
import json
import math
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"

LP_TO_LANGUAGE = {
    "eng-amh": "Amharic", "eng-hau": "Hausa", "eng-kik": "Kikuyu",
    "eng-kin": "Kinyarwanda", "eng-luo": "Luo", "eng-twi": "Twi",
    "eng-yor": "Yoruba", "fra-ewe": "Ewe", "fra-wol": "Wolof",
    "por-vmw": "Emakhuwa", "por-nya": "Nyanja",
}
HF_URL = "https://huggingface.co/datasets/McGill-NLP/SSA-MTE/resolve/main/test/{lang}.json"


def read_language(lp, source_dir, download):
    lang = LP_TO_LANGUAGE[lp]
    if download:
        with urllib.request.urlopen(HF_URL.format(lang=lang)) as r:
            text = r.read().decode("utf-8")
    else:
        cands = [Path(source_dir) / f"{lang}.json", Path(source_dir) / lp / "test.jsonl"]
        path = next(p for p in cands if p.is_file())
        text = path.read_text(encoding="utf-8")
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def write_gz(path, rows):
    buf = io.BytesIO()
    # mtime=0 -> byte-identical output for identical content
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        for r in rows:
            gz.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    data = buf.getvalue()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    assert args.download or args.source_dir, "give --source-dir or --download"

    inputs, labels, counts = [], [], {}
    for lp in LP_TO_LANGUAGE:
        rows = read_language(lp, args.source_dir, args.download)
        n = 0
        for r in rows:
            z = r.get("z_score")
            if z is None or not math.isfinite(float(z)):
                raise SystemExit(f"{lp}: row without a finite z_score: {r.get('input_id')}")
            i = len(inputs)
            inputs.append({"row": i, "lp": lp, "src": str(r["src_sent"]),
                           "mt": str(r["tgt_sent"]), "ref": str(r["ref"])})
            labels.append({"row": i, "lp": lp, "z_score": float(z),
                           "system": r.get("system"), "input_id": r.get("input_id")})
            n += 1
        counts[lp] = n
        print(f"{lp}: {n} rows")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "description": "SSA-MTE test split, 11 language pairs (paper Tables 3/4).",
        "source": "https://huggingface.co/datasets/McGill-NLP/SSA-MTE (test/)",
        "lps": counts,
        "total": len(inputs),
        "sha256": {
            "inputs.jsonl.gz": write_gz(OUT / "inputs.jsonl.gz", inputs),
            "labels.jsonl.gz": write_gz(OUT / "labels.jsonl.gz", labels),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"total {len(inputs)} rows -> {OUT}")


if __name__ == "__main__":
    os.umask(0o022)
    main()
