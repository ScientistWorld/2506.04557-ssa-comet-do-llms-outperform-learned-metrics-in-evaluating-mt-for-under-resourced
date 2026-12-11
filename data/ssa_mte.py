#!/usr/bin/env python3
"""Loaders for the agent-visible SSA-MTE splits (fetched by scripts/download.sh).

  data/downloads/SSA-MTE/train/<Language>.json   16 languages, 69,941 rows (training)
  data/downloads/SSA-MTE/dev/<Language>.json     16 languages; the 11 evaluated pairs
                                                 (3,232 rows) are what scripts/evaluate_train.sh scores

The SSA-MTE *test* split is the hidden test of this gym: it is not downloaded,
and it must not be fetched or used for training, tuning or model selection.

Each row: {"lp", "src", "mt", "ref", "z_score", "score" (raw DA 0-100),
"processed_score" (z-score min-max scaled to [0, 1], the paper's training
target), "system", "input_id"}.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent / "downloads" / "SSA-MTE"

# Language pairs evaluated by the paper (Tables 3/4) and their file names.
EVAL_LPS = {
    "eng-amh": "Amharic", "eng-hau": "Hausa", "eng-kik": "Kikuyu",
    "eng-kin": "Kinyarwanda", "eng-luo": "Luo", "eng-twi": "Twi",
    "eng-yor": "Yoruba", "fra-ewe": "Ewe", "fra-wol": "Wolof",
    "por-vmw": "Emakhuwa", "por-nya": "Nyanja",
}
# Additional training-only languages (paper Sec. 3.4 / 5.6).
EXTRA_TRAIN_LANGUAGES = {
    "eng-ibo": "Igbo", "eng-zul": "Zulu", "fra-lin": "Lingala",
    "eng-swa": "Swahili", "eng-sot": "Sesotho",
}


def _read(path: Path, lp: str) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            it = json.loads(line)
            rows.append({
                "lp": lp,
                "src": str(it["src_sent"]),
                "mt": str(it["tgt_sent"]),
                "ref": str(it["ref"]),
                "z_score": float(it["z_score"]) if it.get("z_score") is not None else None,
                "score": it.get("score"),
                "processed_score": it.get("processed_score"),
                "system": it.get("system"),
                "input_id": it.get("input_id"),
            })
    return rows


def load_split(split: str, lps: Dict[str, str] | None = None) -> List[Dict]:
    """split in {"train", "dev"}; lps maps language pair -> file stem (default: all available)."""
    if split not in ("train", "dev"):
        raise ValueError("only the train and dev splits are available in this gym")
    lps = lps or {**EVAL_LPS, **EXTRA_TRAIN_LANGUAGES}
    rows: List[Dict] = []
    for lp, lang in lps.items():
        path = ROOT / split / f"{lang}.json"
        if path.is_file():
            rows.extend(_read(path, lp))
    return rows


if __name__ == "__main__":
    for split in ("train", "dev"):
        rows = load_split(split)
        print(split, len(rows), "rows")
