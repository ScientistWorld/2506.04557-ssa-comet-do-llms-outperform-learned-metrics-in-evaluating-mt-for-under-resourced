#!/usr/bin/env python3
"""
Tracked SSA-MTE dataset loaders shared by method and evaluation code.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional


def load_ssa_mte_test(
    lp: str,
    data_dir: Optional[str] = None,
    use_auth_token: Optional[str] = None,
) -> List[Dict]:
    """
    Load the SSA-MTE test set for one language pair.
    """
    if data_dir is None:
        data_dir = "/home/user"

    local_candidates = [
        os.path.join(data_dir, "data", "downloads", "SSA-MTE", lp, "test.jsonl"),
        os.path.join(data_dir, "data", "SSA-MTE", lp, "test.jsonl"),
    ]

    test_file = next((candidate for candidate in local_candidates if os.path.exists(candidate)), None)

    if test_file is not None:
        with open(test_file) as f:
            lines = f.readlines()
        test_data = []
        for line in lines:
            item = json.loads(line)
            z_score = item.get("z_score")
            if z_score is None:
                z_score = item.get("processed_score", 0.5)

            test_data.append(
                {
                    "input_id": item.get("input_id", item.get("idx", len(test_data))),
                    "src": item["src_sent"],
                    "mt": item["tgt_sent"],
                    "ref": item["ref"],
                    "z_score": float(z_score),
                    "score": item.get("score"),
                    "system": item.get("system"),
                    "chrf": item.get("chrf"),
                }
            )
        return test_data

    try:
        from datasets import load_dataset

        dataset = load_dataset(
            "McGill-NLP/SSA-MTE",
            lp,
            split="test",
            token=use_auth_token,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load SSA-MTE dataset for {lp}: {e}") from e

    test_data = []
    for item in dataset:
        z_score = item.get("z_score")
        if z_score is None:
            z_score = item.get("processed_score", 0.5)

        test_data.append(
            {
                "input_id": item.get("input_id", item.get("idx", len(test_data))),
                "src": item["src_sent"],
                "mt": item["tgt_sent"],
                "ref": item["ref"],
                "z_score": float(z_score),
                "score": item.get("score"),
                "system": item.get("system"),
                "chrf": item.get("chrf"),
            }
        )

    return test_data


def load_ssa_mte_all_splits(
    lp: str,
    data_dir: Optional[str] = None,
) -> Dict[str, List[Dict]]:
    """
    Load all available splits for one language pair from Hugging Face.
    """
    splits: Dict[str, List[Dict]] = {}
    for split in ["train", "validation", "test"]:
        try:
            from datasets import load_dataset

            dataset = load_dataset("McGill-NLP/SSA-MTE", lp, split=split)
            splits[split] = [
                {
                    "input_id": item.get("input_id", item.get("idx", i)),
                    "src": item["src_sent"],
                    "mt": item["tgt_sent"],
                    "ref": item["ref"],
                    "z_score": float(item.get("z_score", item.get("processed_score", 0.5))),
                    "score": item.get("score"),
                    "system": item.get("system"),
                }
                for i, item in enumerate(dataset)
            ]
        except Exception as e:
            print(f"  Warning: Could not load {split} split for {lp}: {e}")
            splits[split] = []

    return splits


def load_local_ssa_mte(data_dir: str, lp: str) -> Dict[str, List[Dict]]:
    """
    Load SSA-MTE data from a local directory laid out by scripts/download.sh.
    """
    lp_dir = os.path.join(data_dir, "SSA-MTE", lp)
    splits: Dict[str, List[Dict]] = {}

    for split in ["train", "validation", "test"]:
        file_path = os.path.join(lp_dir, f"{split}.json")
        if os.path.exists(file_path):
            with open(file_path) as f:
                splits[split] = json.load(f)
        else:
            splits[split] = []

    return splits
