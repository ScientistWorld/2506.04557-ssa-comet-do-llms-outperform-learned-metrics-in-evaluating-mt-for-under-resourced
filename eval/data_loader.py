#!/usr/bin/env python3
"""
Data loader for SSA-MTE dataset from HuggingFace.
"""

import os
from typing import Dict, List, Optional

from datasets import load_dataset


def load_ssa_mte_test(
    lp: str,
    data_dir: Optional[str] = None,
    use_auth_token: Optional[str] = None
) -> List[Dict]:
    """
    Load the SSA-MTE test set for a specific language pair.

    Args:
        lp: Language pair (e.g., "eng-amh", "fra-ewe")
        data_dir: Local data directory (if data is already downloaded)
        use_auth_token: HuggingFace auth token (for gated datasets)

    Returns:
        List of dicts with keys: src, mt, ref, z_score, and other fields
    """
    if data_dir and os.path.exists(os.path.join(data_dir, lp)):
        # Load from local directory
        lp_dir = os.path.join(data_dir, lp)
        test_path = os.path.join(lp_dir, "test.jsonl")
        if os.path.exists(test_path):
            import json
            data = []
            with open(test_path) as f:
                for line in f:
                    data.append(json.loads(line))
            return data
        else:
            raise FileNotFoundError(f"Test file not found: {test_path}")

    # Load from HuggingFace
    try:
        dataset = load_dataset(
            "McGill-NLP/SSA-MTE",
            lp,
            split="test",
            trust_remote_code=True,
            token=use_auth_token,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load SSA-MTE dataset for {lp}: {e}")

    # Convert to list of dicts
    test_data = []
    for item in dataset:
        # Use the z_score field (human z-normalized score) as the target
        # This matches the paper's evaluation protocol
        z_score = item.get("z_score")
        if z_score is None:
            # Fallback to processed_score if z_score is not available
            z_score = item.get("processed_score", 0.5)

        test_data.append({
            "input_id": item.get("input_id", item.get("idx", len(test_data))),
            "src": item["src_sent"],
            "mt": item["tgt_sent"],  # tgt_sent is the machine translation
            "ref": item["ref"],
            "z_score": float(z_score),
            "score": item.get("score"),
            "system": item.get("system"),
            "chrf": item.get("chrf"),
        })

    return test_data


def load_ssa_mte_all_splits(
    lp: str,
    data_dir: Optional[str] = None,
) -> Dict[str, List[Dict]]:
    """
    Load all splits (train, validation, test) for a language pair.
    """
    splits = {}
    for split in ["train", "validation", "test"]:
        try:
            from datasets import load_dataset
            dataset = load_dataset(
                "McGill-NLP/SSA-MTE",
                lp,
                split=split,
                trust_remote_code=True,
            )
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
    Load SSA-MTE data from a local directory (after download.sh has been run).

    Expected structure:
        data_dir/
            SSA-MTE/
                eng-amh/
                    train.json
                    validation.json
                    test.json
                ...

    Args:
        data_dir: Path to the data directory
        lp: Language pair name

    Returns:
        Dict with train/validation/test splits
    """
    import json

    lp_dir = os.path.join(data_dir, "SSA-MTE", lp)
    splits = {}

    for split in ["train", "validation", "test"]:
        file_path = os.path.join(lp_dir, f"{split}.json")
        if os.path.exists(file_path):
            with open(file_path) as f:
                data = json.load(f)
            splits[split] = data
        else:
            splits[split] = []

    return splits


if __name__ == "__main__":
    # Quick test
    import sys
    lp = sys.argv[1] if len(sys.argv) > 1 else "eng-amh"
    print(f"Loading SSA-MTE test data for {lp}...")
    data = load_ssa_mte_test(lp)
    print(f"Loaded {len(data)} test samples")
    if data:
        print(f"First sample: src={data[0]['src'][:50]}...")
        print(f"  z_score: {data[0]['z_score']}")
