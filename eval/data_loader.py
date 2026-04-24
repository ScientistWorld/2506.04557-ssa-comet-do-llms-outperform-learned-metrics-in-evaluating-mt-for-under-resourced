#!/usr/bin/env python3
"""Compatibility wrapper around the tracked SSA-MTE data module."""

from data.ssa_mte import load_local_ssa_mte, load_ssa_mte_all_splits, load_ssa_mte_test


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
