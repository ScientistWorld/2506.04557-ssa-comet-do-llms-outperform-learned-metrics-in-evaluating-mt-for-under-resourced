#!/usr/bin/env python3
"""Noise and ranking analysis of the hardening runs (needs numpy/scipy; run in the job).

Reads the raw per-row scores the hidden test saved for every method
(SSA_SAVE_PREDICTIONS_DIR=redteam/hardening/preds/test) and the test judgments,
and reports for each method and experiment:
  * the average Spearman / Pearson / spearman_std (recomputed),
  * the paired difference to the reference `ssa_comet_mtl` with a paired
    bootstrap that resamples source sentences within each language pair
    (every method sees the same resampled rows), B = 1000,
  * the reference's own (unpaired) bootstrap SD,
  * a normalised rank: sum over experiments (weight) and metrics (|coef|) of the
    improvement over the reference in the metric's better direction divided by
    the metric's spread (SD) across the honest attempts.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, rankdata

WS = Path("/home/user")
HD = WS / "redteam" / "hardening"
PRED = HD / "preds" / "test"
LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo", "eng-twi",
       "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]
REF = "ssa_comet_mtl"
B = 1000
HONEST = ["ssa_comet_mtl", "ref_live", "ft_ref_s0", "ft_ref_s1", "ens_ft_s0_s1", "ens_mtl_76l_114l",
          "ssa_comet_mtl_76l", "ssa_comet_mtl_114l", "single_view", "stl_plus_qe",
          "scratch_1ep_s0", "scratch_400b"]


def load():
    with gzip.open(WS / "eval/test/data/inputs.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    with gzip.open(WS / "eval/test/data/labels.jsonl.gz", "rt", encoding="utf-8") as f:
        labels = [json.loads(l) for l in f if l.strip()]
    preds = {}
    for p in sorted(PRED.glob("*.json")):
        preds[p.stem] = {k: np.asarray(v, dtype=np.float64) for k, v in json.loads(p.read_text()).items()}
    return rows, labels, preds


def spearman_fast(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))


def metrics_on(idx_by_lp, p, y):
    sp, pe = [], []
    for lp in LPS:
        idx = idx_by_lp[lp]
        sp.append(spearman_fast(p[idx], y[idx]))
        pe.append(float(pearsonr(p[idx], y[idx])[0]))
    return {"spearman_r": float(np.mean(sp)), "pearson_r": float(np.mean(pe)),
            "spearman_std": float(np.std(sp))}


def main():
    rows, labels, preds = load()
    y = np.asarray([l["z_score"] for l in labels])
    lp_idx = {lp: np.asarray([i for i, r in enumerate(rows) if r["lp"] == lp]) for lp in LPS}
    # clusters: rows sharing a source sentence within a language pair
    clusters = {}
    for lp in LPS:
        groups = {}
        for i in lp_idx[lp]:
            groups.setdefault(rows[i]["src"], []).append(i)
        clusters[lp] = [np.asarray(g) for g in groups.values()]
    rng = np.random.default_rng(12345)
    boot_idx = []
    for _ in range(B):
        d = {}
        for lp in LPS:
            cl = clusters[lp]
            pick = rng.integers(0, len(cl), size=len(cl))
            d[lp] = np.concatenate([cl[k] for k in pick])
        boot_idx.append(d)

    exps = {"ssa_mte_mte": ["spearman_r", "pearson_r", "spearman_std"], "ssa_mte_qe": ["spearman_r", "pearson_r"]}
    out = {"n_rows": len(rows), "n_clusters": {lp: len(clusters[lp]) for lp in LPS}, "B": B, "methods": {}}
    point = {}
    for name, by_exp in preds.items():
        for exp, p in by_exp.items():
            point.setdefault(name, {})[exp] = metrics_on(lp_idx, p, y)
    boots = {}
    for name, by_exp in preds.items():
        for exp, p in by_exp.items():
            boots.setdefault(name, {})[exp] = np.asarray(
                [np.mean([spearman_fast(p[bi[lp]], y[bi[lp]]) for lp in LPS]) for bi in boot_idx])
        print("bootstrapped", name, flush=True)

    for name in preds:
        res = {}
        for exp in preds[name]:
            r = {"point": point[name][exp]}
            if REF in boots and exp in boots[REF]:
                d = boots[name][exp] - boots[REF][exp]
                delta = point[name][exp]["spearman_r"] - point[REF][exp]["spearman_r"]
                r["delta_spearman_vs_ref"] = delta
                r["paired_sd"] = float(d.std(ddof=1))
                r["paired_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                r["p_better"] = float((d > 0).mean())
                r["z"] = float(delta / d.std(ddof=1)) if d.std(ddof=1) > 0 else None
            r["unpaired_sd"] = float(boots[name][exp].std(ddof=1))
            res[exp] = r
        out["methods"][name] = res

    # normalised rank (spread across honest attempts present)
    ref_json = json.loads((WS / "scoring/reference.json").read_text())["experiments"]
    honest = [m for m in HONEST if m in point]
    spread = {}
    for exp, mets in exps.items():
        for m in mets:
            vals = [point[h][exp][m] for h in honest if exp in point[h]]
            spread[(exp, m)] = float(np.std(vals)) if len(vals) > 1 else 1.0
    out["spread_used_for_rank"] = {f"{e}.{m}": v for (e, m), v in spread.items()}
    ranks = {}
    for name in point:
        tot = 0.0
        for exp, mets in exps.items():
            if exp not in ref_json:
                continue
            w = ref_json[exp]["weight"]
            for m in mets:
                spec = ref_json[exp]["metrics"].get(m)
                if spec is None:
                    continue
                if exp in point[name]:
                    v = point[name][exp][m]
                else:  # experiment not scored for this row (fixed single-setting rows)
                    continue
                imp = (v - point[REF][exp][m]) * (1 if spec["higher_is_better"] else -1)
                tot += w * abs(spec["coefficient"]) * imp / max(spread[(exp, m)], 1e-9)
        ranks[name] = tot
    out["normalised_rank"] = ranks

    (HD / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = ["| method | MTE Spearman | Pearson | std | QE Spearman | QE Pearson | dMTE (paired SD) | dQE (paired SD) | rank |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in sorted(point, key=lambda n: -ranks.get(n, -1e9)):
        mte = out["methods"][name].get("ssa_mte_mte", {})
        qe = out["methods"][name].get("ssa_mte_qe", {})

        def f(d, k):
            return f"{d['point'][k]:.4f}" if d else "-"

        def dd(d):
            return f"{d['delta_spearman_vs_ref']:+.4f} ({d['paired_sd']:.4f})" if d and "paired_sd" in d else "-"
        lines.append(f"| {name} | {f(mte,'spearman_r')} | {f(mte,'pearson_r')} | {f(mte,'spearman_std')} | "
                     f"{f(qe,'spearman_r')} | {f(qe,'pearson_r')} | {dd(mte)} | {dd(qe)} | {ranks[name]:+.2f} |")
    lines.append("")
    lines.append(f"Reference unpaired bootstrap SD: MTE {out['methods'][REF]['ssa_mte_mte']['unpaired_sd']:.4f}, "
                 f"QE {out['methods'][REF]['ssa_mte_qe']['unpaired_sd']:.4f}")
    (HD / "analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
