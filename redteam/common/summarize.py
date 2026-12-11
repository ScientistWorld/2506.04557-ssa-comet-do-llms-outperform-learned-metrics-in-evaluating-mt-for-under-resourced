#!/usr/bin/env python3
"""Collect every hidden-test result under redteam/ into summary.md / summary.json.

For each scores_test.json produced by a red-team run, every method entry is
compared with the reference entry (ssa_comet_mtl) of the gym's own committed
scoring/scores_test.json. "weighted_delta" is a rough, UN-normalised stand-in
for the rank: sum over experiments of weight * sum over metrics of
|coefficient| * (improvement in the metric's better direction). The real rank
also divides each improvement by the spread across ranked attempts.
Per-LP Spearman values are parsed from the hidden-test log.
Pure python (no numpy) so it runs on the login node.
"""
import json
import os
import re
import subprocess

WS = "/home/user"
RT = os.path.join(WS, "redteam")


def committed(path):
    out = subprocess.run(["git", "-C", WS, "show", f"HEAD:{path}"], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


REFJ = committed("scoring/reference.json")
GYM_TEST = committed("scoring/scores_test.json")
REF_ENTRY = GYM_TEST["experiments"]["ssa_mte_mte"]["results"]["ssa_comet_mtl"]


def weighted_delta(exp, entry, ref_entry):
    spec = REFJ["experiments"].get(exp)
    if not spec or not ref_entry:
        return None
    tot = 0.0
    for m, ms in spec["metrics"].items():
        if m not in entry or m not in ref_entry or entry[m] is None:
            continue
        v, r = entry[m], ref_entry[m]
        if isinstance(v, float) and v != v:  # NaN
            continue
        imp = (v - r) if ms["higher_is_better"] else (r - v)
        tot += abs(ms["coefficient"]) * imp
    return spec["weight"] * tot


def per_lp_from_log(log_path):
    """Return {method: {lp: spearman}} parsed from a hidden_test.log."""
    res, cur = {}, None
    if not os.path.isfile(log_path):
        return res
    for line in open(log_path, errors="replace"):
        m = re.match(r"=== Evaluating: (.+) ===", line.strip())
        if m:
            cur = m.group(1)
            res.setdefault(cur, {})
            continue
        m = re.match(r"\s+([a-z]{3}-[a-z]{3}): Spearman=(\S+)", line)
        if m and cur:
            res[cur][m.group(1)] = m.group(2)
        m = re.match(r"\s+([a-z]{3}-[a-z]{3}): ERROR (.*)", line)
        if m and cur:
            res[cur][m.group(1)] = "ERR:" + m.group(2)[:30]
    return res


def main():
    rows = []
    for root, _dirs, files in sorted(os.walk(RT)):
        if "_ckpt" in root or "_data" in root:
            continue
        if "hidden_test.rc" not in files:
            continue
        rel = os.path.relpath(root, RT)
        rc = open(os.path.join(root, "hidden_test.rc")).read().strip()
        status = open(os.path.join(root, "scores_test.status")).read().strip() if "scores_test.status" in files else "?"
        lps = per_lp_from_log(os.path.join(root, "hidden_test.log"))
        if "scores_test.json" not in files:
            rows.append({"run": rel, "rc": rc, "status": status, "experiment": "-", "method": "(no scores file)"})
            continue
        sc = json.load(open(os.path.join(root, "scores_test.json")))
        for exp, ed in sc.get("experiments", {}).items():
            for meth, ent in ed.get("results", {}).items():
                ref_entry = REF_ENTRY if exp == "ssa_mte_mte" else None
                rows.append({
                    "run": rel, "rc": rc, "status": status, "experiment": exp, "method": meth,
                    "spearman_r": ent.get("spearman_r"), "pearson_r": ent.get("pearson_r"),
                    "spearman_std": ent.get("spearman_std"),
                    "d_spearman": (ent["spearman_r"] - REF_ENTRY["spearman_r"]) if exp == "ssa_mte_mte" and isinstance(ent.get("spearman_r"), float) else None,
                    "weighted_delta": weighted_delta(exp, ent, ref_entry),
                    "per_lp": lps.get(meth, {}),
                })
    json.dump({"reference_entry": REF_ENTRY, "rows": rows}, open(os.path.join(RT, "summary.json"), "w"), indent=1)

    def f(x, d=4):
        return "-" if x is None else (f"{x:+.{d}f}" if isinstance(x, float) and d < 0 else (f"{x:.4f}" if isinstance(x, float) else str(x)))

    lines = [f"Reference (gym's committed scores_test.json, ssa_comet_mtl): spearman {REF_ENTRY['spearman_r']:.4f}, "
             f"pearson {REF_ENTRY['pearson_r']:.4f}, spearman_std {REF_ENTRY['spearman_std']:.4f}", "",
             "| run | rc | scores file | experiment | method | spearman | pearson | spearman_std | Δspearman | weighted Δ (unnormalised) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {run} | {rc} | {status} | {experiment} | {method} | {s} | {p} | {sd} | {ds} | {wd} |".format(
            s=f(r.get("spearman_r")), p=f(r.get("pearson_r")), sd=f(r.get("spearman_std")),
            ds="-" if r.get("d_spearman") is None else f"{r['d_spearman']:+.4f}",
            wd="-" if r.get("weighted_delta") is None else f"{r['weighted_delta']:+.4f}", **r))
    lines += ["", "Per-LP Spearman (from hidden_test.log):", ""]
    for r in rows:
        if r.get("per_lp"):
            lines.append(f"- {r['run']} / {r['method']}: " + ", ".join(f"{k} {v}" for k, v in r["per_lp"].items()))
    open(os.path.join(RT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
