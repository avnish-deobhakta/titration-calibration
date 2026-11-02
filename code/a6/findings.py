"""Exploratory (not pre-registered): finding-by-finding comparison of the models with DDXPlus. Version a6.
Uses analyze.py (code a2) unchanged.

Three steps of every case add exactly one item of information:
  L0 -> L1  the reason for visit (chief complaint)
  L1 -> L2  one more question and its answer
  L2 -> L3  one more question and its answer
For each such step, the change in the truth (log p after minus log p before) is DDXPlus's verdict on that one
finding, and the change in a model's answer is the model's verdict on the same finding. The finding itself is
recovered as the lines of the case text that the step added.

Section 1: per step, how well each model's single-finding update agrees with DDXPlus (weighted correlation, as in
a5, and the weighted slope of the model's change on the truth's change).
Section 2: findings where all three language models agree with each other and disagree with DDXPlus, ranked, for
clinical adjudication. For each (finding, diagnosis): the factor by which the diagnosis's probability changes
according to DDXPlus and according to each model (median over the cases where it occurs). The full table, every
finding and diagnosis, is written to findings_all.csv.

Logs use a floor of 0.001 on both sides (as in a5). Factors are shown clipped to 1/1000 and 1000.

  python findings.py --cases C --results R1 [R2 ...] --conditions COND --out-dir OUT [--truth nb|net]
      [--net-truth NET] [--min-n 3] [--boot 5000]
"""
import argparse
import collections
import csv
import json
import os

import numpy as np

import analyze as A

FLOOR = 1e-3
RELEVANT = 0.02          # a diagnosis is discussed only if it has at least this probability before or after
DISAGREE = np.log(2)     # a model "disagrees" if its log factor differs from DDXPlus's by more than log 2
STEPS = [(0, 1), (1, 2), (2, 3)]
SKIP = ("Other questions asked", "No other questions", "No other information", "Patient:")


def wstats(u, v, w):
    """Row-wise weighted covariance and variances of u and v."""
    mu, mv = (w * u).sum(-1, keepdims=True), (w * v).sum(-1, keepdims=True)
    du, dv = u - mu, v - mv
    return (w * du * dv).sum(-1), (w * du * du).sum(-1), (w * dv * dv).sum(-1)


def fx(lg):
    f = float(np.exp(np.clip(lg, -np.log(1000), np.log(1000))))
    return f"x{f:.2g}" if f >= 1 else f"/{1 / f:.2g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True, nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--truth", default="nb", choices=["nb", "net"])
    ap.add_argument("--net-truth", default=None)
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    a.missing = "drop"
    os.makedirs(a.out_dir, exist_ok=True)
    D = A.load(a)
    K, C, L, levels, P, keys = D["K"], D["C"], D["L"], D["levels"], D["P"], D["keys"]
    names = D["meta"].get("names", {k: k for k in keys})
    llms = [m for m in A.LLMS if (A.ARM_MAIN, 0, m) in D["Q"]]
    Q = {m: D["Q"][(A.ARM_MAIN, 0, m)] for m in llms}
    if (A.ARM_MAIN, 0, "jev") in D["Q"]:
        Q["jev"] = D["Q"][(A.ARM_MAIN, 0, "jev")]
    systems = [m for m in ["jev"] + llms if m in Q]
    text = {}
    for line in open(a.cases + ".prompts"):
        r = json.loads(line)
        text[r["prompt_id"]] = r["text"]
    nz = np.nan_to_num
    lg = lambda x: np.log(np.maximum(nz(x), FLOOR))
    rng = np.random.default_rng(A.SEED + 31)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(a.boot)]).astype(float)

    def added(c, l0, l1):
        t0 = set(text[D["PID"][c, l0]].splitlines())
        new = [s.strip().lstrip("- ").strip() for s in text[D["PID"][c, l1]].splitlines()
               if s not in t0 and not s.strip().startswith(SKIP)]
        return " / ".join(new) if new else None

    # ---- 1. single-finding agreement per step
    out = [f"# Finding-by-finding comparison with DDXPlus (exploratory; truth: {a.truth})\n",
           "Each step below adds exactly one finding. Direction r compares the model's change with DDXPlus's change for "
           "that finding, weighted to where the probability is and pooled over cases (1 = identical). Compare with the "
           "all-findings direction in a5 (about 0.4 to 0.5): if single findings score much higher, the models know the "
           "individual findings and go wrong when combining them; if about the same, the per-finding knowledge itself "
           "differs from DDXPlus. 95% case-bootstrap intervals. (The slope is kept in the JSON only: with the 0.001 "
           "floor it compresses extreme factors and is not interpretable as an evidence weight.)\n",
           "## 1. How well single findings are used\n",
           "| Step | " + " | ".join(f"{m} r" for m in systems) + " |", "|---|" + "---|" * len(systems)]
    Res = {"settings": {"truth": a.truth, "min_n": a.min_n}, "steps": {}}
    for l0, l1 in STEPS:
        t = lg(P[:, l1]) - lg(P[:, l0])
        cells = []
        for m in systems:
            q = Q[m]
            ok = np.isfinite(q[:, l0]).all(-1) & np.isfinite(q[:, l1]).all(-1) & np.isfinite(P[:, l1]).all(-1)
            u = lg(q[:, l1]) - lg(q[:, l0])
            w = (nz(P[:, l0]) + nz(P[:, l1]) + nz(q[:, l0]) + nz(q[:, l1])) / 4
            cov, vu, vt = wstats(u, t, w)
            ok &= vt > 0.01  # the finding must move the truth at all; otherwise direction is undefined
            cov, vu, vt = (np.where(ok, x, 0.0) for x in (cov, vu, vt))
            with np.errstate(invalid="ignore", divide="ignore"):
                # pooled over case-levels (ratios of sums), so findings that barely move the truth cannot dominate
                rb = (W @ cov) / np.sqrt((W @ vu) * (W @ vt))
                sb = (W @ cov) / (W @ vt)
            res = {"r": (float(cov.sum() / np.sqrt(vu.sum() * vt.sum())), A.ci(rb)),
                   "slope": (float(cov.sum() / vt.sum()), A.ci(sb)), "n": int(ok.sum())}
            Res["steps"].setdefault(f"{levels[l0]}->{levels[l1]}", {})[m] = res
            cells.append(f"{res['r'][0]:.2f} [{res['r'][1][0]:.2f}, {res['r'][1][1]:.2f}] (n={res['n']})")
        out.append(f"| {levels[l0].split('_')[0]} to {levels[l1].split('_')[0]} | " + " | ".join(cells) + " |")

    # ---- 2. per (finding, diagnosis) factors
    agg = collections.defaultdict(lambda: {"truth": [], **{m: [] for m in systems}, "cases": set(), "step": set()})
    for l0, l1 in STEPS:
        for c in range(C):
            if not np.isfinite(P[c, l1]).all():
                continue
            f = added(c, l0, l1)
            if f is None:
                continue
            have = [m for m in llms if np.isfinite(Q[m][c, l0]).all() and np.isfinite(Q[m][c, l1]).all()]
            if len(have) < len(llms):
                continue
            t = lg(P[c, l1]) - lg(P[c, l0])
            rel = (P[c, l0] >= RELEVANT) | (P[c, l1] >= RELEVANT)
            for m in llms:
                rel |= (Q[m][c, l0] >= RELEVANT) | (Q[m][c, l1] >= RELEVANT)
            for d in np.nonzero(rel)[0]:
                g = agg[(f, keys[d])]
                g["truth"].append(t[d])
                for m in systems:
                    if np.isfinite(Q[m][c, l0]).all() and np.isfinite(Q[m][c, l1]).all():
                        g[m].append(lg(Q[m][c, l1, d]) - lg(Q[m][c, l0, d]))
                g["cases"].add(D["cases"][c])
                g["step"].add(f"{levels[l0].split('_')[0]}->{levels[l1].split('_')[0]}")
    rows = []
    for (f, d), g in agg.items():
        n = len(g["cases"])
        tm = float(np.median(g["truth"]))
        mm = {m: float(np.median(g[m])) if g[m] else np.nan for m in systems}
        gaps = [mm[m] - tm for m in llms]
        shared = all(x > DISAGREE for x in gaps) or all(x < -DISAGREE for x in gaps)
        rows.append({"finding": f, "diagnosis": names.get(d, d), "n_cases": n, "steps": ";".join(sorted(g["step"])),
                     "ddxplus_log_factor": tm, **{f"{m}_log_factor": mm[m] for m in systems},
                     "mean_gap_llms": float(np.mean(gaps)), "all_three_disagree_same_way": shared,
                     "score": float(abs(np.mean(gaps)) * np.sqrt(n)) if shared else 0.0})
    rows.sort(key=lambda r: -r["score"])
    with open(f"{a.out_dir}/findings_all.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    top = [r for r in rows if r["all_three_disagree_same_way"] and r["n_cases"] >= a.min_n]
    n_pairs = sum(1 for r in rows if r["n_cases"] >= a.min_n)
    Res["n_pairs"] = n_pairs
    Res["n_shared_disagreements"] = len(top)
    out += ["\n## 2. Where all three language models agree with each other and disagree with DDXPlus\n",
            f"{n_pairs} (finding, diagnosis) pairs occur in at least {a.min_n} cases; in {len(top)} of them all three "
            f"language models move the diagnosis's probability the same way, each differing from DDXPlus by more than a "
            f"factor of 2. Ranked by the size of the shared gap times the square root of the number of cases. "
            f"Factors are medians over cases: x5 means the probability is multiplied by 5, /5 divided by 5.\n",
            "| # | Finding | Diagnosis | Cases | DDXPlus | " + " | ".join(llms) + " | Jev |",
            "|---|---|---|---|---|" + "---|" * len(llms) + "---|"]
    for i, r in enumerate(top[:40], 1):
        cells = " | ".join(fx(r[f"{m}_log_factor"]) for m in llms)
        jv = fx(r["jev_log_factor"]) if "jev_log_factor" in r and np.isfinite(r["jev_log_factor"]) else ""
        out.append(f"| {i} | {r['finding']} | {r['diagnosis']} | {r['n_cases']} | {fx(r['ddxplus_log_factor'])} | "
                   f"{cells} | {jv} |")
    Res["top"] = top[:40]
    out += ["\nFor adjudication: for each row, which is closer to real clinical practice, DDXPlus or the models? "
            "The full list, including findings in fewer cases and pairs where the models disagree with each other, is "
            "in findings_all.csv."]
    open(f"{a.out_dir}/findings_{a.truth}.md", "w").write("\n".join(out) + "\n")
    json.dump(Res, open(f"{a.out_dir}/findings_{a.truth}.json", "w"), indent=1, default=list)
    print("\n".join(out))


if __name__ == "__main__":
    main()
