"""Transfer test analysis (exploratory, added after seeing the data). Version t1.

Physician-written datasets have a reference diagnosis per case but no probability truth, so every measure here
is scored against the reference diagnosis (a proper scoring of the stated probabilities):
  top-1        the top option is the reference diagnosis
  p(correct)   probability on the reference diagnosis
  log loss     -log p(correct), after the registered mixing q' = 0.99 q + 0.01/K
  confidence   probability on the top option
  over-conf.   mean confidence minus top-1 accuracy (positive = overconfident, negative = underconfident)
  ECE          expected calibration error of the top option, 10 equal-width bins
For comparison the same measures are computed on the DDXPlus main arm against DDXPlus's reference labels, for
the models and for the DDXPlus truth itself. The question: are the models underconfident only on DDXPlus (where
the truth is near certain), or on physician-written cases too?

Also: agreement of the three language models (all name the same top option) and accuracy when they agree versus
the best single model when they disagree; and the equal-weight average of the three ("pool").

  python transfer.py --set semigran cases_semigran.jsonl results_semigran.jsonl \
      --set zandi cases_zandi.jsonl results_zandi.jsonl \
      [--ddx-cases cases_main.jsonl --ddx-results results_main.jsonl --conditions release_conditions.json] \
      --out-dir OUT [--boot 5000]
"""
import argparse
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LLMS = ["fable", "astra", "argon"]
SYSTEMS = ["jev"] + LLMS
MIX = 0.01
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"fable": "#2a78d6", "astra": "#eb6834", "argon": "#1baf7a", "pool": "#6250d6"}


def latest_ok(paths):
    best = {}
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r.get("rep", 0) != 0 or r.get("stated_base_rates"):
                continue
            k = (r["model"], r["prompt_id"])
            if r.get("ok") or k not in best:
                best[k] = r
    return {k: np.array(v["probs"], float) for k, v in best.items() if v.get("ok")}


def load_set(cases, results):
    meta = json.load(open(cases + ".meta.json"))
    rows = [json.loads(l) for l in open(cases)]
    keys = meta["keys"]
    K = len(keys)
    levels = list(dict.fromkeys(r["level"] for r in rows))
    cids = list(dict.fromkeys(r["case_id"] for r in rows))
    ci, li = {c: i for i, c in enumerate(cids)}, {l: i for i, l in enumerate(levels)}
    Y = np.zeros(len(cids), int)
    PID = np.empty((len(cids), len(levels)), object)
    for r in rows:
        Y[ci[r["case_id"]]] = keys.index(r["true_dx"])
        PID[ci[r["case_id"]], li[r["level"]]] = r["prompt_id"]
    res = latest_ok(results)
    Q = {}
    for m in {m for m, _ in res}:
        arr = np.full((len(cids), len(levels), K), np.nan)
        for c in range(len(cids)):
            for l in range(len(levels)):
                v = res.get((m, PID[c, l]))
                if v is not None and np.isfinite(v).all() and v.sum() > 0:
                    arr[c, l] = v / v.sum()
        Q[m] = arr
    return {"keys": keys, "levels": levels, "cases": cids, "Y": Y, "Q": Q, "K": K}


def measures(q, Y, K):
    """q: (C, L, K) with NaN rows. Returns dict of (C, L) arrays."""
    ok = np.isfinite(q).all(-1)
    qs = np.where(ok[..., None], q, 1.0 / K)
    qm = (1 - MIX) * qs + MIX / K
    idx = np.broadcast_to(Y[:, None, None], qs.shape[:2] + (1,))
    pt = np.take_along_axis(qs, idx, -1)[..., 0]
    out = {"top1": (qs.argmax(-1) == Y[:, None]).astype(float), "p_correct": pt,
           "logloss": -np.log(np.take_along_axis(qm, idx, -1)[..., 0]), "conf": qs.max(-1),
           "brier": ((qs - np.eye(K)[Y][:, None, :]) ** 2).sum(-1)}
    return {k: np.where(ok, v, np.nan) for k, v in out.items()}


def ece(conf, correct, bins=10):
    m = np.isfinite(conf) & np.isfinite(correct)
    conf, correct = conf[m], correct[m]
    if not len(conf):
        return np.nan
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(conf[b == i].mean() - correct[b == i].mean()) for i in range(bins) if (b == i).any()))


def boot(v, W):
    m = np.isfinite(v)
    S, n = np.where(m, v, 0), m.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ S) / (W @ n)


def ci(s):
    s = s[np.isfinite(s)]
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) if len(s) else (np.nan, np.nan)


def table(name, S, W, out, R):
    C = len(S["cases"])
    systems = [m for m in SYSTEMS if m in S["Q"]]
    llms = [m for m in LLMS if m in S["Q"]]
    Q = dict(S["Q"])
    if len(llms) == 3:
        Q["pool"] = np.mean([S["Q"][m] for m in llms], 0)
        systems = systems + ["pool"]
    out += [f"\n## {name}: {C} cases, {S['K']} options\n",
            "Means with 95% case-bootstrap intervals. Over-conf. = mean confidence minus top-1 accuracy "
            "(negative = underconfident). Pool = equal-weight average of the three language models.\n",
            "| Level | System | n | Top-1 [95%] | p(correct) [95%] | Log loss [95%] | Confidence | Over-conf. [95%] | ECE |",
            "|---|---|---|---|---|---|---|---|---|"]
    R[name] = {}
    rng = np.random.default_rng(20261102 + C)
    Wc = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(W)]).astype(float)
    for li, lv in enumerate(S["levels"]):
        for m in systems:
            M = measures(Q[m], S["Y"], S["K"])
            col = {k: v[:, li] for k, v in M.items()}
            n = int(np.isfinite(col["top1"]).sum())
            if not n:
                continue
            oc = col["conf"] - col["top1"]
            res = {k: (float(np.nanmean(v)), ci(boot(v, Wc))) for k, v in
                   (("top1", col["top1"]), ("p_correct", col["p_correct"]), ("logloss", col["logloss"]), ("overconf", oc))}
            res["conf"] = float(np.nanmean(col["conf"]))
            res["ece"] = ece(col["conf"], col["top1"])
            res["n"] = n
            R[name].setdefault(lv, {})[m] = res
            f = lambda k, d=2: f"{res[k][0]:.{d}f} [{res[k][1][0]:.{d}f}, {res[k][1][1]:.{d}f}]"
            out.append(f"| {lv} | {m} | {n} | {f('top1')} | {f('p_correct')} | {f('logloss')} | {res['conf']:.2f} | "
                       f"{f('overconf')} | {res['ece']:.2f} |")
    if len(llms) == 3:
        out += [f"\n### {name}: when the three language models agree\n",
                "| Level | All three name the same top option | Top-1 of the shared answer | "
                "Top-1 of the best single model when they disagree |", "|---|---|---|---|"]
        best = max(llms, key=lambda m: np.nanmean(measures(S["Q"][m], S["Y"], S["K"])["top1"]))
        for li, lv in enumerate(S["levels"]):
            tops = [np.where(np.isfinite(S["Q"][m][:, li]).all(-1), np.nan_to_num(S["Q"][m][:, li]).argmax(-1), -1)
                    for m in llms]
            ok = np.all([t >= 0 for t in tops], 0)
            agree = ok & (tops[0] == tops[1]) & (tops[1] == tops[2])
            dis = ok & ~agree
            bt = tops[llms.index(best)]
            a1 = (tops[0][agree] == S["Y"][agree]).mean() if agree.any() else np.nan
            a2 = (bt[dis] == S["Y"][dis]).mean() if dis.any() else np.nan
            R[name].setdefault(lv, {})["agreement"] = {"rate": float(agree.sum() / max(ok.sum(), 1)),
                                                       "acc_agree": float(a1), "acc_best_disagree": float(a2),
                                                       "best": best, "n_agree": int(agree.sum()), "n_dis": int(dis.sum())}
            out.append(f"| {lv} | {agree.sum()}/{ok.sum()} ({agree.sum() / max(ok.sum(), 1):.0%}) | "
                       f"{a1:.0%} (n={agree.sum()}) | {a2:.0%} ({best}, n={dis.sum()}) |")
    return Q


def reliability(ax, conf, correct, color, label, bins=5):
    m = np.isfinite(conf) & np.isfinite(correct)
    conf, correct = conf[m], correct[m]
    edges = np.linspace(0, 1, bins + 1)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    xs, ys, ns = [], [], []
    for i in range(bins):
        if (b == i).sum() >= 3:
            xs.append(conf[b == i].mean()); ys.append(correct[b == i].mean()); ns.append((b == i).sum())
    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURF, markeredgewidth=1.5,
            label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", action="append", required=True,
                    help="name cases.jsonl results.jsonl [more results ...]")
    ap.add_argument("--ddx-cases", default=None)
    ap.add_argument("--ddx-results", nargs="+", default=None)
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    W = a.boot  # number of case-bootstrap resamples per table
    out = ["# Transfer test: calibration against the reference diagnosis (exploratory)\n"]
    R, panels = {}, []
    for spec in a.set:
        name, cases, results = spec[0], spec[1], spec[2:]
        S = load_set(cases, results)
        Q = table(name, S, W, out, R)
        lv_hi = S["levels"][-2:]
        panels.append((name, S, Q, [S["levels"].index(l) for l in lv_hi], lv_hi))

    if a.ddx_cases and a.ddx_results:
        import analyze as A

        class Args:
            pass
        x = Args()
        x.cases, x.results, x.conditions, x.truth, x.net_truth, x.missing = (a.ddx_cases, a.ddx_results, a.conditions,
                                                                             "nb", None, "drop")
        D = A.load(x)
        S = {"keys": D["keys"], "levels": D["levels"], "cases": D["cases"], "Y": D["Y"], "K": D["K"],
             "Q": {m: D["Q"][(A.ARM_MAIN, 0, m)] for m in SYSTEMS if (A.ARM_MAIN, 0, m) in D["Q"]}}
        S["Q"]["ddxplus_truth"] = D["P"]
        Q = table("DDXPlus (main arm, scored against DDXPlus's reference labels)",
                  {**S, "Q": {k: v for k, v in S["Q"].items()}}, W, out, R)
        # the truth row: same measures
        M = measures(D["P"], D["Y"], D["K"])
        out += ["\nDDXPlus truth itself, against its own labels (by construction it should be calibrated):\n",
                "| Level | Top-1 | Confidence | Over-conf. | ECE |", "|---|---|---|---|---|"]
        for li, lv in enumerate(D["levels"]):
            t, c = M["top1"][:, li], M["conf"][:, li]
            out.append(f"| {lv} | {np.nanmean(t):.2f} | {np.nanmean(c):.2f} | {np.nanmean(c - t):+.2f} | {ece(c, t):.2f} |")
        lv_hi = D["levels"][-4:]
        panels.insert(0, ("DDXPlus", S, {**S["Q"], "pool": np.mean([S["Q"][m] for m in LLMS], 0)},
                          [D["levels"].index(l) for l in lv_hi], lv_hi))

    # ---- reliability figure
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), sharey=True, facecolor=SURF)
    for ax, (name, S, Q, lis, lvs) in zip(np.atleast_1d(axes), panels):
        ax.set_facecolor(SURF)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=INK2, length=0, labelsize=8)
        ax.grid(color=GRID, linewidth=0.8)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        for m in LLMS + ["pool"]:
            if m not in Q:
                continue
            M = measures(Q[m], S["Y"], S["K"])
            reliability(ax, M["conf"][:, lis].ravel(), M["top1"][:, lis].ravel(), COL[m], m.capitalize())
        ax.set_title(f"{name}\n({', '.join(l.split('_')[0] for l in lvs)})", fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("stated confidence in top choice", fontsize=8, color=INK2)
    np.atleast_1d(axes)[0].set_ylabel("share correct", fontsize=8, color=INK2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Reliability at the highest information levels (dashed = perfect calibration; below = overconfident, "
                 "above = underconfident)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{a.out_dir}/fig_reliability.png", dpi=160, facecolor=SURF)
    plt.close(fig)

    open(f"{a.out_dir}/transfer.md", "w").write("\n".join(out) + "\n")
    json.dump(R, open(f"{a.out_dir}/transfer.json", "w"), indent=1, default=float)
    print("\n".join(out))


if __name__ == "__main__":
    main()
