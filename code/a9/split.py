"""Exploratory: how much of each model's error is calibration and how much is knowledge? Version a9.
Uses analyze.py (code a2) and transfer.py (code t1) unchanged.

Everything is scored against the reference diagnosis (log loss, with the registered mixing q' = 0.99 q + 0.01/K).
For each model and level:
  model        log loss of the model's answers
  recalibrated log loss after the best cross-fitted temperature for that level: q proportional to q'^t, with t
               fitted on the other 4/5 of the cases (registered folds) to the reference diagnoses
  truth        log loss of the DDXPlus truth (DDXPlus only; the best achievable in DDXPlus's world)
  calibration part = model minus recalibrated: what honest restating of the model's own beliefs would gain
  knowledge part   = recalibrated minus truth: what is left, because the model knows less than the generator
Also, for the event "the top choice is correct", the Murphy split of the Brier score into reliability
(calibration error; 0 is perfect) and resolution (how well confidence separates right from wrong; higher is better).
For Semigran and Zandi there is no truth, so only the calibration part is reported.

  python split.py --ddx-cases cases_main.jsonl --ddx-results results_main.jsonl --conditions COND \
      [--set name cases.jsonl results.jsonl ...] --out-dir OUT [--boot 5000]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

import analyze as A
import transfer as TR

LLMS = ["fable", "astra", "argon"]
FOLDS = 5
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def ll_rows(q, y, K, t=1.0):
    z = t * np.log((1 - A.MIX) * q + A.MIX / K)
    z = z - z.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return -lp[np.arange(len(y)), y]


def fit_t(q, y, K):
    return minimize_scalar(lambda t: ll_rows(q, y, K, t).mean(), bounds=(0.05, 5.0), method="bounded").x


def murphy(conf, correct, bins=10):
    m = np.isfinite(conf) & np.isfinite(correct)
    conf, correct = conf[m], correct[m]
    b = np.minimum((conf * bins).astype(int), bins - 1)
    obar = correct.mean()
    rel = sum((b == i).mean() * (conf[b == i].mean() - correct[b == i].mean()) ** 2 for i in range(bins) if (b == i).any())
    res = sum((b == i).mean() * (correct[b == i].mean() - obar) ** 2 for i in range(bins) if (b == i).any())
    return float(rel), float(res), float(obar * (1 - obar))


def split(Q, Y, K, folds, P=None):
    """Q: (C, L, K). Returns per-level arrays (C, L) of model, recalibrated and truth log loss, and the fitted t."""
    C, L, _ = Q.shape
    mod, rec, tru = (np.full((C, L), np.nan) for _ in range(3))
    ts = np.full((FOLDS, L), np.nan)
    for l in range(L):
        ok = np.isfinite(Q[:, l]).all(-1)
        if P is not None:
            ok &= np.isfinite(P[:, l]).all(-1)
        for k in range(FOLDS):
            tr, te = ok & (folds != k), ok & (folds == k)
            if tr.sum() < 5 or not te.any():
                continue
            t = fit_t(Q[tr, l], Y[tr], K)
            ts[k, l] = t
            rec[te, l] = ll_rows(Q[te, l], Y[te], K, t)
        mod[ok, l] = ll_rows(Q[ok, l], Y[ok], K)
        if P is not None:
            tru[ok, l] = ll_rows(np.nan_to_num(P[ok, l]), Y[ok], K)
    return mod, rec, tru, ts


def bmean(v, W):
    m = np.isfinite(v)
    S, n = np.where(m, v, 0).sum(1), m.sum(1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return S.sum() / max(n.sum(), 1), (W @ S) / (W @ n)


def fmt(mu, bs):
    lo, hi = A.ci(bs)
    return f"{mu:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddx-cases", required=True)
    ap.add_argument("--ddx-results", required=True, nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--set", nargs="+", action="append", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    class X:
        pass
    x = X()
    x.cases, x.results, x.conditions, x.truth, x.net_truth, x.missing = (a.ddx_cases, a.ddx_results, a.conditions,
                                                                         "nb", None, "drop")
    D = A.load(x)
    C, L, K, Y, levels = D["C"], D["L"], D["K"], D["Y"], D["levels"]
    folds = np.random.default_rng(A.SEED).permutation(C) % FOLDS
    rng = np.random.default_rng(A.SEED + 41)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(a.boot)]).astype(float)
    systems = [m for m in ["jev"] + LLMS if (A.ARM_MAIN, 0, m) in D["Q"]]
    Q = {m: D["Q"][(A.ARM_MAIN, 0, m)] for m in systems}
    if all(m in Q for m in LLMS):
        Q["pool"] = np.mean([Q[m] for m in LLMS], 0)
        systems.append("pool")
    short = [l.split("_")[0] for l in levels]
    Res = {"ddxplus": {}}
    out = ["# Calibration versus knowledge (exploratory)\n",
           "Log loss against the reference diagnosis (nats). Calibration part = model minus cross-fitted recalibrated "
           "(what honestly restating its own beliefs would gain). Knowledge part = recalibrated minus DDXPlus truth "
           "(what remains because the model knows less than the generator). 95% case-bootstrap intervals. A negative "
           "calibration part means the cross-fitted recalibration did not help on held-out cases (counted as 0 in the "
           "share).\n",
           "## 1. DDXPlus, pooled over L1 to L8\n",
           "| System | Model log loss | Recalibrated | DDXPlus truth | Calibration part | Knowledge part | Share that is calibration |",
           "|---|---|---|---|---|---|---|"]
    parts = {}
    for m in systems:
        mod, rec, tru, ts = split(Q[m], Y, K, folds, D["P"])
        post = np.zeros((C, L), bool)
        post[:, 1:] = True
        okall = np.isfinite(mod) & np.isfinite(rec) & np.isfinite(tru)
        ok = okall & post
        f = lambda v: np.where(ok, v, np.nan)
        cal, kno = f(mod - rec), f(rec - tru)
        cal_all, kno_all = np.where(okall, mod - rec, np.nan), np.where(okall, rec - tru, np.nan)
        r = {k: bmean(v, W) for k, v in (("model", f(mod)), ("recal", f(rec)), ("truth", f(tru)), ("cal", cal), ("kno", kno))}
        # a negative calibration part means recalibration did not help out of sample: counted as 0
        share = max(r["cal"][0], 0) / max(max(r["cal"][0], 0) + r["kno"][0], 1e-12)
        with np.errstate(invalid="ignore", divide="ignore"):
            cb = np.maximum(r["cal"][1], 0)
            sh_b = cb / (cb + r["kno"][1])
        Res["ddxplus"][m] = {k: {"mean": float(v[0]), "ci": A.ci(v[1])} for k, v in r.items()}
        Res["ddxplus"][m]["share_calibration"] = {"mean": float(share), "ci": A.ci(sh_b)}
        Res["ddxplus"][m]["temperature_by_level"] = np.nanmean(ts, 0).tolist()
        out.append(f"| {m} | {fmt(*r['model'])} | {fmt(*r['recal'])} | {fmt(*r['truth'])} | {fmt(*r['cal'])} | "
                   f"{fmt(*r['kno'])} | {share:.0%} [{A.ci(sh_b)[0]:.0%}, {A.ci(sh_b)[1]:.0%}] |")
        with np.errstate(invalid="ignore"):
            import warnings
            warnings.simplefilter("ignore", RuntimeWarning)
            parts[m] = (np.nanmean(cal_all, 0), np.nanmean(kno_all, 0), np.nanmean(ts, 0))

    out += ["\n## 2. DDXPlus by level: calibration part / knowledge part (fitted temperature)\n",
            "A temperature above 1 means the best restatement sharpens the model (it was underconfident); below 1, "
            "softens it (overconfident).\n",
            "| Level | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for l in range(L):
        out.append(f"| {short[l]} | " + " | ".join(
            f"{parts[m][0][l]:.2f} / {parts[m][1][l]:.2f} (t {parts[m][2][l]:.2f})" for m in systems) + " |")

    out += ["\n## 3. Top choice: Murphy split of the Brier score (DDXPlus, by level)\n",
            "Reliability is calibration error (0 = perfect). Resolution is how well confidence separates right from "
            "wrong answers (higher = better; the truth's resolution is the ceiling). Uncertainty = acc x (1 - acc).\n",
            "| Level | " + " | ".join(f"{m} rel / res" for m in systems + ["truth"]) + " |",
            "|---|" + "---|" * (len(systems) + 1)]
    Res["murphy"] = {}
    for l in range(L):
        cells = []
        for m in systems + ["truth"]:
            q = D["P"] if m == "truth" else Q[m]
            M = TR.measures(np.where(np.isfinite(q), q, np.nan), Y, K)
            rel, res, unc = murphy(M["conf"][:, l], M["top1"][:, l])
            Res["murphy"].setdefault(m, {})[levels[l]] = [rel, res, unc]
            cells.append(f"{rel:.3f} / {res:.3f}")
        out.append(f"| {short[l]} | " + " | ".join(cells) + " |")

    # ---- transfer sets: calibration part only
    for spec in a.set:
        name, cases, results = spec[0], spec[1], spec[2:]
        S = TR.load_set(cases, results)
        Cs = len(S["cases"])
        fs = np.random.default_rng(A.SEED + Cs).permutation(Cs) % FOLDS
        rs = np.random.default_rng(A.SEED + 42 + Cs)
        Ws = np.stack([np.bincount(rs.integers(0, Cs, Cs), minlength=Cs) for _ in range(a.boot)]).astype(float)
        out += [f"\n## 4. {name}: calibration part by level (no truth here, so no knowledge part)\n",
                "| Level | " + " | ".join(f"{m} model / recalibrated (t)" for m in LLMS if m in S["Q"]) + " |",
                "|---|" + "---|" * len([m for m in LLMS if m in S["Q"]])]
        Res[name] = {}
        per = {m: split(S["Q"][m], S["Y"], S["K"], fs) for m in LLMS if m in S["Q"]}
        for l, lv in enumerate(S["levels"]):
            cells = []
            for m, (mod, rec, _, ts) in per.items():
                cells.append(f"{np.nanmean(mod[:, l]):.2f} / {np.nanmean(rec[:, l]):.2f} (t {np.nanmean(ts[:, l]):.2f})")
                Res[name].setdefault(m, {})[lv] = [float(np.nanmean(mod[:, l])), float(np.nanmean(rec[:, l])),
                                                   float(np.nanmean(ts[:, l]))]
            out.append(f"| {lv} | " + " | ".join(cells) + " |")

    # ---- figure: stacked calibration and knowledge parts by level, one panel per system
    show = [m for m in systems if m != "jev"]
    fig, axes = plt.subplots(1, len(show), figsize=(3.3 * len(show), 3.4), sharey=True, facecolor=SURF)
    x = np.arange(1, L)
    for ax, m in zip(np.atleast_1d(axes), show):
        ax.set_facecolor(SURF)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=INK2, length=0, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        cal, kno, _ = parts[m]
        ax.bar(x, kno[1:], color=ORANGE, width=0.7, label="knowledge (knows less than the generator)")
        ax.bar(x, np.maximum(cal[1:], 0), bottom=kno[1:], color=BLUE, width=0.7,
               edgecolor=SURF, linewidth=1.5, label="calibration (fixable by restating honestly)")
        ax.set_xticks(x, short[1:])
        ax.set_title(m.capitalize(), fontsize=10, color=INK, loc="left")
    np.atleast_1d(axes)[0].set_ylabel("extra log loss over the DDXPlus truth (nats)", fontsize=8, color=INK2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Where the models' error comes from, scored against the reference diagnosis (DDXPlus)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{a.out_dir}/fig_calibration_vs_knowledge.png", dpi=160, facecolor=SURF)
    plt.close(fig)

    open(f"{a.out_dir}/split.md", "w").write("\n".join(out) + "\n")
    json.dump(Res, open(f"{a.out_dir}/split.json", "w"), indent=1, default=float)
    print("\n".join(out))


if __name__ == "__main__":
    main()
