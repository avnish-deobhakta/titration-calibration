"""Exploratory (not pre-registered): can the governing relation be inverted to correct the models?
Version a3. Uses the registered loaders and conventions from analyze.py (code a2) unchanged.

If a model reports q proportional to q0^alpha exp(beta e), with e = log p minus log pi, then the
evidence it absorbed can be recovered as (log q minus alpha log q0) / beta, and the truth rebuilt as
pi exp(that). Because beta is about 0.25, this amplifies the model's own update about fourfold.
Every correction below is cross-fitted: its parameters are learned on 4/5 of the cases and applied
to the held-out fifth, so no case is ever corrected with parameters it helped fit.

Corrections (each per model unless stated):
  T     one call:  softmax(t log q)                       temperature on the final answer only
  M     two calls: softmax(a log q0 + b log q)            the model's L0 answer plus its final answer
  MB    as M, plus c log pi                               adds the population base rates
  INV   log pi + (log q minus alpha log q0) / beta        F2 fitted to the model, then inverted (no free fit to p)
  ML    as M, but fitted to the true diagnosis label      never sees the naive Bayes truth
  POOL  three language models together: each model's log q and log q0, plus log pi

Logs of model outputs use q' = 0.99 q + 0.01/K as registered; every output is scored after the same
mixing, so corrected and raw answers are compared on equal terms.

  python correct.py --cases C --results R1 [R2 ...] --conditions COND --out-dir OUT \
      [--truth nb|net] [--net-truth NET] [--boot 10000] [--refit 500]
"""
import argparse
import json
import os

import numpy as np

import analyze as A

FOLDS = 5
SINGLE = ["T", "M", "MB", "INV", "ML"]


def lmix(q, K):
    return np.log(A.mixq(q, K))


def softmax(z):
    return np.exp(z - A.lse(z))


def onehot(y, K):
    o = np.zeros((len(y), K))
    o[np.arange(len(y)), y] = 1.0
    return o


class Rows:
    """Flattened case-levels that are usable for one model (or for the pool)."""

    def __init__(self, D, Qs, e_all, cases_ok=None):
        K, P = D["K"], D["P"]
        ok = np.isfinite(P).all(-1)
        for q in Qs:
            ok &= np.isfinite(q).all(-1) & np.isfinite(q[:, :1]).all(-1)
        if cases_ok is not None:
            ok &= cases_ok[:, None]
        self.c, self.l = np.nonzero(ok)
        self.p = P[self.c, self.l]
        self.y = D["Y"][self.c]
        self.lpi = np.log(D["PI"][self.c])
        self.E = e_all[self.c, self.l]
        self.q = [q[self.c, self.l] for q in Qs]
        self.lq = [lmix(q, K) for q in self.q]
        self.lq0 = [lmix(q[self.c, 0], K) for q in Qs]
        self.K = K

    def features(self, method):
        if method == "T":
            return np.stack([self.lq[0]])
        if method in ("M", "ML"):
            return np.stack([self.lq0[0], self.lq[0]])
        if method == "MB":
            return np.stack([self.lq0[0], self.lq[0], self.lpi])
        if method == "POOL":
            return np.stack(self.lq + self.lq0 + [self.lpi])
        raise ValueError(method)


def fit(R, method, idx, w=None, theta0=None):
    """Fit a correction on the rows idx; returns its parameters."""
    if method == "INV":
        X = np.stack([R.lq0[0][idx], R.E[idx]])
        th, _ = A.fit_softmax(X, R.q[0][idx], w=w, theta0=theta0)
        return th  # (alpha, beta) of F2
    X = R.features(method)[:, idx]
    target = onehot(R.y[idx], R.K) if method == "ML" else R.p[idx]
    th, _ = A.fit_softmax(X, target, w=w, theta0=theta0)
    return th


def predict(R, method, th, idx):
    if method == "INV":
        alpha, beta = th
        z = R.lpi[idx] + (R.lq[0][idx] - alpha * R.lq0[0][idx]) / beta
        return softmax(z)
    return softmax(np.einsum("j,jnk->nk", th, R.features(method)[:, idx]))


def score(R, f, idx):
    fm = A.mixq(f, R.K)
    kl = A.kl_rows(R.p[idx], fm)
    ll = -np.log(fm[np.arange(len(idx)), R.y[idx]])
    top = (f.argmax(-1) == R.y[idx]).astype(float)
    return kl, ll, top


def crossfit(R, method, folds):
    n = len(R.c)
    out = {k: np.full(n, np.nan) for k in ("kl", "ll", "top")}
    ths = []
    for k in range(FOLDS):
        te = np.nonzero(folds[R.c] == k)[0]
        tr = np.nonzero(folds[R.c] != k)[0]
        th = fit(R, method, tr)
        ths.append(th)
        kl, ll, top = score(R, predict(R, method, th, te), te)
        out["kl"][te], out["ll"][te], out["top"][te] = kl, ll, top
    return out, np.array(ths)


def raw_scores(R):
    idx = np.arange(len(R.c))
    return dict(zip(("kl", "ll", "top"), score(R, R.q[0], idx)))


def boot_mean(v, c, W):
    """Case-bootstrap means of v (per row, case index c) for weight matrix W (B, C)."""
    C = W.shape[1]
    S = np.bincount(c, weights=v, minlength=C)
    n = np.bincount(c, minlength=C).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):  # a resample can miss a small subset; such draws are dropped
        return (W @ S) / (W @ n)


def fmt_ci(x0, s):
    lo, hi = A.ci(s)
    return f"{x0:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True, nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--truth", default="nb", choices=["nb", "net"])
    ap.add_argument("--net-truth", default=None)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--refit", type=int, default=500)
    a = ap.parse_args()
    a.missing = "drop"
    os.makedirs(a.out_dir, exist_ok=True)
    D = A.load(a)
    K, C, L, levels, P, PI = D["K"], D["C"], D["L"], D["levels"], D["P"], D["PI"]
    rng = np.random.default_rng(A.SEED + 7)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(a.boot)]).astype(float)
    folds = np.random.default_rng(A.SEED).permutation(C) % FOLDS  # the same case folds as the registered analysis
    e_all = np.log(np.maximum(np.nan_to_num(P), 5e-9)) - np.log(PI)[:, None, :]
    systems = [m for m in ["jev"] + A.LLMS if (A.ARM_MAIN, 0, m) in D["Q"]]
    llms = [m for m in A.LLMS if m in systems]
    Qm = {m: D["Q"][(A.ARM_MAIN, 0, m)] for m in systems}
    Res = {"settings": {"truth": a.truth, "boot": a.boot, "refit": a.refit, "n_cases": C}, "single": {}}
    L_ = [f"# Correction test (exploratory; truth: {a.truth})\n",
          f"{C} cases, {L} levels. Every corrected answer is cross-fitted over {FOLDS} folds of cases (the registered folds). "
          f"Intervals are 95% case-bootstrap ({a.boot:,} resamples) of the paired difference, corrected minus raw, "
          "over all case-levels; negative is better. KL is from the truth (nats); log loss is on the true diagnosis "
          "and does not depend on the truth model. At L0 the base rates are the truth, so MB, INV and POOL are nearly exact "
          "there by construction; the L1 to L8 column removes that advantage.\n",
          "Corrections: T, temperature on the final answer (one call). M, the model's demographics-only answer plus its final "
          "answer (two calls). MB, M plus population base rates. INV, the governing relation fitted to the model and inverted. "
          "ML, as M but fitted to diagnosis labels only. POOL, all three language models with their demographics-only answers "
          "and the base rates.\n"]

    # ---- 1. single-model corrections over all levels
    L_ += ["## 1. Single-model corrections, all levels\n",
           "| Model | Raw KL | Method | Corrected KL | KL change [95%] | KL change, L1 to L8 [95%] | Log loss change [95%] | Top-1 change [95%] |",
           "|---|---|---|---|---|---|---|---|"]
    preds = {}
    for m in systems:
        R = Rows(D, [Qm[m]], e_all)
        raw = raw_scores(R)
        res = {"raw": {k: float(np.mean(v)) for k, v in raw.items()}, "n_rows": int(len(R.c))}
        preds[(m, "raw")] = (R, raw)
        for meth in SINGLE:
            cv, ths = crossfit(R, meth, folds)
            preds[(m, meth)] = (R, cv)
            d = {}
            for k in ("kl", "ll", "top"):
                diff = cv[k] - raw[k]
                d[k] = {"mean": float(diff.mean()), "ci": A.ci(boot_mean(diff, R.c, W)),
                        "p_not_better": A.pval(boot_mean(diff, R.c, W), (lambda s: s <= 0) if k == "top" else (lambda s: s >= 0))}
            post = R.l > 0  # L0 excluded: there, any method given pi can return the truth almost exactly
            dpost = (cv["kl"] - raw["kl"])[post]
            spost = boot_mean(dpost, R.c[post], W)
            d["kl_L1_L8"] = {"mean": float(dpost.mean()), "ci": A.ci(spost), "p_not_better": A.pval(spost, lambda s: s >= 0)}
            res[meth] = {"kl": float(cv["kl"].mean()), "diff": d, "fold_params": ths.tolist()}
            sk = lambda k: fmt_ci(d[k]["mean"], boot_mean(cv[k] - raw[k], R.c, W))
            L_.append(f"| {m} | {raw['kl'].mean():.3f} | {meth} | {cv['kl'].mean():.3f} | {sk('kl')} | "
                      f"{fmt_ci(dpost.mean(), spost)} | {sk('ll')} | {sk('top')} |")
        Res["single"][m] = res

    # ---- 2. fitted parameters on all cases, with bootstrap refits
    L_ += ["\n## 2. Fitted parameters (all cases; 95% interval from case-bootstrap refits)\n",
           "For M, b is the exponent on the final answer and a on the demographics-only answer. For INV, 1/beta is the "
           "implied amplification of the model's evidence.\n",
           "| Model | T: t | M: a | M: b [95%] | MB: a, b, c | INV: alpha, beta, 1/beta [95%] | ML: a, b |",
           "|---|---|---|---|---|---|---|"]
    brng = np.random.default_rng(A.SEED + 8)
    for m in systems:
        R = Rows(D, [Qm[m]], e_all)
        allr = np.arange(len(R.c))
        th = {meth: fit(R, meth, allr) for meth in SINGLE}
        bs_b, bs_inv = [], []
        for _ in range(a.refit):
            wc = np.bincount(brng.integers(0, C, C), minlength=C).astype(float)[R.c]
            bs_b.append(fit(R, "M", allr, w=wc, theta0=th["M"])[1])
            bs_inv.append(1.0 / fit(R, "INV", allr, w=wc, theta0=th["INV"])[1])
        Res["single"][m]["params"] = {k: v.tolist() for k, v in th.items()}
        Res["single"][m]["params_ci"] = {"M_b": A.ci(bs_b), "INV_inv_beta": A.ci(bs_inv)}
        lo, hi = A.ci(bs_b)
        lo2, hi2 = A.ci(bs_inv)
        L_.append(f"| {m} | {th['T'][0]:.2f} | {th['M'][0]:.2f} | {th['M'][1]:.2f} [{lo:.2f}, {hi:.2f}] "
                  f"| {th['MB'][0]:.2f}, {th['MB'][1]:.2f}, {th['MB'][2]:.2f} "
                  f"| {th['INV'][0]:.2f}, {th['INV'][1]:.3f}, {1 / th['INV'][1]:.2f} [{lo2:.2f}, {hi2:.2f}] "
                  f"| {th['ML'][0]:.2f}, {th['ML'][1]:.2f} |")

    # ---- 3. by level
    L_ += ["\n## 3. Mean KL by level: raw / M / INV\n",
           "| Level | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    Res["by_level"] = {}
    for li, lv in enumerate(levels):
        cells = []
        for m in systems:
            R, raw = preds[(m, "raw")]
            sel = R.l == li
            vals = [raw["kl"][sel].mean()] + [preds[(m, meth)][1]["kl"][sel].mean() for meth in ("M", "INV")]
            Res["by_level"].setdefault(m, {})[lv] = vals
            cells.append(" / ".join(f"{v:.3f}" for v in vals))
        L_.append(f"| {lv} | " + " | ".join(cells) + " |")

    # ---- 4. pool of the three language models, corrected jointly
    Res["pool"] = {}
    if len(llms) == 3:
        R = Rows(D, [Qm[m] for m in llms], e_all)
        cv, ths = crossfit(R, "POOL", folds)
        L_ += ["\n## 4. Joint correction of the three language models (POOL)\n",
               "Compared, on the same case-levels, with each model's own M correction and with the equal-weight linear pool.\n",
               "| Comparison | KL (POOL) | KL (other) | POOL minus other [95%] |", "|---|---|---|---|"]
        eq = A.mixq(np.mean(R.q, 0), K)
        others = {"equal-weight pool (raw)": A.kl_rows(R.p, eq)}
        for j, m in enumerate(llms):
            Rm = Rows(D, [Qm[m]], e_all, cases_ok=None)
            key = dict(zip(zip(Rm.c, Rm.l), preds[(m, "M")][1]["kl"]))
            others[f"{m} M"] = np.array([key[(c, l)] for c, l in zip(R.c, R.l)])
        for name, v in others.items():
            diff = cv["kl"] - v
            s = boot_mean(diff, R.c, W)
            Res["pool"][name] = {"pool_kl": float(cv["kl"].mean()), "other_kl": float(v.mean()),
                                 "diff": float(diff.mean()), "ci": A.ci(s)}
            L_.append(f"| POOL vs {name} | {cv['kl'].mean():.3f} | {v.mean():.3f} | {fmt_ci(diff.mean(), s)} |")
        thp = fit(R, "POOL", np.arange(len(R.c)))
        names = [f"log q {m}" for m in llms] + [f"log q0 {m}" for m in llms] + ["log pi"]
        Res["pool"]["params"] = dict(zip(names, thp.tolist()))
        L_.append("\nPOOL weights on all cases: " + "; ".join(f"{n} {v:.2f}" for n, v in zip(names, thp)))

    # ---- 5. transfer to the other arms
    L_ += ["\n## 5. Transfer: corrections learned on main-arm outputs of the other cases, applied to each arm\n",
           "The arm's own demographics-only answer is used as q0. Raw and corrected are on the arm's outputs; "
           "the last column is the main arm on the same cases (raw / cross-fitted M) for reference.\n",
           "| Arm | Model | Cases | Raw KL | M KL | INV KL | M minus raw [95%] | INV minus raw [95%] | Main arm, same cases |",
           "|---|---|---|---|---|---|---|---|---|"]
    Res["transfer"] = {}
    for arm in (A.ARM_HIGH, A.ARM_BR):
        for m in llms:
            if (arm, 0, m) not in D["Q"]:
                continue
            Qa = D["Q"][(arm, 0, m)]
            has = np.isfinite(Qa).all(-1).any(1)
            Rtr = Rows(D, [Qm[m]], e_all, cases_ok=~has)
            Rte = Rows(D, [Qa], e_all, cases_ok=has)
            raw = raw_scores(Rte)
            out = {}
            for meth in ("M", "INV"):
                th = fit(Rtr, meth, np.arange(len(Rtr.c)))
                kl, _, _ = score(Rte, predict(Rte, meth, th, np.arange(len(Rte.c))), np.arange(len(Rte.c)))
                diff = kl - raw["kl"]
                out[meth] = (kl, diff, boot_mean(diff, Rte.c, W))
            Rm, cvm = preds[(m, "M")]
            rawm = preds[(m, "raw")][1]["kl"]
            sel = has[Rm.c]
            Res["transfer"][f"{arm}|{m}"] = {"cases": int(has.sum()), "raw": float(raw["kl"].mean()),
                                             **{k: {"kl": float(v[0].mean()), "diff": float(v[1].mean()), "ci": A.ci(v[2])}
                                                for k, v in out.items()},
                                             "main_raw": float(rawm[sel].mean()), "main_M": float(cvm["kl"][sel].mean())}
            L_.append(f"| {arm} | {m} | {has.sum()} | {raw['kl'].mean():.3f} | {out['M'][0].mean():.3f} | "
                      f"{out['INV'][0].mean():.3f} | {fmt_ci(out['M'][1].mean(), out['M'][2])} | "
                      f"{fmt_ci(out['INV'][1].mean(), out['INV'][2])} | {rawm[sel].mean():.3f} / {cvm['kl'][sel].mean():.3f} |")

    base = f"{a.out_dir}/correction_{a.truth}"
    open(base + ".md", "w").write("\n".join(L_) + "\n")
    json.dump(Res, open(base + ".json", "w"), indent=1)
    print("\n".join(L_))


if __name__ == "__main__":
    main()
