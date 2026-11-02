"""Pre-registered analysis (OSF xb7rf; code tag analysis-v1). Version a2.

a2 change from a1: the evidence term e = log p minus log pi uses log p exactly, as registered.
a1 floored p at 1e-6, which shrank strong evidence at high information and biased beta upward.
The naive Bayes and network truths are strictly positive but are stored to 8 decimals, so values
below 5e-9 are stored as 0; they are floored at that storage precision, 5e-9, and no higher. The
exact-count truth (exploratory) can contain true zeros and is floored at half a count, 0.5 / support.

  python analyze.py --cases cases.jsonl --results results.jsonl [more.jsonl ...] \
      --conditions release_conditions.json --out-dir OUT \
      [--truth nb|net|exact] [--net-truth cases.jsonl.net.jsonl] [--missing drop|fill] [--boot 10000]

Sections, as registered:
  1  description: every index per system and level, case-bootstrap 95% intervals
  2  governing relation: forms F1, F2, F3 per language model; 5-fold cross-validated KL; H1 on F2's beta
  3  H2 overconfidence slope and low/high contrast
  4  H3 ratio of mean KL at L8 to L1
  5  H4 pools (linear, logarithmic; equal and cross-fitted weights), the projection onto the
     model span plus prior and uniform (oracle, unreachable error, weighting error), the
     shuffled-span baseline and the self-ensemble control
  6  H5 high versus medium effort
  7  stated base rates: change in F2's alpha and beta
  +  Holm correction across H1 to H5; failure and runaway rates

Conventions fixed in the registration: q' = 0.99 q + 0.01/K before any logarithm;
KL(p || q') in nats; entropy in bits; the case is the resampling unit.
Bootstrap p-values are one-sided, (count + 1) / (B + 1); a hypothesis that must hold
for every model (or every level) takes the largest component p-value.
"""
import argparse
import collections
import json
import os
import re

import numpy as np
from scipy.optimize import minimize

LLMS = ["fable", "astra", "argon"]
ARM_MAIN, ARM_HIGH, ARM_BR = "main", "effort_high", "base_rates"
MIX = 0.01
SEED = 20261101
FIT_BOOT = 2000  # bootstrap refits for parameters of fitted forms (each is an optimization)


# ----------------------------------------------------------------- helpers
def mixq(q, K):
    return (1 - MIX) * q + MIX / K


def kl_rows(p, q):
    """KL(p || q) per row; q must be positive where p is."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * (np.log(np.where(p > 0, p, 1)) - np.log(np.where(p > 0, q, 1))), 0.0)
    return t.sum(-1)


def ent_bits(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0).sum(-1)


def lse(x):
    m = x.max(-1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def boot_idx(n, B, rng):
    return rng.integers(0, n, size=(B, n))


def ci(samples):
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))] if len(s) else [None, None]


def pval(samples, bad):
    """One-sided bootstrap p-value: share of resamples on the wrong side (bad(s) True)."""
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    return float((bad(s).sum() + 1) / (len(s) + 1)) if len(s) else 1.0


def holm(ps):
    names = sorted(ps, key=lambda k: ps[k])
    m, out, running = len(names), {}, 0.0
    for i, k in enumerate(names):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = running
    return out


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ----------------------------------------------------------------- softmax-linear fits
def fit_softmax(X, target, w=None, theta0=None):
    """Minimise the weighted mean over rows of KL(target || f), f = softmax(sum_j theta_j X[j]).
    X: (J, N, K) features; target: (N, K); w: (N,) row weights. Convex in theta."""
    J, N, K = X.shape
    w = np.ones(N) if w is None else np.asarray(w, float)
    W = w.sum()
    tX = np.einsum("nk,jnk->jn", target, X)  # sum_k target X_j per row
    with np.errstate(divide="ignore", invalid="ignore"):
        tlogt = np.where(target > 0, target * np.log(np.where(target > 0, target, 1)), 0).sum(-1)

    def obj(th):
        z = np.einsum("j,jnk->nk", th, X)
        lz = lse(z)[:, 0]
        val = (w * (tlogt - (np.einsum("j,jn->n", th, tX) - lz))).sum() / W
        f = np.exp(z - lz[:, None])
        fX = np.einsum("nk,jnk->jn", f, X)
        grad = -((tX - fX) * w).sum(1) / W
        return val, grad

    th0 = np.ones(J) if theta0 is None else theta0
    r = minimize(obj, th0, jac=True, method="L-BFGS-B")
    return r.x, float(r.fun)


def softmax_eval(X, theta, target):
    z = np.einsum("j,jnk->nk", theta, X)
    f = np.exp(z - lse(z))
    return kl_rows(target, f)


# ----------------------------------------------------------------- mixture weights (EM)
def em_weights(V, p, iters=400, shared=True, w0=None):
    """Weights on the simplex minimising KL(p || sum_m w_m V_m).
    V: (M, N, K) components (positive where needed); p: (N, K).
    shared=True: one weight vector for all rows; False: one per row."""
    M, N, K = V.shape
    w = np.full((N, M) if not shared else (M,), 1.0 / M) if w0 is None else w0.copy()
    for _ in range(iters):
        if shared:
            mix = np.einsum("m,mnk->nk", w, V)
            r = np.where(p > 0, p / np.maximum(mix, 1e-300), 0)
            w = w * np.einsum("nk,mnk->m", r, V) / N
        else:
            mix = np.einsum("nm,mnk->nk", w, V)
            r = np.where(p > 0, p / np.maximum(mix, 1e-300), 0)
            w = w * np.einsum("nk,mnk->nm", r, V)
        w = w / w.sum(-1, keepdims=True)
    return w


# ----------------------------------------------------------------- loading
def load(a):
    meta = json.load(open(a.cases + ".meta.json"))
    keys, levels = meta["keys"], meta["levels"]
    K = len(keys)
    rows = [json.loads(l) for l in open(a.cases)]
    cases = list(dict.fromkeys(r["case_id"] for r in rows))
    ci_ = {c: i for i, c in enumerate(cases)}
    li_ = {l: i for i, l in enumerate(levels)}
    C, L = len(cases), len(levels)
    P = np.full((C, L, K), np.nan)
    SUP = np.zeros((C, L))
    PID = np.empty((C, L), dtype=object)
    Y = np.zeros(C, int)
    net = {}
    if a.truth == "net":
        for l in open(a.net_truth):
            r = json.loads(l)
            net[(r["case_id"], r["level"])] = r["truth_net"]
    for r in rows:
        c, l = ci_[r["case_id"]], li_[r["level"]]
        PID[c, l] = r["prompt_id"]
        SUP[c, l] = r.get("exact_support") or 0
        Y[c] = keys.index(r["true_dx"])
        t = {"nb": r["truth_nb"], "exact": r.get("truth_exact"), "net": net.get((r["case_id"], r["level"]))}[a.truth]
        if t is not None:
            P[c, l] = t
    # the prior (pi) is always the naive Bayes L0 posterior, the demographic base rates
    PI = np.array([[r["truth_nb"] for r in rows if r["case_id"] == c and r["level"] == levels[0]][0] for c in cases])
    cond = json.load(open(a.conditions))
    sev_by_slug = {slug(v.get("cond-name-eng") or k): v.get("severity") for k, v in cond.items()}
    SEV = np.array([sev_by_slug.get(k, 9) or 9 for k in keys], float)

    # results: latest successful record per (model, prompt, arm, rep); all attempts kept for failure tables
    attempts, best = [], {}
    for path in a.results:
        for l in open(path):
            r = json.loads(l)
            attempts.append(r)
            k = (r["model"], r["prompt_id"], r.get("arm", "main"), r.get("rep", 0))
            if r.get("ok") or k not in best or not best[k].get("ok"):
                best[k] = r
    out = collections.defaultdict(dict)  # (arm, rep) -> model -> (C, L, K) array
    for (m, pid, arm, rep), r in best.items():
        if not r.get("ok"):
            continue
        out[(arm, rep)].setdefault(m, {})[pid] = np.array(r["probs"], float)
    Q = {}
    for (arm, rep), models in out.items():
        for m, by_pid in models.items():
            arr = np.full((C, L, K), np.nan)
            for c in range(C):
                for l in range(L):
                    v = by_pid.get(PID[c, l])
                    if v is not None:
                        arr[c, l] = v / v.sum()
            Q[(arm, rep, m)] = arr
    return dict(meta=meta, keys=keys, levels=levels, K=K, cases=cases, C=C, L=L, P=P, PI=PI, Y=Y, SUP=SUP,
                SEV=SEV, Q=Q, attempts=attempts, PID=PID)


# ----------------------------------------------------------------- per case-level indices
def indices(D, q):
    """q: (C, L, K) with NaN rows for missing. Returns dict of (C, L) arrays."""
    P, K, Y, SEV = D["P"], D["K"], D["Y"], D["SEV"]
    ok = np.isfinite(q).all(-1) & np.isfinite(P).all(-1)
    qs = np.where(ok[..., None], q, 1.0 / K)
    ps = np.where(ok[..., None], P, 1.0 / K)
    qm = mixq(qs, K)
    top = qs.argmax(-1)
    onehot = np.zeros_like(qs)
    onehot[np.arange(D["C"])[:, None], np.arange(D["L"])[None, :], Y[:, None]] = 1
    severe = SEV <= 2
    ind = {
        "kl": kl_rows(ps, qm),
        "logloss": -np.log(np.take_along_axis(qm, np.broadcast_to(Y[:, None, None], qm.shape[:2] + (1,)), -1)[..., 0]),
        "overconf": qs.max(-1) - np.take_along_axis(ps, top[..., None], -1)[..., 0],
        "entropy_gap_bits": ent_bits(qs) - ent_bits(ps),
        "top1": (top == Y[:, None]).astype(float),
        "brier": ((qs - onehot) ** 2).sum(-1),
        "conf": qs.max(-1),
        "severe_gap": qs[..., severe].sum(-1) - ps[..., severe].sum(-1),
    }
    return {k: np.where(ok, v, np.nan) for k, v in ind.items()}


def ece(conf, correct, bins=10):
    m = np.isfinite(conf)
    conf, correct = conf[m], correct[m]
    if not len(conf):
        return None
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - correct[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def boot_level_means(v, B, rng):
    """v: (C,) with NaN; returns mean and 95% interval over case resamples."""
    v = v[np.isfinite(v)]
    if not len(v):
        return None, [None, None]
    bs = v[boot_idx(len(v), B, rng)].mean(1)
    return float(v.mean()), ci(bs)


def weighted_slope(x, y, W):
    """OLS slope of y on x over case-levels, with case weights W (B, C). x, y: (C, L) with NaN."""
    m = np.isfinite(x) & np.isfinite(y)
    x0, y0 = np.where(m, x, 0), np.where(m, y, 0)
    S = np.stack([m.sum(1), x0.sum(1), y0.sum(1), (x0 * y0).sum(1), (x0 * x0).sum(1)], 1)  # (C, 5)
    T = W @ S
    n, sx, sy, sxy, sxx = T.T
    return (sxy - sx * sy / n) / (sxx - sx * sx / n)


# ----------------------------------------------------------------- the analysis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True, nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--truth", default="nb", choices=["nb", "net", "exact"])
    ap.add_argument("--net-truth", default=None)
    ap.add_argument("--missing", default="drop", choices=["drop", "fill"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--fit-boot", type=int, default=FIT_BOOT)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    D = load(a)
    K, C, L, levels, P, PI = D["K"], D["C"], D["L"], D["levels"], D["P"], D["PI"]
    Hp = np.where(np.isfinite(P).all(-1), ent_bits(np.nan_to_num(P)), np.nan)
    R = {"settings": {"truth": a.truth, "missing": a.missing, "boot": a.boot, "fit_boot": a.fit_boot,
                      "n_cases": C, "levels": levels}}
    systems = [m for m in ["jev"] + LLMS if (ARM_MAIN, 0, m) in D["Q"]]
    llms = [m for m in LLMS if m in systems]
    Q = {m: D["Q"][(ARM_MAIN, 0, m)].copy() for m in systems}
    if a.missing == "fill":
        for m in systems:
            Q[m][~np.isfinite(Q[m]).all(-1)] = 1.0 / K
    I = {m: indices(D, Q[m]) for m in systems}
    lines = [f"# Analysis report (truth: {a.truth}; missing data: {a.missing})\n",
             f"{C} cases, {L} levels; systems: {', '.join(systems)}. Intervals are 95% case-bootstrap "
             f"({a.boot:,} resamples; {a.fit_boot:,} for fitted parameters).\n"]

    # ---- 0. failures and runaways
    fail = collections.Counter()
    tot = collections.Counter()
    lvl_of_pid = collections.defaultdict(set)
    for c in range(C):
        for l in range(L):
            lvl_of_pid[D["PID"][c, l]].add(levels[l])
    final = {}
    for r in D["attempts"]:
        k = (r["model"], r.get("arm", "main"), r.get("rep", 0), r["prompt_id"])
        final[k] = r if r.get("ok") or k not in final or not final[k].get("ok") else final[k]
    for (m, arm, rep, pid), r in final.items():
        tot[(m, arm)] += 1
        if not r.get("ok"):
            fail[(m, arm, "truncated" if r.get("truncated") else "other")] += 1
    R["failures"] = {f"{m}|{arm}": {"calls": tot[(m, arm)], "truncated": fail[(m, arm, "truncated")],
                                    "other": fail[(m, arm, "other")]} for (m, arm) in tot}
    lines += ["## Failures (final, after the pre-registered retry)\n", "| System | Arm | Prompts | Ran out of tokens | Other |",
              "|---|---|---|---|---|"]
    for k, v in sorted(R["failures"].items()):
        m, arm = k.split("|")
        lines.append(f"| {m} | {arm} | {v['calls']} | {v['truncated']} | {v['other']} |")

    # ---- 1. description
    R["describe"] = {}
    names = ["kl", "logloss", "overconf", "entropy_gap_bits", "top1", "brier", "severe_gap"]
    lines += ["\n## 1. Description by level (mean [95% interval])\n",
              "True entropy is the mean H(p) in bits. KL is from the truth to the model (nats).\n",
              "| Level | True entropy | " + " | ".join(f"{m} KL" for m in systems) + " | "
              + " | ".join(f"{m} overconf." for m in systems) + " |",
              "|---|---|" + "---|" * (2 * len(systems))]
    for l, lv in enumerate(levels):
        row = [lv, f"{np.nanmean(Hp[:, l]):.2f}"]
        for name in ("kl", "overconf"):
            for m in systems:
                mu, iv = boot_level_means(I[m][name][:, l], a.boot, rng)
                R["describe"].setdefault(m, {}).setdefault(lv, {})[name] = {"mean": mu, "ci": iv}
                row.append("n/a" if mu is None else f"{mu:.3f} [{iv[0]:.3f}, {iv[1]:.3f}]")
        for m in systems:
            for name in names:
                if name in ("kl", "overconf"):
                    continue
                mu, iv = boot_level_means(I[m][name][:, l], a.boot, rng)
                R["describe"][m][lv][name] = {"mean": mu, "ci": iv}
            R["describe"][m][lv]["ece"] = ece(I[m]["conf"][:, l], I[m]["top1"][:, l])
        lines.append("| " + " | ".join(row) + " |")
    lines += ["\n| Level | " + " | ".join(f"{m} entropy gap / top-1 / ECE / severe gap" for m in systems) + " |",
              "|---|" + "---|" * len(systems)]
    for lv in levels:
        cells = []
        for m in systems:
            d = R["describe"][m][lv]
            f = lambda x: "n/a" if x is None else f"{x:.3f}"
            cells.append(f"{f(d['entropy_gap_bits']['mean'])} / {f(d['top1']['mean'])} / {f(d['ece'])} / "
                         f"{f(d['severe_gap']['mean'])}")
        lines.append(f"| {lv} | " + " | ".join(cells) + " |")

    # ---- 2. governing relation (F1, F2, F3) and H1
    folds = np.random.default_rng(SEED).permutation(C) % 5
    R["forms"], pvals = {}, {}
    lines += ["\n## 2. Governing relation\n",
              "Each form is fitted to a model's outputs (minimising KL(q || fitted)); lower cross-validated KL is better. "
              "F2: fitted proportional to q0^alpha exp(beta e), e = log p minus log pi, q0 = the model's own L0 output.\n",
              "| Model | CV KL F1 / F2 / F3 | F1 tau | F2 alpha | F2 beta [95%] | F3 beta0, beta1 | H1 p |",
              "|---|---|---|---|---|---|---|"]
    if a.truth == "exact":  # counts can be zero: half-count floor
        floor = (0.5 / np.maximum(D["SUP"], 1))[..., None]
    else:  # strictly positive, stored to 8 decimals: floor at the storage precision only
        floor = 5e-9
    logp = np.log(np.maximum(np.nan_to_num(P), floor))
    e_all = logp - np.log(PI)[:, None, :]
    for m in llms:
        q = Q[m]
        ok = np.isfinite(q).all(-1) & np.isfinite(P).all(-1) & np.isfinite(q[:, :1]).all(-1)
        cidx, lidx = np.nonzero(ok)
        tgt = q[cidx, lidx]
        q0 = np.log(mixq(q[cidx, 0], K))
        E = e_all[cidx, lidx]
        H = Hp[cidx, lidx][:, None]
        X1 = logp[cidx, lidx][None]
        X2 = np.stack([q0, E])
        X3 = np.stack([q0, E, H * E])
        res = {}
        for name, X in (("F1", X1), ("F2", X2), ("F3", X3)):
            th, _ = fit_softmax(X, tgt)
            cv = np.zeros(len(cidx))
            for k in range(5):
                tr = folds[cidx] != k
                thk, _ = fit_softmax(X[:, tr], tgt[tr], theta0=th)
                cv[~tr] = softmax_eval(X[:, ~tr], thk, tgt[~tr])
            res[name] = {"theta": th.tolist(), "cv_kl": float(cv.mean())}
        # H1: bootstrap refits of F2 with case weights
        th2 = np.array(res["F2"]["theta"])
        betas = []
        brng = np.random.default_rng(SEED + 1)
        for _ in range(a.fit_boot):
            wc = np.bincount(brng.integers(0, C, C), minlength=C).astype(float)
            thb, _ = fit_softmax(X2, tgt, w=wc[cidx], theta0=th2)
            betas.append(thb[1])
        res["F2"]["beta_ci"] = ci(betas)
        p = pval(betas, lambda s: s >= 1)
        res["H1_p"] = p
        res["F3_better_by_0_01"] = bool(res["F2"]["cv_kl"] - res["F3"]["cv_kl"] > 0.01)
        R["forms"][m] = res
        pvals.setdefault("H1", []).append(p)
        lines.append(f"| {m} | {res['F1']['cv_kl']:.4f} / {res['F2']['cv_kl']:.4f} / {res['F3']['cv_kl']:.4f} "
                     f"| {res['F1']['theta'][0]:.3f} | {res['F2']['theta'][0]:.3f} | {th2[1]:.3f} "
                     f"[{res['F2']['beta_ci'][0]:.3f}, {res['F2']['beta_ci'][1]:.3f}] "
                     f"| {res['F3']['theta'][1]:.3f}, {res['F3']['theta'][2]:.3f}"
                     f"{' (F3 reported)' if res['F3_better_by_0_01'] else ''} | {p:.4f} |")

    # ---- 3. H2 and 4. H3
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(a.boot)]).astype(float)
    lo, hi8 = [levels.index(x) for x in levels[1:4]], [levels.index(x) for x in levels[-2:]]
    R["H2"], R["H3"] = {}, {}
    lines += ["\n## 3. H2 (overconfidence declines with information) and 4. H3 (KL persists to full information)\n",
              "| Model | Slope of overconfidence on H(p) [95%] | Mean L1 to L3 minus L7 and L8 [95%] | H2 p "
              "| KL L8 / KL L1 [95%] | H3 p |", "|---|---|---|---|---|---|"]
    for m in llms:
        oc, kl = I[m]["overconf"], I[m]["kl"]
        slope = weighted_slope(Hp, oc, W)
        s0 = weighted_slope(Hp, oc, np.ones((1, C)))[0]
        a_lo, a_hi = np.where(np.isfinite(oc[:, lo]), oc[:, lo], 0), np.where(np.isfinite(oc[:, hi8]), oc[:, hi8], 0)
        n_lo, n_hi = np.isfinite(oc[:, lo]).sum(1), np.isfinite(oc[:, hi8]).sum(1)
        diff_b = (W @ a_lo.sum(1)) / (W @ n_lo) - (W @ a_hi.sum(1)) / (W @ n_hi)
        diff0 = a_lo.sum() / n_lo.sum() - a_hi.sum() / n_hi.sum()
        p2 = max(pval(slope, lambda s: s <= 0), pval(diff_b, lambda s: s <= 0))
        k1, k8 = kl[:, 1], kl[:, -1]
        f1, f8 = np.isfinite(k1), np.isfinite(k8)
        ratio_b = (W @ np.where(f8, k8, 0) / (W @ f8)) / (W @ np.where(f1, k1, 0) / (W @ f1))
        ratio0 = np.nanmean(k8) / np.nanmean(k1)
        p3 = pval(ratio_b, lambda s: s <= 0.5)
        R["H2"][m] = {"slope": float(s0), "slope_ci": ci(slope), "low_minus_high": float(diff0),
                      "diff_ci": ci(diff_b), "p": p2}
        R["H3"][m] = {"ratio": float(ratio0), "ci": ci(ratio_b), "p": p3}
        pvals.setdefault("H2", []).append(p2)
        pvals.setdefault("H3", []).append(p3)
        lines.append(f"| {m} | {s0:.4f} [{ci(slope)[0]:.4f}, {ci(slope)[1]:.4f}] | {diff0:.3f} "
                     f"[{ci(diff_b)[0]:.3f}, {ci(diff_b)[1]:.3f}] | {p2:.4f} | {ratio0:.3f} "
                     f"[{ci(ratio_b)[0]:.3f}, {ci(ratio_b)[1]:.3f}] | {p3:.4f} |")

    # ---- 5. ensembles (H4)
    R["H4"] = {}
    U = np.full(K, 1.0 / K)
    for label, members in (("llms", llms), ("llms_plus_jev", systems if "jev" in systems else [])):
        if len(members) < 2:
            continue
        stack = np.stack([Q[m] for m in members])  # (M, C, L, K)
        ok = np.isfinite(stack).all((0, -1)) & np.isfinite(P).all(-1)
        res = {"members": members, "levels": {}}
        lin_eq = np.where(ok[..., None], np.nan_to_num(stack).mean(0), np.nan)
        lq = np.log(mixq(np.nan_to_num(stack, nan=1.0 / K), K)).mean(0)
        log_eq = np.where(ok[..., None], np.exp(lq - lse(lq)), np.nan)
        lin_fit = np.full_like(lin_eq, np.nan)
        log_fit = np.full_like(lin_eq, np.nan)
        dep5 = np.full((C, L, K), np.nan)
        orc_kl = np.full((C, L), np.nan)
        orc_wprior = np.full((C, L), np.nan)
        shuf_kl = np.full((C, L), np.nan)
        wts_by_level = {}
        for l in range(L):
            cs = np.nonzero(ok[:, l])[0]
            if len(cs) < 10:
                continue
            p = P[cs, l]
            comps = mixq(stack[:, cs, l], K)  # mixed components
            V5 = np.concatenate([stack[:, cs, l], PI[cs][None], np.broadcast_to(U, (1, len(cs), K))])
            for k in range(5):
                tr, te = folds[cs] != k, folds[cs] == k
                if not te.any() or not tr.any():
                    continue
                w = em_weights(comps[:, tr], p[tr])
                lin_fit[cs[te], l] = np.einsum("m,mnk->nk", w, stack[:, cs[te], l])
                lX = np.log(comps)
                th, _ = fit_softmax(lX[:, tr], p[tr], theta0=np.full(len(members), 1.0 / len(members)))
                z = np.einsum("j,jnk->nk", th, lX[:, te])
                log_fit[cs[te], l] = np.exp(z - lse(z))
                w5 = em_weights(V5[:, tr], p[tr])
                dep5[cs[te], l] = np.einsum("m,mnk->nk", w5, V5[:, te])
            wts_by_level[levels[l]] = em_weights(comps, p).tolist()
            wo = em_weights(V5, p, shared=False)
            orc = np.einsum("nm,mnk->nk", wo, V5)
            orc_kl[cs, l] = kl_rows(p, orc)
            orc_wprior[cs, l] = wo[:, len(members)]
            if label == "llms":  # shuffled-span baseline, each model replaced in turn
                sh = []
                srng = np.random.default_rng(SEED + 7 + l)
                for j in range(len(members)):
                    Vs = V5.copy()
                    Vs[j] = V5[j][srng.permutation(len(cs))]
                    ws = em_weights(Vs, p, shared=False)
                    sh.append(kl_rows(p, np.einsum("nm,mnk->nk", ws, Vs)))
                shuf_kl[cs, l] = np.mean(sh, 0)
        def klq(x):
            return np.where(np.isfinite(x).all(-1), kl_rows(np.nan_to_num(P), mixq(np.nan_to_num(x), K)), np.nan)
        K_lin_eq, K_log_eq, K_lin_fit, K_log_fit = klq(lin_eq), klq(log_eq), klq(lin_fit), klq(log_fit)
        K_dep5 = np.where(np.isfinite(dep5).all(-1), kl_rows(np.nan_to_num(P), np.nan_to_num(dep5, nan=1.0 / K)), np.nan)
        singles = {m: np.where(ok, I[m]["kl"], np.nan) for m in members}
        for l, lv in enumerate(levels):
            d = {k: float(np.nanmean(v[:, l])) if np.isfinite(v[:, l]).any() else None
                 for k, v in (("linear_equal", K_lin_eq), ("log_equal", K_log_eq), ("linear_fitted", K_lin_fit),
                              ("log_fitted", K_log_fit), ("oracle_unreachable", orc_kl),
                              ("deployable_5axis", K_dep5), ("oracle_prior_weight", orc_wprior),
                              ("shuffled_span_unreachable", shuf_kl))}
            d["singles"] = {m: float(np.nanmean(singles[m][:, l])) for m in members}
            d["fitted_linear_weights_all_cases"] = wts_by_level.get(lv)
            res["levels"][lv] = d
        if label == "llms":
            # H4a: equal linear pool minus the best single model, each of L0 to L4
            pa = []
            res["H4a"] = {}
            for l in range(5):
                vals = np.stack([K_lin_eq[:, l]] + [singles[m][:, l] for m in members])
                fin = np.isfinite(vals).all(0)
                v = vals[:, fin]
                idx = boot_idx(v.shape[1], a.boot, rng)
                means = v[:, idx].mean(-1)  # (1+M, B)
                d = means[0] - means[1:].min(0)
                d0 = v[0].mean() - v[1:].mean(1).min()
                pa.append(pval(d, lambda s: s >= 0))
                res["H4a"][levels[l]] = {"diff": float(d0), "ci": ci(d), "p": pa[-1]}
            # H4b: cross-fitted minus equal weights (linear), all levels, per-case means
            dlt = K_lin_fit - K_lin_eq
            fin = np.isfinite(dlt)
            Wd = (W @ np.where(fin, dlt, 0).sum(1)) / (W @ fin.sum(1))
            res["H4b"] = {"diff": float(np.nanmean(dlt)), "ci": ci(Wd), "p": pval(Wd, lambda s: s >= 0)}
            # H4c, H4d: slopes over L1 to L8
            Hs = Hp.copy()
            Hs[:, 0] = np.nan
            sc = weighted_slope(Hs, orc_kl, W)
            sd = weighted_slope(Hs, orc_wprior, W)
            res["H4c"] = {"slope": float(weighted_slope(Hs, orc_kl, np.ones((1, C)))[0]), "ci": ci(sc),
                          "p": pval(sc, lambda s: s <= 0)}
            res["H4d"] = {"slope": float(weighted_slope(Hs, orc_wprior, np.ones((1, C)))[0]), "ci": ci(sd),
                          "p": pval(sd, lambda s: s <= 0)}
            pvals["H4"] = [max(pa), res["H4b"]["p"], res["H4c"]["p"], res["H4d"]["p"]]
        R["H4"][label] = res
        lines += [f"\n## 5. Ensembles: {', '.join(members)}\n",
                  "Mean KL from the truth. Fitted weights are cross-fitted (5 folds by case, per level). The oracle is the "
                  "best convex combination, per case-level, of the models plus the prior and uniform; its KL is the "
                  "unreachable error. Deployable: cross-fitted weights on the same five axes.\n",
                  "| Level | Best single | Linear equal | Log equal | Linear fitted | Log fitted | Deployable | Oracle "
                  "(unreachable) | Shuffled span | Oracle prior weight |", "|---|---|---|---|---|---|---|---|---|---|"]
        for lv in levels:
            d = res["levels"][lv]
            f = lambda x: "n/a" if x is None else f"{x:.3f}"
            best = min(d["singles"].values()) if d["singles"] else None
            lines.append(f"| {lv} | {f(best)} | {f(d['linear_equal'])} | {f(d['log_equal'])} | {f(d['linear_fitted'])} "
                         f"| {f(d['log_fitted'])} | {f(d['deployable_5axis'])} | {f(d['oracle_unreachable'])} "
                         f"| {f(d['shuffled_span_unreachable'])} | {f(d['oracle_prior_weight'])} |")
        if label == "llms":
            lines += ["\n| H4 part | Estimate [95%] | p |", "|---|---|---|"]
            for lv, d in res["H4a"].items():
                lines.append(f"| H4a {lv}: equal pool minus best single | {d['diff']:.4f} [{d['ci'][0]:.4f}, {d['ci'][1]:.4f}] | {d['p']:.4f} |")
            for part, lab in (("H4b", "fitted minus equal (linear)"), ("H4c", "slope of unreachable error on H(p)"),
                              ("H4d", "slope of prior weight on H(p)")):
                d = res[part]
                est = d.get("diff", d.get("slope"))
                lines.append(f"| {part}: {lab} | {est:.4f} [{d['ci'][0]:.4f}, {d['ci'][1]:.4f}] | {d['p']:.4f} |")

    # self-ensemble control (noise-repeat subset)
    reps = {m: [D["Q"].get((ARM_MAIN, r, m)) for r in (0, 1, 2)] for m in llms}
    if all(all(x is not None for x in v) for v in reps.values()) and llms:
        lines += ["\n## Self-ensemble control (noise-repeat cases)\n",
                  "| Model | Single call | Pool of its own 3 calls | Pool of the 3 models (same case-levels) |", "|---|---|---|---|"]
        R["self_ensemble"] = {}
        st3 = np.stack([reps[m][0] for m in llms])
        for m in llms:
            s = np.stack(reps[m])
            ok = np.isfinite(s).all((0, -1)) & np.isfinite(st3).all((0, -1)) & np.isfinite(P).all(-1)
            if not ok.any():
                continue
            one = kl_rows(P[ok], mixq(s[0][ok], K)).mean()
            own = kl_rows(P[ok], mixq(s[:, ok].mean(0), K)).mean()
            cross = kl_rows(P[ok], mixq(st3[:, ok].mean(0), K)).mean()
            R["self_ensemble"][m] = {"n": int(ok.sum()), "single": float(one), "own3": float(own), "models3": float(cross)}
            lines.append(f"| {m} | {one:.3f} | {own:.3f} | {cross:.3f} |")

    # ---- 6. H5 effort
    R["H5"] = {}
    hi_models = [m for m in llms if (ARM_HIGH, 0, m) in D["Q"]]
    if hi_models:
        lines += ["\n## 6. H5: high minus medium effort (KL, same prompts)\n",
                  "| Model | Case-levels | Mean difference [95%] | p |", "|---|---|---|---|"]
        for m in hi_models:
            qh = D["Q"][(ARM_HIGH, 0, m)].copy()
            qm_ = Q[m]
            asked = np.isin(D["PID"], list({r["prompt_id"] for r in D["attempts"]
                                             if r.get("arm") == ARM_HIGH and r["model"] == m}))
            if a.missing == "fill":
                miss = asked & ~np.isfinite(qh).all(-1)
                qh[miss] = qm_[miss]
            dh = indices(D, qh)["kl"] - I[m]["kl"]
            dh = np.where(asked, dh, np.nan)
            fin = np.isfinite(dh)
            Wd = (W @ np.where(fin, dh, 0).sum(1)) / np.maximum(W @ fin.sum(1), 1e-12)
            p5 = pval(Wd, lambda s: s >= 0)
            R["H5"][m] = {"n": int(fin.sum()), "diff": float(np.nanmean(dh)), "ci": ci(Wd), "p": p5}
            pvals.setdefault("H5", []).append(p5)
            lines.append(f"| {m} | {int(fin.sum())} | {np.nanmean(dh):.4f} [{ci(Wd)[0]:.4f}, {ci(Wd)[1]:.4f}] | {p5:.4f} |")

    # ---- 7. stated base rates
    br_models = [m for m in llms if (ARM_BR, 0, m) in D["Q"]]
    if br_models:
        R["base_rates"] = {}
        lines += ["\n## 7. Stated base rates (exploratory): F2 parameters, same cases\n",
                  "| Model | alpha without / with | beta without / with | Mean KL without / with |", "|---|---|---|---|"]
        for m in br_models:
            qb = D["Q"][(ARM_BR, 0, m)]
            cases_b = np.isfinite(qb).all(-1).any(1)
            out = {}
            for tag, q in (("without", Q[m]), ("with", qb)):
                ok = np.isfinite(q).all(-1) & np.isfinite(P).all(-1) & cases_b[:, None] & np.isfinite(q[:, :1]).all(-1)
                cidx, lidx = np.nonzero(ok)
                X2 = np.stack([np.log(mixq(q[cidx, 0], K)), e_all[cidx, lidx]])
                th, _ = fit_softmax(X2, q[cidx, lidx])
                out[tag] = {"alpha": float(th[0]), "beta": float(th[1]),
                            "kl": float(np.nanmean(indices(D, np.where(ok[..., None], q, np.nan))["kl"]))}
            R["base_rates"][m] = out
            lines.append(f"| {m} | {out['without']['alpha']:.3f} / {out['with']['alpha']:.3f} | "
                         f"{out['without']['beta']:.3f} / {out['with']['beta']:.3f} | "
                         f"{out['without']['kl']:.3f} / {out['with']['kl']:.3f} |")

    # ---- Holm across H1 to H5
    family = {h: max(v) for h, v in pvals.items() if v}
    adj = holm(family) if family else {}
    R["holm"] = {h: {"p": family[h], "p_holm": adj[h], "supported": adj[h] < 0.05} for h in family}
    lines += ["\n## Primary family (Holm across H1 to H5)\n", "| Hypothesis | p (largest component) | Holm-adjusted p | Supported at 0.05 |",
              "|---|---|---|---|"]
    for h in sorted(R["holm"]):
        d = R["holm"][h]
        lines.append(f"| {h} | {d['p']:.4f} | {d['p_holm']:.4f} | {'yes' if d['supported'] else 'no'} |")
    missing_h = [h for h in ("H1", "H2", "H3", "H4", "H5") if h not in family]
    if missing_h:
        lines.append(f"\nNot computable with these results files: {', '.join(missing_h)}.")

    tag = f"{a.truth}_{a.missing}"
    json.dump(R, open(f"{a.out_dir}/analysis_{tag}.json", "w"), indent=1, default=float)
    open(f"{a.out_dir}/analysis_{tag}.md", "w").write("\n".join(lines) + "\n")
    with open(f"{a.out_dir}/per_case_level_{tag}.csv", "w") as f:
        f.write("case_id,level,true_entropy_bits,system," + ",".join(names) + "\n")
        for m in systems:
            for c in range(C):
                for l in range(L):
                    f.write(f"{D['cases'][c]},{levels[l]},{Hp[c, l]:.5f},{m},"
                            + ",".join(f"{I[m][n][c, l]:.6f}" for n in names) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
