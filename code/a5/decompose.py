"""Exploratory (not pre-registered): split each model's update into SIZE and DIRECTION. Version a5.
Uses analyze.py (code a2) unchanged.

For every case-level from L1 on:
  direction  r     = weighted correlation, over the 49 diagnoses, of the model's update u = log q minus log q0
                     (its answer against its own demographics-only answer) with the true update
                     e = log p minus log pi (truth against the base rates). Weights are where the probability is,
                     (p + q) / 2; logs use a common floor of 0.001 on both sides, about the finest resolution the
                     models write. 1 = moves exactly the right way. (Checked on synthetic data: r is insensitive to
                     the floor between 0.01 and 1e-6.)
  size             = JS(q, q0) / JS(p, pi): how far the model moved over how far the truth moved, in
                     Jensen-Shannon divergence (bits; bounded, needs no floor). 1 = moves as far as it should.
  closed           = 1 minus JS(p, q) / JS(p, q0): the share of the distance from its own starting answer to
                     the truth that the update closed. 1 = arrives at the truth; negative = ends farther away.

Consistency (is the misdirection random or systematic?):
  retest r : correlation of a model's update on one call with its update on a repeat call (20 noise-repeat
             cases, repetitions 0 against 1 and 0 against 2). High retest r with low truth r means the model
             reliably moves the same wrong way: a systematic belief, which repeating cannot average out.
  cross r  : correlation between two different models' updates (all cases). High cross r means shared
             misdirection, which pooling models cannot average out either.

  python decompose.py --cases C --results R1 [R2 ...] --conditions COND --out-dir OUT \
      [--truth nb|net] [--net-truth NET] [--boot 5000]
"""
import argparse
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze as A

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def wstats(u, v, w):
    """Row-wise weighted correlation of u and v, and their weighted SDs. u, v, w: (..., K); w sums to 1."""
    mu, mv = (w * u).sum(-1, keepdims=True), (w * v).sum(-1, keepdims=True)
    du, dv = u - mu, v - mv
    su, sv = np.sqrt((w * du * du).sum(-1)), np.sqrt((w * dv * dv).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (w * du * dv).sum(-1) / (su * sv)
    return r, su, sv


FLOOR = 1e-3


def js_bits(x, y):
    """Row-wise Jensen-Shannon divergence in bits (0 to 1)."""
    mm = (x + y) / 2
    def kl2(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(a > 0, b, 1)), 0).sum(-1)
    return 0.5 * kl2(x, mm) + 0.5 * kl2(y, mm)


def case_boot(v, W):
    """v: (C, J) values with NaN; mean over all finite entries, and its case-bootstrap draws."""
    m = np.isfinite(v)
    S, n = np.where(m, v, 0).sum(1), m.sum(1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return S.sum() / max(n.sum(), 1), (W @ S) / (W @ n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True, nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--truth", default="nb", choices=["nb", "net"])
    ap.add_argument("--net-truth", default=None)
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    a.missing = "drop"
    os.makedirs(a.out_dir, exist_ok=True)
    D = A.load(a)
    K, C, L, levels, P, PI = D["K"], D["C"], D["L"], D["levels"], D["P"], D["PI"]
    short = [lv.split("_")[0] for lv in levels]
    rng = np.random.default_rng(A.SEED + 21)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(a.boot)]).astype(float)
    systems = [m for m in ["jev"] + A.LLMS if (A.ARM_MAIN, 0, m) in D["Q"]]
    llms = [m for m in A.LLMS if m in systems]
    nz = np.nan_to_num
    lg = lambda x: np.log(np.maximum(nz(x), FLOOR))
    okP = np.isfinite(P).all(-1)
    Pn, PIb = nz(P), np.broadcast_to(PI[:, None, :], P.shape)
    e = lg(P) - lg(PI)[:, None, :]
    js_should = js_bits(Pn, PIb)

    def update(q):
        ok = np.isfinite(q).all(-1) & np.isfinite(q[:, :1]).all(-1)
        return lg(q) - lg(q[:, :1]), ok

    Res = {"settings": {"truth": a.truth, "boot": a.boot}, "by_level": {}, "pooled": {}}
    out = [f"# Size and direction of the models' updates (exploratory; truth: {a.truth})\n",
           "Per case-level, L1 to L8. Direction r: weighted correlation between the model's update and the true update "
           "(1 = perfect). Size: how far the model moved over how far the truth moved (Jensen-Shannon, 1 = as far as it "
           "should). Closed: share of the distance from its starting answer to the truth that the update closed "
           "(1 = reached the truth). Moved / should: the two Jensen-Shannon distances, bits. Means over cases with 95% "
           "case-bootstrap intervals; size is the ratio of the two mean distances.\n",
           "## 1. Pooled over L1 to L8\n",
           "| Model | Direction r [95%] | Size [95%] | Closed [95%] | Moved (bits) | Should (bits) | KL from truth |",
           "|---|---|---|---|---|---|---|"]
    # reference patterns: synthetic "models" built from these very cases, so the real rows can be read against them
    sim_rng = np.random.default_rng(A.SEED + 22)
    sm = lambda z: np.exp(z - A.lse(z))
    eraw = np.log(np.maximum(Pn, 5e-9)) - np.log(PI)[:, None, :]
    refs = [(f"timid: correct direction, evidence x {b}", sm(np.log(PI)[:, None, :] + b * eraw)) for b in (1, 0.25, 0.1)]
    refs += [(f"full strength plus noise, sd {s}", sm(np.log(PI)[:, None, :] + eraw + sim_rng.normal(0, s, eraw.shape)))
             for s in (1, 3, 6)]
    ref_lines = ["\n## 0. Reference patterns (simulated on these same cases)\n",
                 "A timid model keeps direction r near 1 and has size below 1. A noisy or misdirected model has low r and "
                 "size at or above 1. Compare the real models in section 1 with these rows.\n",
                 "| Simulated model | Direction r | Size | Closed | KL from truth |", "|---|---|---|---|---|"]
    Res["reference"] = {}
    for name, qs in refs:
        qs = np.where(okP[..., None], qs, np.nan)
        u_s, ok_s = update(qs)
        ok_s &= okP
        ok_s[:, 0] = False
        qn_s, q0_s = nz(qs), np.broadcast_to(nz(qs[:, :1]), qs.shape)
        r_s = np.where(ok_s, wstats(u_s, e, (Pn + qn_s) / 2)[0], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            cl_s = np.where(ok_s, 1 - js_bits(Pn, qn_s) / js_bits(Pn, q0_s), np.nan)
        mv_s = np.where(ok_s, js_bits(qn_s, q0_s), np.nan)
        sh_s = np.where(ok_s, js_should, np.nan)
        kl_s = np.where(ok_s, A.kl_rows(Pn, A.mixq(qn_s, K)), np.nan)
        row = [float(np.nanmean(r_s)), float(np.nanmean(mv_s) / np.nanmean(sh_s)), float(np.nanmean(cl_s)),
               float(np.nanmean(kl_s))]
        Res["reference"][name] = row
        ref_lines.append(f"| {name} | {row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} |")

    U, OK = {}, {}
    per = {}
    for m in systems:
        q = D["Q"][(A.ARM_MAIN, 0, m)]
        u, ok = update(q)
        ok &= okP
        ok[:, 0] = False
        U[m], OK[m] = u, ok
        qn, q0n = nz(q), np.broadcast_to(nz(q[:, :1]), q.shape)
        r, _, _ = wstats(u, e, (Pn + qn) / 2)
        moved = js_bits(qn, q0n)
        with np.errstate(invalid="ignore", divide="ignore"):
            size = moved / js_should
            closed = 1 - js_bits(Pn, qn) / js_bits(Pn, q0n)
        vals = {"r": r, "size": size, "closed": closed, "moved": moved, "should": js_should,
                "kl": A.kl_rows(Pn, A.mixq(qn, K))}
        vals = {k: np.where(ok, v, np.nan) for k, v in vals.items()}
        per[m] = vals
        cells = {}
        for k in ("r", "closed", "moved", "should"):
            mu, bs = case_boot(vals[k], W)
            cells[k] = (mu, A.ci(bs))
        mv, bmv = case_boot(vals["moved"], W)
        sh, bsh = case_boot(vals["should"], W)
        cells["size"] = (mv / sh, A.ci(bmv / bsh))
        Res["pooled"][m] = {k: {"mean": float(v[0]), "ci": v[1]} for k, v in cells.items()}
        f = lambda k: f"{cells[k][0]:.2f} [{cells[k][1][0]:.2f}, {cells[k][1][1]:.2f}]"
        out.append(f"| {m} | {f('r')} | {f('size')} | {f('closed')} | {cells['moved'][0]:.3f} | {cells['should'][0]:.3f} "
                   f"| {np.nanmean(vals['kl']):.2f} |")

    out += ["\n## 2. By level: direction r / size / closed\n",
            "| Level | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for l in range(1, L):
        cells = []
        for m in systems:
            v = {k: per[m][k][:, l] for k in per[m]}
            mm = {k: float(np.nanmean(x)) for k, x in v.items()}
            mm["size"] = mm["moved"] / mm["should"]
            Res["by_level"].setdefault(m, {})[levels[l]] = mm
            cells.append(f"{mm['r']:.2f} / {mm['size']:.2f} / {mm['closed']:.2f}")
        out.append(f"| {short[l]} | " + " | ".join(cells) + " |")

    # ---- consistency: retest and cross-model
    out += ["\n## 3. Is the misdirection random or systematic?\n",
            "Retest r: a model's update against its own update on a repeat call (noise-repeat cases). Truth r on the "
            "same case-levels for comparison. If retest r is well above truth r, the model reliably moves the same wrong "
            "way, and repeating or averaging its own calls cannot fix it.\n",
            "The last two columns give the same comparison as distances between final answers (Jensen-Shannon, bits): "
            "between two calls of the same model, and from a call to the truth.\n",
            "| Model | Case-levels | Retest r [95%] | Truth r, same rows [95%] | JS between calls | JS call to truth |",
            "|---|---|---|---|---|---|"]
    Res["retest"] = {}
    retest_by_level = {}
    for m in llms:
        reps = [D["Q"].get((A.ARM_MAIN, k, m)) for k in (0, 1, 2)]
        if any(x is None for x in reps):
            continue
        ups = [update(x) for x in reps]
        rr, rt, jr, jt = [], [], [], []
        for i, j in ((0, 1), (0, 2)):
            ok = ups[i][1] & ups[j][1] & okP
            ok[:, 0] = False
            w = (Pn + nz(reps[i]) + nz(reps[j])) / 3
            r_ij, _, _ = wstats(ups[i][0], ups[j][0], w)
            r_it, _, _ = wstats(ups[i][0], e, w)
            rr.append(np.where(ok, r_ij, np.nan))
            rt.append(np.where(ok, r_it, np.nan))
            jr.append(np.where(ok, js_bits(nz(reps[i]), nz(reps[j])), np.nan))
            jt.append(np.where(ok, js_bits(nz(reps[i]), Pn), np.nan))
        with np.errstate(invalid="ignore"):
            import warnings
            warnings.simplefilter("ignore", RuntimeWarning)
            rr, rt = np.nanmean(np.stack(rr), 0), np.nanmean(np.stack(rt), 0)
            jr, jt = np.nanmean(np.stack(jr), 0), np.nanmean(np.stack(jt), 0)
        mu1, b1 = case_boot(rr, W)
        mu2, b2 = case_boot(rt, W)
        mj1, _ = case_boot(jr, W)
        mj2, _ = case_boot(jt, W)
        n = int(np.isfinite(rr).sum())
        retest_by_level[m] = [float(np.nanmean(rr[:, l])) if np.isfinite(rr[:, l]).any() else np.nan for l in range(L)]
        Res["retest"][m] = {"n": n, "retest_r": [float(mu1), A.ci(b1)], "truth_r": [float(mu2), A.ci(b2)],
                            "js_between_calls": float(mj1), "js_call_to_truth": float(mj2), "by_level": retest_by_level[m]}
        out.append(f"| {m} | {n} | {mu1:.2f} [{A.ci(b1)[0]:.2f}, {A.ci(b1)[1]:.2f}] | "
                   f"{mu2:.2f} [{A.ci(b2)[0]:.2f}, {A.ci(b2)[1]:.2f}] | {mj1:.3f} | {mj2:.3f} |")

    out += ["\nCross r: two different models' updates against each other (all cases). High cross r with low truth r "
            "means a shared wrong direction, which pooling cannot cancel.\n",
            "| Pair | Cross r [95%] | Truth r, first [95%] | Truth r, second [95%] | JS between the two |",
            "|---|---|---|---|---|"]
    Res["cross"] = {}
    cross_by_level = {}
    for m1, m2 in itertools.combinations(llms, 2):
        ok = OK[m1] & OK[m2]
        q1, q2 = D["Q"][(A.ARM_MAIN, 0, m1)], D["Q"][(A.ARM_MAIN, 0, m2)]
        w = (Pn + nz(q1) + nz(q2)) / 3
        rc, _, _ = wstats(U[m1], U[m2], w)
        r1, _, _ = wstats(U[m1], e, w)
        r2, _, _ = wstats(U[m2], e, w)
        rc, r1, r2 = (np.where(ok, x, np.nan) for x in (rc, r1, r2))
        jc = case_boot(np.where(ok, js_bits(nz(q1), nz(q2)), np.nan), W)[0]
        res = [case_boot(x, W) for x in (rc, r1, r2)]
        cross_by_level[f"{m1}+{m2}"] = [float(np.nanmean(rc[:, l])) if np.isfinite(rc[:, l]).any() else np.nan
                                        for l in range(L)]
        Res["cross"][f"{m1}+{m2}"] = {"cross_r": [float(res[0][0]), A.ci(res[0][1])],
                                      "truth_r": [[float(x[0]), A.ci(x[1])] for x in res[1:]],
                                      "js_between": float(jc), "by_level": cross_by_level[f"{m1}+{m2}"]}
        out.append(f"| {m1} + {m2} | " + " | ".join(f"{mu:.2f} [{A.ci(b)[0]:.2f}, {A.ci(b)[1]:.2f}]" for mu, b in res)
                   + f" | {jc:.3f} |")

    # ---- figure: direction (truth, retest) and size, by level, one column per language model
    x = np.arange(1, L)
    fig, axes = plt.subplots(2, len(llms), figsize=(3.4 * len(llms), 5.6), sharex=True, sharey="row", facecolor=SURF)
    axes = np.atleast_2d(axes)
    for j, m in enumerate(llms):
        for i in range(2):
            ax = axes[i, j]
            ax.set_facecolor(SURF)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(colors=INK2, length=0, labelsize=8)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        rt = [Res["by_level"][m][levels[l]]["r"] for l in range(1, L)]
        axes[0, j].plot(x, rt, color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor=SURF,
                        markeredgewidth=1.5, label="with the truth")
        if m in retest_by_level:
            axes[0, j].plot(x, retest_by_level[m][1:], color=ORANGE, linewidth=2, marker="s", markersize=5,
                            markeredgecolor=SURF, markeredgewidth=1.5, label="with its own repeat call (20 cases)")
        others = [k for k in cross_by_level if m in k.split("+")]
        if others:
            cr = np.mean([cross_by_level[k][1:] for k in others], 0)
            axes[0, j].plot(x, cr, color=AQUA, linewidth=2, marker="^", markersize=5, markeredgecolor=SURF,
                            markeredgewidth=1.5, label="with the other models (mean)")
        sz = [Res["by_level"][m][levels[l]]["size"] for l in range(1, L)]
        axes[1, j].plot(x, sz, color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor=SURF,
                        markeredgewidth=1.5)
        axes[0, j].set_title(m.capitalize(), fontsize=10, color=INK, loc="left")
        axes[1, j].set_xticks(x, short[1:])
        axes[0, j].set_ylim(-0.1, 1.1)
        axes[1, j].set_ylim(0, max(1.8, float(np.nanmax(sz)) * 1.1))
    axes[0, 0].set_ylabel("direction: correlation of updates", fontsize=8, color=INK2)
    axes[1, 0].set_ylabel("size: how far it moved / how far it should", fontsize=8, color=INK2)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Do the models move the right way (top) and far enough (bottom)? Dashed line = ideal",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{a.out_dir}/fig_size_direction.png", dpi=160, facecolor=SURF)
    plt.close(fig)

    out = out[:2] + ref_lines + [""] + out[2:]
    open(f"{a.out_dir}/decompose_{a.truth}.md", "w").write("\n".join(out) + "\n")
    json.dump(Res, open(f"{a.out_dir}/decompose_{a.truth}.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
