"""Exploratory diagnostics (not pre-registered). Version a4. Uses analyze.py (code a2) unchanged.

  A  Evidence weight by level: F2 refitted with one shared alpha and a separate beta for each of L1 to L8,
     for the main arm (300 cases) and the stated-base-rates arm (50 cases). Answers: is beta constant?
  B  Agreement: for each pair of language models and for all three, at each level, how often they name the
     same top diagnosis, and whether their equal-weight average beats the better member when they agree
     versus when they disagree. All 300 main cases.
  C  Self versus cross ensemble by level (the 20 noise-repeat cases): a model's own three answers averaged,
     against the three different models averaged.

Writes explore_{truth}.md / .json and three figures (PNG):
  fig_beta_by_level.png, fig_agreement_heatmaps.png, fig_self_vs_cross.png

  python explore.py --cases C --results R1 [R2 ...] --conditions COND --out-dir OUT \
      [--truth nb|net] [--net-truth NET] [--boot 2000] [--refit 300]
"""
import argparse
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

import analyze as A

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f2a3a2", "#e34948", "#9c2423"])
MIN_N = 5


def fg(v):
    return f"{v:+.3f}" if np.isfinite(v) else "n<5"


def style(ax):
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK2, length=0, labelsize=8)


def heat(ax, M, rows, cols, cmap, vmin, vmax, fmt, N=None, title=""):
    style(ax)
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=0)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]):
                ax.text(j, i, "n<5" if N is not None else "", ha="center", va="center", fontsize=7, color=INK2)
                continue
            t = (M[i, j] - vmin) / (vmax - vmin)
            dark = t > 0.62 if cmap is SEQ else abs(t - 0.5) > 0.3
            s = fmt(M[i, j]) + (f"\nn={int(N[i, j])}" if N is not None else "")
            ax.text(j, i, s, ha="center", va="center", fontsize=7, color="white" if dark else INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True, nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--truth", default="nb", choices=["nb", "net"])
    ap.add_argument("--net-truth", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--refit", type=int, default=300)
    a = ap.parse_args()
    a.missing = "drop"
    os.makedirs(a.out_dir, exist_ok=True)
    D = A.load(a)
    K, C, L, levels, P, PI, Y = D["K"], D["C"], D["L"], D["levels"], D["P"], D["PI"], D["Y"]
    short = [lv.split("_")[0] for lv in levels]
    rng = np.random.default_rng(A.SEED + 11)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(a.boot)]).astype(float)
    llms = [m for m in A.LLMS if (A.ARM_MAIN, 0, m) in D["Q"]]
    Q = {m: D["Q"][(A.ARM_MAIN, 0, m)] for m in llms}
    Res = {"settings": {"truth": a.truth, "boot": a.boot, "refit": a.refit}}
    out = [f"# Exploratory diagnostics (truth: {a.truth})\n"]

    # ---------------------------------------------------------------- A. beta by level
    e_all = np.log(np.maximum(np.nan_to_num(P), 5e-9)) - np.log(PI)[:, None, :]
    out += ["## A. Evidence weight beta, fitted separately at each level (one shared alpha)\n",
            "L0 has no evidence (the truth equals the base rates there), so beta starts at L1. "
            "Constant beta would give a flat line.\n",
            "| Model | Arm | alpha | " + " | ".join(short[1:]) + " |", "|---|---|---|" + "---|" * (L - 1)]
    Res["beta_by_level"] = {}
    brng = np.random.default_rng(A.SEED + 12)
    for m in llms:
        for arm in (A.ARM_MAIN, A.ARM_BR):
            if (arm, 0, m) not in D["Q"]:
                continue
            q = D["Q"][(arm, 0, m)]
            ok = np.isfinite(q).all(-1) & np.isfinite(P).all(-1) & np.isfinite(q[:, :1]).all(-1)
            c, l = np.nonzero(ok)
            tgt = q[c, l]
            E = e_all[c, l]
            X = np.stack([np.log(A.mixq(q[c, 0], K))] + [E * (l == j)[:, None] for j in range(1, L)])
            th0 = np.r_[0.5, np.full(L - 1, 0.25)]
            th, _ = A.fit_softmax(X, tgt, theta0=th0)
            bs = []
            for _ in range(a.refit):
                wc = np.bincount(brng.integers(0, C, C), minlength=C).astype(float)[c]
                if wc.sum() == 0:  # a resample can miss every case of a small arm
                    continue
                bs.append(A.fit_softmax(X, tgt, w=wc, theta0=th)[0])
            bs = np.array(bs)
            cis = [A.ci(bs[:, j]) for j in range(1, L)]
            Res["beta_by_level"][f"{m}|{arm}"] = {"alpha": float(th[0]), "beta": th[1:].tolist(), "ci": cis,
                                                   "cases": int(len(np.unique(c)))}
            out.append(f"| {m} | {arm} ({len(np.unique(c))} cases) | {th[0]:.2f} | "
                       + " | ".join(f"{b:.2f} [{lo:.2f}, {hi:.2f}]" for b, (lo, hi) in zip(th[1:], cis)) + " |")
    fig, axes = plt.subplots(1, len(llms), figsize=(3.4 * len(llms), 3.0), sharey=True, facecolor=SURF)
    x = np.arange(1, L)
    for ax, m in zip(np.atleast_1d(axes), llms):
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        for arm, col, lab, dx in ((A.ARM_MAIN, BLUE, "main", -0.08), (A.ARM_BR, ORANGE, "base rates stated", 0.08)):
            r = Res["beta_by_level"].get(f"{m}|{arm}")
            if not r:
                continue
            b = np.array(r["beta"])
            lo, hi = np.array(r["ci"]).T
            ax.vlines(x + dx, lo, hi, color=col, linewidth=1.5, alpha=0.6)
            ax.plot(x + dx, b, color=col, linewidth=2, marker="o", markersize=5, markeredgecolor=SURF,
                    markeredgewidth=1.5, label=lab)
        ax.set_xticks(x, short[1:])
        ax.set_title(m.capitalize(), fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 1.1)
    np.atleast_1d(axes)[0].set_ylabel("evidence weight beta (1 = ideal)", fontsize=8, color=INK2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Evidence weight by level, 95% bootstrap intervals", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{a.out_dir}/fig_beta_by_level.png", dpi=160, facecolor=SURF)
    plt.close(fig)

    # ---------------------------------------------------------------- B. agreement
    I = {m: A.indices(D, Q[m]) for m in llms}
    top = {m: np.where(np.isfinite(Q[m]).all(-1), np.nan_to_num(Q[m]).argmax(-1), -1) for m in llms}
    mean_kl = {m: np.nanmean(I[m]["kl"]) for m in llms}
    groups = [g for g in itertools.combinations(llms, 2)] + ([tuple(llms)] if len(llms) == 3 else [])
    gname = lambda g: " + ".join(x.capitalize() for x in g) if len(g) == 2 else "all three"
    rate = np.full((L, len(groups)), np.nan)
    gain = {k: np.full((L, len(groups)), np.nan) for k in ("agree", "disagree")}
    ngain = {k: np.zeros((L, len(groups))) for k in ("agree", "disagree")}
    acc = {k: np.full((L, len(groups)), np.nan) for k in ("agree", "disagree")}
    Res["agreement"] = {}
    out += ["\n## B. When the models agree\n",
            "Agree means every model in the group names the same top diagnosis. Pool gain is the KL of the group's "
            "equal-weight average minus the KL of the group's better member (the one with lower mean KL over the whole "
            "study, so the choice is fixed in advance). Negative means averaging helped. Top-1 is accuracy on the true "
            "diagnosis: of the shared answer when they agree, of the better member when they disagree. "
            "Pooled over L1 to L8, with 95% case-bootstrap intervals.\n",
            "| Group | Better member | Agree rate | Pool gain, agree [95%] | Pool gain, disagree [95%] "
            "| Top-1 agree | Top-1 better member, disagree |", "|---|---|---|---|---|---|---|"]
    for gi, g in enumerate(groups):
        best = min(g, key=lambda m: mean_kl[m])
        pool = np.mean([Q[m] for m in g], 0)
        Ip = A.indices(D, pool)
        ok = np.all([np.isfinite(I[m]["kl"]) for m in g], 0)
        agree = ok & np.all([top[m] == top[g[0]] for m in g], 0)
        dis = ok & ~agree
        d = Ip["kl"] - I[best]["kl"]
        correct_shared = (top[g[0]] == Y[:, None]).astype(float)
        correct_best = (top[best] == Y[:, None]).astype(float)
        for l in range(L):
            rate[l, gi] = agree[:, l].sum() / max(ok[:, l].sum(), 1)
            for k, msk, cc in (("agree", agree, correct_shared), ("disagree", dis, correct_best)):
                n = msk[:, l].sum()
                ngain[k][l, gi] = n
                if n >= MIN_N:
                    gain[k][l, gi] = d[msk[:, l], l].mean()
                    acc[k][l, gi] = cc[msk[:, l], l].mean()
        post = np.zeros_like(ok)
        post[:, 1:] = True
        row = {"better_member": best}
        cells = []
        for k, msk in (("agree", agree & post), ("disagree", dis & post)):
            S = np.where(msk, d, 0).sum(1)
            n = msk.sum(1).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                bs = (W @ S) / (W @ n)
            mu = S.sum() / max(n.sum(), 1)
            row[k] = {"gain": float(mu), "ci": A.ci(bs), "n": int(n.sum())}
            lo, hi = A.ci(bs)
            cells.append(f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={int(n.sum())})")
        ta = correct_shared[agree & post].mean() if (agree & post).any() else np.nan
        tb = correct_best[dis & post].mean() if (dis & post).any() else np.nan
        row.update(agree_rate=float((agree & post).sum() / max((ok & post).sum(), 1)), top1_agree=float(ta),
                   top1_best_disagree=float(tb))
        Res["agreement"][gname(g)] = row
        out.append(f"| {gname(g)} | {best} | {row['agree_rate']:.0%} | {cells[0]} | {cells[1]} | {ta:.0%} | {tb:.0%} |")
    out += ["\n### By level (pool gain; blank where fewer than 5 case-levels)\n",
            "| Level | " + " | ".join(f"{gname(g)} agree / disagree" for g in groups) + " |",
            "|---|" + "---|" * len(groups)]
    for l in range(L):
        out.append(f"| {short[l]} | " + " | ".join(
            f"{rate[l, gi]:.0%}: {fg(gain['agree'][l, gi])} / {fg(gain['disagree'][l, gi])}"
            for gi in range(len(groups))) + " |")
    Res["agreement_by_level"] = {"rate": rate.tolist(), "gain_agree": gain["agree"].tolist(),
                                 "gain_disagree": gain["disagree"].tolist(), "groups": [gname(g) for g in groups]}
    cols = [gname(g).replace(" + ", "\n+ ") for g in groups]
    vm = np.nanmax(np.abs(np.r_[gain["agree"].ravel(), gain["disagree"].ravel()]))
    vm = float(np.ceil(vm * 20) / 20) if np.isfinite(vm) and vm > 0 else 0.1
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor=SURF)
    heat(axes[0], rate, short, cols, SEQ, 0, 1, lambda v: f"{v:.0%}", title="How often they name the same top diagnosis")
    heat(axes[1], gain["agree"], short, cols, DIV, -vm, vm, lambda v: f"{v:+.2f}", N=ngain["agree"],
         title="Averaging gain when they AGREE (nats)")
    heat(axes[2], gain["disagree"], short, cols, DIV, -vm, vm, lambda v: f"{v:+.2f}", N=ngain["disagree"],
         title="Averaging gain when they DISAGREE (nats)")
    fig.text(0.01, 0.01, "Gain = KL of the equal-weight average minus KL of the group's better member. "
             "Blue: averaging beat the better model. Red: averaging was worse.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{a.out_dir}/fig_agreement_heatmaps.png", dpi=160, facecolor=SURF)
    plt.close(fig)

    # ---------------------------------------------------------------- C. self vs cross by level
    reps = {m: [D["Q"].get((A.ARM_MAIN, r, m)) for r in (0, 1, 2)] for m in llms}
    if all(all(x is not None for x in reps[m]) for m in llms):
        cross = np.mean([Q[m] for m in llms], 0)
        Ic = A.indices(D, cross)["kl"]
        M = np.full((L, len(llms)), np.nan)
        Nn = np.zeros((L, len(llms)))
        out += ["\n## C. Self versus cross ensemble by level (noise-repeat cases)\n",
                "Cross pool (three models averaged) minus self pool (one model's three answers averaged), mean KL. "
                "Negative means mixing different models beat repeating the same one.\n",
                "| Level | " + " | ".join(llms) + " |", "|---|" + "---|" * len(llms)]
        Res["self_vs_cross"] = {}
        for j, m in enumerate(llms):
            own = np.mean(reps[m], 0)
            Io = A.indices(D, own)["kl"]
            ok = np.isfinite(Io) & np.isfinite(Ic)
            for l in range(L):
                Nn[l, j] = ok[:, l].sum()
                if Nn[l, j] >= MIN_N:
                    M[l, j] = (Ic[ok[:, l], l] - Io[ok[:, l], l]).mean()
            Res["self_vs_cross"][m] = M[:, j].tolist()
        for l in range(L):
            out.append(f"| {short[l]} | " + " | ".join(f"{M[l, j]:+.3f} (n={int(Nn[l, j])})" for j in range(len(llms))) + " |")
        vm2 = np.nanmax(np.abs(M))
        vm2 = float(np.ceil(vm2 * 10) / 10) if np.isfinite(vm2) and vm2 > 0 else 0.1
        fig, ax = plt.subplots(figsize=(4.6, 4.6), facecolor=SURF)
        heat(ax, M, short, [m.capitalize() for m in llms], DIV, -vm2, vm2, lambda v: f"{v:+.2f}", N=Nn,
             title="Three models averaged minus one model's\nthree answers averaged (nats)")
        fig.text(0.01, 0.01, "Blue: mixing models beat repeating one. Red: repeating was better.", fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(f"{a.out_dir}/fig_self_vs_cross.png", dpi=160, facecolor=SURF)
        plt.close(fig)

    open(f"{a.out_dir}/explore_{a.truth}.md", "w").write("\n".join(out) + "\n")
    json.dump(Res, open(f"{a.out_dir}/explore_{a.truth}.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
