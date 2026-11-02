"""Step 0b: a third ground-truth engine that does not assume independence.

Naive Bayes treats each answer as independent given the pathology, which double
counts correlated answers (fever and chills, for example). Exact counting makes
no assumption but runs out of matching patients as questions are added. This
step trains a neural network on the 1 million training patients to estimate
P(pathology | whatever subset of answers is shown), with the shown subset drawn
by the same rules the study uses (questions depend only on the chief complaint,
random order, fixed counts per level). Because which questions are shown never
depends on the pathology beyond the chief complaint, the best possible model
of this kind is the true posterior.

Then, on the same validation cases Step 0 used, it compares the three engines
at every level. The deciding comparison is log loss against the patients' real
pathologies: for any estimate q, expected log loss equals the entropy of the
true posterior plus KL(truth || q). The entropy term is the same for every
engine, so the difference in mean log loss between two engines is exactly the
difference in how far each is from the truth. That needs no exact counts, so it
works at every level, including +20 and full.

  python step0b.py --evidences E --conditions C --train TRAIN --validate VAL \
      --out-dir OUT [--n-eval 5000] [--epochs 12]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import ddx
import posterior as P
import titration as T

SEED = 20261101  # same as Step 0, so the first 3,000 evaluation cases are Step 0's


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------- encoding
class Encoder:
    """Turns (answers, which columns are shown, chief complaint, demographics) into
    a fixed-length vector. A question that is not shown contributes all zeros, so
    'not shown' is distinct from 'No'."""

    def __init__(self, schema):
        s = self.s = schema
        self.m = len(s.codes)
        self.blocks = []  # (col, kind, offset, width)
        off = 0
        for c in s.codes:
            j, t = s.col[c], s.dtype[c]
            if t == "B":
                self.blocks.append((j, "B", off, 2)); off += 2
            elif t == "C":
                w = len(s.values[c])
                self.blocks.append((j, "C", off, w)); off += w
            else:
                w = len(s.values[c]) + 1  # one per value plus a 'shown' flag
                self.blocks.append((j, "M", off, w)); off += w
        self.off_cc = off; off += self.m       # chief complaint, one-hot over columns
        self.off_sex = off; off += 2
        self.off_band = off; off += len(ddx.AGE_BANDS)
        self.dim = off
        # set id -> value indicators, for each multi-choice column
        self.setval = {}
        for j, kind, o, w in self.blocks:
            if kind == "M":
                c = s.codes[j]
                tab = np.zeros((len(s.msets[c]), w - 1), dtype=np.float32)
                for sid, vals in enumerate(s.msets[c]):
                    for v in vals:
                        if v < w - 1:
                            tab[sid, v] = 1
                self.setval[j] = tab

    def encode(self, X, shown, init, cc_shown, sex, band):
        """X, shown: (n, m) arrays; init: (n,) column of the chief complaint;
        cc_shown: (n,) bool; sex, band: (n,). Returns float32 (n, dim)."""
        n = X.shape[0]
        F = np.zeros((n, self.dim), dtype=np.float32)
        r = np.arange(n)
        for j, kind, o, w in self.blocks:
            sh = shown[:, j]
            if not sh.any():
                continue
            x = X[:, j]
            if kind == "B":
                F[r[sh], o + (x[sh] == 1).astype(int)] = 1  # o: No, o+1: Yes
            elif kind == "C":
                ok = sh & (x >= 0) & (x < w)
                F[r[ok], o + x[ok]] = 1
            else:
                ok = sh & (x >= 0)
                F[r[ok], o + w - 1] = 1
                xs = np.minimum(x[ok], len(self.setval[j]) - 1)
                F[np.ix_(r[ok], np.arange(o, o + w - 1))] = self.setval[j][xs]
        F[r[cc_shown], self.off_cc + init[cc_shown]] = 1
        F[r, self.off_sex + sex] = 1
        F[r, self.off_band + band] = 1
        return F

    def encode_obs(self, obs, X_row):
        """Encode one observation dict exactly as the study builds it."""
        shown = np.zeros((1, self.m), dtype=bool)
        for j in obs["ev"]:
            shown[0, j] = True
        init = obs["init"] if obs["init"] is not None else 0
        return self.encode(X_row[None, :], shown, np.array([init]), np.array([obs["init"] is not None]),
                           np.array([obs["sex"]]), np.array([obs["band"]]))


class MaskSampler:
    """Draws study-style observations for a batch of training patients, vectorised.
    For each chief complaint, colunit maps every column to the question unit that
    reveals it (-1 if none). A unit is a top-level question with its sub-questions,
    or the chief complaint's own sub-questions."""

    def __init__(self, schema, qsets, max_cols):
        s = schema
        self.max_u = max(len(v) for v in qsets.values()) if qsets else 1
        self.colunit = np.full((max_cols, len(s.codes)), -1, dtype=np.int16)
        self.n_units = np.zeros(max_cols, dtype=np.int16)
        for e, units in qsets.items():
            self.n_units[e] = len(units)
            for ui, u in enumerate(units):
                if u.startswith(T.DETAIL):
                    cols = [s.col[ch] for ch in s.children[u[len(T.DETAIL):]]]
                else:
                    cols = [s.col[u]] + [s.col[ch] for ch in s.children[u]]
                for j in cols:
                    self.colunit[e, j] = ui
        self.counts = [n for _, _, n in T.LEVELS]
        self.has_cc = [cc for _, cc, _ in T.LEVELS]

    def sample(self, X, init, rng):
        n = X.shape[0]
        lv = rng.integers(len(T.LEVELS), size=n)  # each level equally often
        cc = np.array(self.has_cc)[lv]
        nu = self.n_units[init].astype(int)
        k = np.array([nu[i] if self.counts[l] is None else min(self.counts[l], nu[i]) for i, l in enumerate(lv)])
        k[~cc] = 0
        keys = rng.random((n, self.max_u))
        keys[np.arange(self.max_u)[None, :] >= nu[:, None]] = 2.0  # units the complaint does not have
        rank = np.argsort(np.argsort(keys, axis=1), axis=1)
        unit_shown = rank < k[:, None]
        cu = self.colunit[init].astype(int)  # (n, m)
        shown = (cu >= 0) & np.take_along_axis(unit_shown, np.maximum(cu, 0), axis=1) & (X >= 0)
        shown[np.arange(n)[cc], init[cc]] = True
        return shown, cc


# --------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, d_in, k, h=768, p=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(p),
                               nn.Linear(h, h), nn.GELU(), nn.Dropout(p),
                               nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, k))

    def forward(self, x):
        return self.f(x)


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(net, F, temp=1.0, bs=8192):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(F), bs):
            out.append(torch.softmax(net(torch.from_numpy(F[i:i + bs]).to(DEV)) / temp, -1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    for k in ("evidences", "conditions", "train", "validate", "out_dir"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--n-eval", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-support", type=int, default=100)
    ap.add_argument("--train-limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    schema = ddx.load_schema(a.evidences, a.conditions)
    train = ddx.encode_patients(schema, a.train, limit=a.train_limit)
    val = ddx.encode_patients(schema, a.validate)
    log(f"train {len(train['path']):,}; validate {len(val['path']):,}")
    nb = P.NaiveBayes(schema).fit(train)
    ex = P.ExactPosterior(schema, train, min_support=a.min_support)
    qsets = T.question_sets(schema, train)
    enc = Encoder(schema)
    sampler = MaskSampler(schema, qsets, len(schema.codes))
    K = len(schema.paths)
    log(f"input width {enc.dim}; {len(qsets)} chief complaints; up to {sampler.max_u} questions each")

    # hold out 2% of training patients for early stopping and temperature
    perm = rng.permutation(len(train["path"]))
    n_hold = max(2000, len(perm) // 50)
    hold, fit_idx = perm[:n_hold], perm[n_hold:]

    def batch(idx, r):
        X, init = train["X"][idx], train["init"][idx]
        shown, cc = sampler.sample(X, init, r)
        return enc.encode(X, shown, init, cc, train["sex"][idx], train["band"][idx]), train["path"][idx]

    Fh, yh = batch(hold, np.random.default_rng(SEED + 1))  # fixed held-out draws
    net = Net(enc.dim, K).to(DEV)
    log(f"device: {DEV}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(fit_idx) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1))
    lossf = nn.CrossEntropyLoss()
    best, best_state, history = 1e9, None, []
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(fit_idx)
        tot, nb_ = 0.0, 0
        for i in range(0, len(order) - a.batch + 1, a.batch):
            F, y = batch(order[i:i + a.batch], rng)
            loss = lossf(net(torch.from_numpy(F).to(DEV)), torch.from_numpy(y).to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss); nb_ += 1
        ph = predict(net, Fh)
        hl = float(-np.log(np.maximum(ph[np.arange(len(yh)), yh], P.EPS)).mean())
        history.append({"epoch": ep + 1, "train_logloss": tot / max(nb_, 1), "holdout_logloss": hl})
        log(f"epoch {ep + 1}: train {tot / max(nb_, 1):.4f}  holdout {hl:.4f}")
        if hl < best:
            best, best_state = hl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)

    # one temperature fitted on the held-out draws (reported; 1.0 means no correction needed)
    with torch.no_grad():
        net.eval()
        logits = torch.cat([net(torch.from_numpy(Fh[i:i + 8192]).to(DEV)).cpu() for i in range(0, len(Fh), 8192)])
    yt = torch.from_numpy(yh)
    temps = np.exp(np.linspace(np.log(0.5), np.log(2.0), 61))
    tl = [float(nn.functional.cross_entropy(logits / t, yt)) for t in temps]
    temp = float(temps[int(np.argmin(tl))])
    log(f"best holdout log loss {best:.4f}; fitted temperature {temp:.3f}")

    # evaluation on the Step 0 validation cases, built exactly as the study builds them
    idx = np.random.default_rng(SEED).choice(len(val["path"]), size=min(a.n_eval, len(val["path"])), replace=False)
    recs = []
    for n_case, i in enumerate(idx):
        levels = T.build_levels(schema, val["X"][i], val["sex"][i], val["band"][i], val["init"][i],
                                qsets, f"val{i}", SEED)
        for lv in levels:
            recs.append((int(i), lv["level"], lv["obs"]))
    F = np.concatenate([enc.encode_obs(o, val["X"][i]) for i, _, o in recs])
    pm = predict(net, F, temp)
    log(f"encoded and scored {len(recs):,} case-levels")

    rows = []
    for (i, level, obs), q in zip(recs, pm):
        y = int(val["path"][i])
        pn = nb.posterior(obs)
        pe, sup = ex.posterior(obs)
        r = {"case": i, "level": level, "y": y,
             "ll_nb": float(-np.log(max(pn[y], P.EPS))), "ll_nn": float(-np.log(max(q[y], P.EPS))),
             "conf_nb": float(pn.max()), "top_nb": int(pn.argmax() == y),
             "conf_nn": float(q.max()), "top_nn": int(q.argmax() == y),
             "H_nb": P.entropy_bits(pn), "H_nn": P.entropy_bits(q), "tvd_nn_nb": P.tvd(q, pn)}
        if pe is not None:
            r.update({"ll_ex": float(-np.log(max(pe[y], P.EPS))), "tvd_nb_ex": P.tvd(pn, pe),
                      "tvd_nn_ex": P.tvd(q, pe), "floor": P.tvd_noise_floor(pe, sup)})
        rows.append(r)

    def ci(d):
        d = np.asarray(d)
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        return float(d.mean()), float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)

    summary = {}
    for name, _, _ in T.LEVELS:
        R = [r for r in rows if r["level"] == name]
        C = [r for r in R if "ll_ex" in r]
        d = ci([r["ll_nb"] - r["ll_nn"] for r in R])  # >0: network closer to the truth than naive Bayes
        s = {"n": len(R), "coverage": len(C) / len(R),
             "ll_nb": float(np.mean([r["ll_nb"] for r in R])), "ll_nn": float(np.mean([r["ll_nn"] for r in R])),
             "kl_gap_nb_minus_nn": d,
             "ece_nb": P.ece([r["conf_nb"] for r in R], [r["top_nb"] for r in R]),
             "ece_nn": P.ece([r["conf_nn"] for r in R], [r["top_nn"] for r in R]),
             "top1_nb": float(np.mean([r["top_nb"] for r in R])), "top1_nn": float(np.mean([r["top_nn"] for r in R])),
             "H_nb": float(np.mean([r["H_nb"] for r in R])), "H_nn": float(np.mean([r["H_nn"] for r in R])),
             "tvd_nn_nb_mean": float(np.mean([r["tvd_nn_nb"] for r in R])),
             "tvd_nn_nb_p90": float(np.percentile([r["tvd_nn_nb"] for r in R], 90))}
        if C:
            s.update({"tvd_nb_ex": float(np.mean([r["tvd_nb_ex"] for r in C])),
                      "tvd_nn_ex": float(np.mean([r["tvd_nn_ex"] for r in C])),
                      "floor": float(np.mean([r["floor"] for r in C])),
                      "ll_ex_cov": float(np.mean([r["ll_ex"] for r in C])),
                      "ll_nb_cov": float(np.mean([r["ll_nb"] for r in C])),
                      "ll_nn_cov": float(np.mean([r["ll_nn"] for r in C]))})
        summary[name] = s

    meta = {"seed": SEED, "n_train_fit": int(len(fit_idx)), "n_holdout": int(n_hold), "n_eval": int(len(idx)),
            "epochs": a.epochs, "input_dim": enc.dim, "temperature": temp, "history": history}
    json.dump({"meta": meta, "by_level": summary}, open(f"{a.out_dir}/step0b_metrics.json", "w"), indent=2)
    with open(f"{a.out_dir}/step0b_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, f"{a.out_dir}/step0b_net.pt")

    L = ["# Step 0b: does naive Bayes' independence assumption matter?\n",
         f"Network trained on {meta['n_train_fit']:,} training patients with study-style random question subsets; "
         f"{meta['n_eval']:,} validation cases scored at every level. Temperature fitted on held-out training "
         f"patients: {temp:.2f} (1.00 means the network needed no calibration correction).\n",
         "## A. Which engine is closer to the truth (works at every level)\n",
         "Log loss against each patient's real pathology. The gap (naive Bayes minus network) equals "
         "KL(truth || naive Bayes) minus KL(truth || network), in nats: positive means naive Bayes is further "
         "from the truth by that much. Within about 0.01 of zero means the two are equally good.\n",
         "| Level | Log loss NB | Log loss network | Gap NB minus network (95% CI) | ECE NB / network "
         "| Top-1 NB / network | Entropy NB / network (bits) | TVD network vs NB (mean / p90) |",
         "|---|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        g = s["kl_gap_nb_minus_nn"]
        L.append(f"| {name} | {s['ll_nb']:.4f} | {s['ll_nn']:.4f} | {g[0]:+.4f} ({g[1]:+.4f}, {g[2]:+.4f}) "
                 f"| {s['ece_nb']:.3f} / {s['ece_nn']:.3f} | {s['top1_nb']:.1%} / {s['top1_nn']:.1%} "
                 f"| {s['H_nb']:.2f} / {s['H_nn']:.2f} | {s['tvd_nn_nb_mean']:.3f} / {s['tvd_nn_nb_p90']:.3f} |")
    L += ["\n## B. Agreement with exact counts where they exist\n",
          "| Level | Exact coverage | TVD NB vs exact | TVD network vs exact | Noise floor "
          "| Log loss exact / NB / network (covered cases) |",
          "|---|---|---|---|---|---|"]
    for name, s in summary.items():
        if "floor" in s:
            L.append(f"| {name} | {s['coverage']:.1%} | {s['tvd_nb_ex']:.3f} | {s['tvd_nn_ex']:.3f} | {s['floor']:.3f} "
                     f"| {s['ll_ex_cov']:.4f} / {s['ll_nb_cov']:.4f} / {s['ll_nn_cov']:.4f} |")
        else:
            L.append(f"| {name} | 0% | n/a | n/a | n/a | n/a |")
    L += ["\n## How to read this\n",
          "- If the gap in A is near zero at every level, naive Bayes' independence assumption costs nothing "
          "measurable, and it stays the primary truth with this as supporting evidence.",
          "- If the gap is clearly positive at the upper levels, the network is closer to the truth there; the "
          "study should then use the network (or report both) as the truth at those levels.",
          "- A negative gap means the network is worse than naive Bayes (undertrained or overfitted); naive Bayes stays.",
          "- B is the old check (Step 0) repeated for the network: a network TVD near the noise floor means it "
          "agrees with exact counting as well as counting agrees with itself."]
    open(f"{a.out_dir}/step0b_report.md", "w").write("\n".join(L) + "\n")
    log("done")
    print("\n".join(L))


if __name__ == "__main__":
    main()
