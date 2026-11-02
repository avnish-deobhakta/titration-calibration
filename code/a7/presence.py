"""Exploratory (added after seeing the data): a truth that reads the chief complaint as a clinician would. Version a7.

DDXPlus picks each patient's "initial evidence" at random from the binary findings the patient has (DDXPlus paper,
Appendix I.1). The registered naive Bayes truth (posterior.py v2) conditions on that selection: it uses
P(this finding was the one picked | disease). Our prompt calls it the "Reason for visit", which a clinician reads
as "this finding is present". This script builds the matching truth:

  presence truth = prior(sex, age band) x P(chief-complaint finding present | disease) x the other findings, as before

Everything else is unchanged (same naive Bayes tables, same smoothing, same levels). Output lines are
{"case_id", "level", "truth_net", "truth_presence"}; "truth_net" holds the same values so analyze.py (a2),
decompose.py (a5) and findings.py (a6) can read the file with --truth net --net-truth FILE unchanged.
Checks: the registered truth recomputed from each rebuilt observation must match the stored truth_nb (< 1e-6).

It also tests the selection mechanism on the training patients. For each (disease, finding) it compares the
observed rate at which the finding is the initial evidence with two predictions:
  uniform pick   mean over the disease's patients of [finding present] / [number of eligible findings present]
  presence only  P(finding present | disease), rescaled to sum to 1 over findings
If the uniform-pick prediction fits far better, the initial evidence is a random pick, not a presenting complaint.

  python presence.py --evidences E --conditions C --train TRAIN --test TEST --cases cases.jsonl \
      --out cases.jsonl.presence.jsonl --report presence_report.md
"""
import argparse
import json
import os

import numpy as np

import ddx
import posterior as P
import titration as T


class PresenceNB(P.NaiveBayes):
    def posterior_presence(self, obs):
        lp = self.log_prior[obs["sex"], obs["band"]].copy()
        for j, code in obs["ev"].items():
            lp += self.log_lik(j, code)  # the chief complaint included as an ordinary finding that is present
        lp -= lp.max()
        p = np.exp(lp)
        return p / p.sum()


def kl(p, q):
    m = p > 0
    return float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum())


def mechanism(schema, train):
    X, y, init = train["X"], train["path"], train["init"]
    K = len(schema.paths)
    elig = np.unique(init)
    pres = X[:, elig] == 1
    always = float(pres[np.arange(len(init)), np.searchsorted(elig, init)].mean())
    n_elig = pres.sum(1)
    obs, uni, prs = np.zeros((K, len(elig))), np.zeros((K, len(elig))), np.zeros((K, len(elig)))
    for k in range(K):
        r = y == k
        if not r.any():
            continue
        pk = pres[r]
        obs[k] = np.bincount(np.searchsorted(elig, init[r]), minlength=len(elig)) / r.sum()
        uni[k] = (pk / np.maximum(n_elig[r], 1)[:, None]).mean(0)
        f = pk.mean(0)
        prs[k] = f / max(f.sum(), 1e-12)
    m = obs > 0.001  # pairs that actually occur
    lo, lu, lp = np.log(obs[m]), np.log(np.maximum(uni[m], 1e-9)), np.log(np.maximum(prs[m], 1e-9))
    return {"init_always_present": always, "pairs": int(m.sum()),
            "uniform": {"r_log": float(np.corrcoef(lo, lu)[0, 1]), "median_abs_log_ratio": float(np.median(np.abs(lo - lu)))},
            "presence": {"r_log": float(np.corrcoef(lo, lp)[0, 1]), "median_abs_log_ratio": float(np.median(np.abs(lo - lp)))},
            "mean_findings_present": float(n_elig.mean())}


def main():
    ap = argparse.ArgumentParser()
    for k in ("evidences", "conditions", "train", "test", "cases", "out", "report"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--train-limit", type=int, default=None)
    a = ap.parse_args()
    for p in (a.out, a.report):
        if os.path.dirname(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
    meta = json.load(open(a.cases + ".meta.json"))
    rows = [json.loads(l) for l in open(a.cases)]
    schema = ddx.load_schema(a.evidences, a.conditions)
    train = ddx.encode_patients(schema, a.train, limit=a.train_limit)  # same order as cases.py: train, then test
    test = ddx.encode_patients(schema, a.test)
    nb = PresenceNB(schema).fit(train)
    qsets = T.question_sets(schema, train)
    print(f"train {len(train['path']):,}; {len(rows)} case-levels", flush=True)

    by_case = {}
    for r in rows:
        by_case.setdefault(r["case_id"], {})[r["level"]] = r
    worst, out, shift = 0.0, [], {}
    for cid, levels in by_case.items():
        i = int(cid.replace("test", ""))
        for lv in T.build_levels(schema, test["X"][i], test["sex"][i], test["band"][i], test["init"][i],
                                 qsets, cid, meta["seed"]):
            r = levels[lv["level"]]
            reg = np.array(r["truth_nb"])
            worst = max(worst, float(np.abs(nb.posterior(lv["obs"]) - reg).max()))
            pp = nb.posterior_presence(lv["obs"])
            shift.setdefault(lv["level"], []).append(kl(pp, reg))
            out.append({"case_id": cid, "level": lv["level"], "truth_net": [round(float(x), 8) for x in pp],
                        "truth_presence": [round(float(x), 8) for x in pp]})
    if worst > 1e-6:
        raise SystemExit(f"rebuilt observations do not reproduce the stored truth (max diff {worst:.2e}); stopping")
    with open(a.out, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")

    mech = mechanism(schema, train)
    L = ["# Presence truth and the initial-evidence mechanism\n",
         f"Rebuild check passed (max difference from the stored registered truth {worst:.1e}). "
         f"Wrote {len(out)} presence truths.\n",
         "## How DDXPlus picks the initial evidence (training patients)\n",
         f"The initial evidence is among the patient's findings in {mech['init_always_present']:.1%} of patients. "
         f"Patients have on average {mech['mean_findings_present']:.1f} eligible findings present. Over {mech['pairs']} "
         "(disease, finding) pairs, the observed rate of being the initial evidence against each prediction:\n",
         "| Prediction | Correlation (log scale) | Median factor off |", "|---|---|---|",
         f"| Uniform random pick among the patient's findings | {mech['uniform']['r_log']:.3f} | "
         f"x{np.exp(mech['uniform']['median_abs_log_ratio']):.2f} |",
         f"| Presence only (how often the finding occurs with the disease) | {mech['presence']['r_log']:.3f} | "
         f"x{np.exp(mech['presence']['median_abs_log_ratio']):.2f} |",
         "\n## How much the two truths differ, by level\n",
         "Mean KL from the registered truth to the presence truth (nats; 0 = identical). L0 has no chief complaint.\n",
         "| Level | Mean KL | Median KL |", "|---|---|---|"]
    for lv, v in shift.items():
        L.append(f"| {lv} | {np.mean(v):.3f} | {np.median(v):.3f} |")
    open(a.report, "w").write("\n".join(L) + "\n")
    json.dump({"rebuild_max_diff": worst, "mechanism": mech, "shift": {k: [float(np.mean(v)), float(np.median(v))]
                                                                       for k, v in shift.items()}},
              open(a.report.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
