"""Exploratory (added after seeing the data): findings DDXPlus does not link to a disease. Version a8.

In the DDXPlus knowledge base each disease lists its symptoms and antecedents (release_conditions.json). The a7
follow-up comparison suggested that a finding NOT listed for a disease almost never occurs in that disease's
generated patients, so merely having it nearly rules the disease out (for example, living with 4 or more people
dividing GERD by 36). Real patients have such findings at roughly the population rate.

Part 1 (mechanism, training patients): for every binary finding and disease, the rate at which the disease's
patients have the finding, split by whether the knowledge base lists the finding for that disease.

Part 2 (realistic truth): the a7 presence truth with one change. For a binary top-level finding that the knowledge
base does not list for a disease, P(finding | disease) is replaced by the finding's rate in the whole training
population, for both "yes" and "no". An unlisted finding then neither raises nor lowers that disease. Listed
findings keep DDXPlus's values. Output lines {"case_id", "level", "truth_net", "truth_realistic"}, readable by
analyze.py (a2), decompose.py (a5) and findings.py (a6) through --truth net --net-truth FILE.
If the conditions file lists no links (synthetic test data), a finding counts as unlisted for a disease when none
of that disease's training patients has it.

  python unlinked.py --evidences E --conditions C --train TRAIN --test TEST --cases cases.jsonl \
      --out cases.jsonl.realistic.jsonl --report unlinked_report.md
"""
import argparse
import json
import os

import numpy as np

import ddx
import posterior as P
import titration as T


def kl(p, q):
    m = p > 0
    return float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum())


class RealisticNB(P.NaiveBayes):
    def neutralise(self, train, linked):
        """linked: (K, n_codes) bool. Replace unlisted binary top-level likelihood rows with the population rate."""
        s, X = self.s, train["X"]
        self.n_replaced = 0
        for c in s.codes:
            if s.dtype[c] != "B" or s.parent[c] is not None:
                continue
            j = s.col[c]
            kind, lt = self.tables[j]
            col = X[:, j]
            col = col[col >= 0]
            V = lt.shape[1]
            pop = np.bincount(col, minlength=V)[:V].astype(float) + self.alpha
            pop = np.log(pop / pop.sum())
            rows = ~linked[:, j]
            lt = lt.copy()
            lt[rows] = pop
            self.tables[j] = (kind, lt)
            self.n_replaced += int(rows.sum())
        return self

    def posterior_realistic(self, obs):
        lp = self.log_prior[obs["sex"], obs["band"]].copy()
        for j, code in obs["ev"].items():
            lp += self.log_lik(j, code)  # chief complaint read as present, as in a7
        lp -= lp.max()
        p = np.exp(lp)
        return p / p.sum()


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
    cond = json.load(open(a.conditions))
    schema = ddx.load_schema(a.evidences, a.conditions)
    train = ddx.encode_patients(schema, a.train, limit=a.train_limit)
    test = ddx.encode_patients(schema, a.test)
    K, m = len(schema.paths), len(schema.codes)
    X, y = train["X"], train["path"]
    print(f"train {len(y):,}; {len(rows)} case-levels", flush=True)

    # ---- which (disease, finding) pairs the knowledge base lists
    listed = np.zeros((K, m), bool)
    for k, p in enumerate(schema.paths):
        for sect in ("symptoms", "antecedents"):
            for code in (cond[p].get(sect) or {}):
                code = str(code).partition("_@_")[0]
                if code in schema.col:
                    listed[k, schema.col[code]] = True
    has_links = listed.any()
    binary = [schema.col[c] for c in schema.codes if schema.dtype[c] == "B" and schema.parent[c] is None]
    rate = np.zeros((K, m))
    for k in range(K):
        r = y == k
        rate[k, binary] = (X[r][:, binary] == 1).mean(0)
    if not has_links:
        listed[:, binary] = rate[:, binary] > 0
    pop_rate = (X[:, binary] == 1).mean(0)

    # ---- part 1: mechanism
    L_, Lb = listed[:, binary], rate[:, binary]
    un, li = Lb[~L_], Lb[L_]
    mech = {"links_from": "knowledge base" if has_links else "training data (no links in the conditions file)",
            "pairs_listed": int(L_.sum()), "pairs_unlisted": int((~L_).sum()),
            "unlisted_zero_share": float((un == 0).mean()) if len(un) else None,
            "unlisted_rate_p99": float(np.percentile(un, 99)) if len(un) else None,
            "listed_rate_median": float(np.median(li)) if len(li) else None,
            "population_rate_median": float(np.median(pop_rate)),
            "findings_over_10pct_population": int((pop_rate > 0.10).sum()), "binary_findings": len(binary)}

    # ---- part 2: realistic truth
    nb = P.NaiveBayes(schema).fit(train)
    rnb = RealisticNB(schema).fit(train).neutralise(train, listed)
    qsets = T.question_sets(schema, train)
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
            pr = rnb.posterior_realistic(lv["obs"])
            shift.setdefault(lv["level"], []).append(kl(pr, reg))
            out.append({"case_id": cid, "level": lv["level"], "truth_net": [round(float(x), 8) for x in pr],
                        "truth_realistic": [round(float(x), 8) for x in pr]})
    if worst > 1e-6:
        raise SystemExit(f"rebuilt observations do not reproduce the stored truth (max diff {worst:.2e}); stopping")
    with open(a.out, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")

    L = ["# Findings DDXPlus does not link to a disease\n",
         f"Rebuild check passed (max difference from the stored registered truth {worst:.1e}). Wrote {len(out)} "
         f"realistic truths. Links taken from the {mech['links_from']}.\n",
         "## 1. Do a disease's patients ever have findings it does not list? (training patients)\n",
         f"Binary top-level findings: {mech['binary_findings']}, of which {mech['findings_over_10pct_population']} "
         f"occur in more than 10% of all patients (median population rate {mech['population_rate_median']:.1%}).\n",
         "| (Disease, finding) pairs | Number | Share of the disease's patients with the finding |", "|---|---|---|",
         f"| Listed in the knowledge base | {mech['pairs_listed']} | median {mech['listed_rate_median']:.1%} |",
         f"| Not listed | {mech['pairs_unlisted']} | exactly 0 in {mech['unlisted_zero_share']:.1%} of pairs; "
         f"99th percentile {mech['unlisted_rate_p99']:.2%} |",
         "\nIf unlisted pairs are almost all exactly 0, DDXPlus patients never have a finding their disease does not "
         "list, so any such finding nearly rules the disease out.\n",
         f"## 2. Realistic truth\n\n{rnb.n_replaced} (disease, finding) likelihood rows replaced by the population rate. "
         "Mean KL from the registered truth to the realistic truth, by level (nats; 0 = identical):\n",
         "| Level | Mean KL | Median KL |", "|---|---|---|"]
    for lv, v in shift.items():
        L.append(f"| {lv} | {np.mean(v):.3f} | {np.median(v):.3f} |")
    open(a.report, "w").write("\n".join(L) + "\n")
    json.dump({"rebuild_max_diff": worst, "mechanism": mech, "replaced": rnb.n_replaced,
               "shift": {k: [float(np.mean(v)), float(np.median(v))] for k, v in shift.items()}},
              open(a.report.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
