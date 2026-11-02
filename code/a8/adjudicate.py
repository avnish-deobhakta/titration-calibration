"""Blinded adjudication sheet for the follow-up disagreements. Version a8.

Reads findings_all.csv from the follow-up comparison (a7, registered naive Bayes truth), keeps the (finding,
diagnosis) pairs seen in at least --min-n cases where all three language models disagree with DDXPlus in the same
direction, draws a seeded random sample (all pairs if fewer than --n), and writes:
  adjudication_blinded.csv  for the clinician: finding, diagnosis, cases, Source A, Source B, empty rating columns
  adjudication_key.csv      which source is DDXPlus and which the models, per row (keep closed until rating is done)
For each row a coin flip decides whether DDXPlus is Source A or B. The models' value is the geometric mean of the
three language models' factors. Factors: x5 = the diagnosis's probability multiplied by 5 by this finding,
/5 = divided by 5, relative to just before the finding was given.

  python adjudicate.py --findings findings_all.csv --out-dir OUT [--n 100] [--min-n 3] [--seed 20261102]
"""
import argparse
import csv
import os

import numpy as np

LLMS = ["fable", "astra", "argon"]


def fx(lg):
    f = float(np.exp(np.clip(lg, -np.log(1000), np.log(1000))))
    return f"x{f:.2g}" if f >= 1 else f"/{1 / f:.2g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--findings", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261102)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.findings))
            if r["all_three_disagree_same_way"] == "True" and int(r["n_cases"]) >= a.min_n]
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(rows))[: min(a.n, len(rows))]
    blind, key = [], []
    for i, j in enumerate(sorted(idx), 1):
        r = rows[j]
        ddx = float(r["ddxplus_log_factor"])
        mod = float(np.mean([float(r[f"{m}_log_factor"]) for m in LLMS]))
        ddx_is_a = bool(rng.integers(0, 2))
        A, B = (ddx, mod) if ddx_is_a else (mod, ddx)
        blind.append({"id": i, "finding": r["finding"], "diagnosis": r["diagnosis"], "cases": r["n_cases"],
                      "source_A": fx(A), "source_B": fx(B),
                      "closer_to_clinical_reality (A / B / both / neither / unsure)": "", "notes": ""})
        key.append({"id": i, "source_A": "DDXPlus" if ddx_is_a else "models",
                    "source_B": "models" if ddx_is_a else "DDXPlus", "ddxplus_factor": fx(ddx), "models_factor": fx(mod),
                    **{f"{m}_factor": fx(float(r[f"{m}_log_factor"])) for m in LLMS}})
    for name, data in (("adjudication_blinded.csv", blind), ("adjudication_key.csv", key)):
        with open(f"{a.out_dir}/{name}", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    print(f"{len(rows)} eligible pairs; wrote {len(blind)} rows to adjudication_blinded.csv "
          f"(DDXPlus is Source A in {sum(k['source_A'] == 'DDXPlus' for k in key)} of them). "
          "The key is in adjudication_key.csv; do not open it until rating is finished.")


if __name__ == "__main__":
    main()
