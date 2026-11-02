"""Step 0: feasibility of the ground-truth posterior. No model calls.

Fits both posterior engines on the training split, builds the titration levels
for a sample of validation patients, and reports for each level:
  - how often the exact-count posterior exists (support >= min_support)
  - agreement between naive Bayes and the exact posterior where both exist
  - naive Bayes calibration and log loss against the true pathology (held out)
  - information content: entropy of the posterior, in bits
  - prompt size (questions shown, characters)
plus rendered examples to read before any model is called.

Usage:
  python step0.py --evidences release_evidences.json --conditions release_conditions.json \
      --train release_train_patients.zip --validate release_validate_patients.zip \
      --out-dir step0_out [--n-eval 3000] [--min-support 100] [--train-limit N]
"""
import argparse
import ast
import json
import os
import time

import numpy as np

import ddx
import posterior as P
import titration as T

SEED = 20261101


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def ref_differential(schema, s):
    """DDXPlus reference differential string -> probability vector."""
    p = np.zeros(len(schema.paths))
    for name, prob in ast.literal_eval(s):
        if name in schema.path_idx:
            p[schema.path_idx[name]] = float(prob)
    return p / p.sum() if p.sum() > 0 else None


def main():
    ap = argparse.ArgumentParser()
    for k in ("evidences", "conditions", "train", "validate", "out_dir"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--n-eval", type=int, default=3000)
    ap.add_argument("--min-support", type=int, default=100)
    ap.add_argument("--min-rate", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--n-examples", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    schema = ddx.load_schema(a.evidences, a.conditions)
    log(f"schema: {len(schema.codes)} evidences ({len(schema.top)} top-level), {len(schema.paths)} pathologies")
    train = ddx.encode_patients(schema, a.train, limit=a.train_limit)
    log(f"train encoded: {len(train['path']):,} patients")
    val = ddx.encode_patients(schema, a.validate)
    log(f"validate encoded: {len(val['path']):,} patients")
    for name, enc in (("train", train), ("validate", val)):
        if enc["unknown_codes"]:
            log(f"WARNING {name}: evidence codes not in dictionary: {enc['unknown_codes'][:10]}")

    nb = P.NaiveBayes(schema, alpha=a.alpha).fit(train)
    ex = P.ExactPosterior(schema, train, min_support=a.min_support)
    qsets = T.question_sets(schema, train, min_rate=a.min_rate)
    qs_sizes = np.array([len(v) for v in qsets.values()])
    log(f"fitted; {len(qsets)} chief complaints, questions per complaint: "
        f"median {np.median(qs_sizes):.0f}, range {qs_sizes.min()} to {qs_sizes.max()}")

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(val["path"]), size=min(a.n_eval, len(val["path"])), replace=False)
    rows = []
    examples = []
    for n_case, i in enumerate(idx):
        levels = T.build_levels(schema, val["X"][i], val["sex"][i], val["band"][i],
                                val["init"][i], qsets, f"val{i}", SEED)
        y = val["path"][i]
        ref = ref_differential(schema, val["diff"][i]) if val["diff"] is not None else None
        for lv in levels:
            pn = nb.posterior(lv["obs"])
            pe, support = ex.posterior(lv["obs"])
            r = {"case": int(i), "level": lv["level"], "y": int(y), "support": int(support),
                 "n_questions": lv["n_questions"], "chars": len(lv["text"]),
                 "nb_top1": int(pn.argmax() == y), "nb_conf": float(pn.max()),
                 "nb_logloss": float(-np.log(max(pn[y], P.EPS))),
                 "nb_entropy": P.entropy_bits(pn)}
            if pe is not None:
                r.update({"exact_logloss": float(-np.log(max(pe[y], P.EPS))),
                          "exact_entropy": P.entropy_bits(pe),
                          "tvd_nb_exact": P.tvd(pn, pe), "js_nb_exact": P.js(pn, pe),
                          "tvd_noise_floor": P.tvd_noise_floor(pe, support)})
            if ref is not None and lv["level"] == T.LEVELS[-1][0]:
                r["js_nb_ref"] = P.js(pn, ref)
            rows.append(r)
        if n_case < a.n_examples:
            examples.append((i, levels, nb, ex, schema))
        if (n_case + 1) % 500 == 0:
            log(f"evaluated {n_case + 1:,} cases")

    # summarise per level
    summary = {}
    for name, _, _ in T.LEVELS:
        R = [r for r in rows if r["level"] == name]
        cov = [r for r in R if "tvd_nb_exact" in r]
        s = {
            "n": len(R),
            "questions_median": float(np.median([r["n_questions"] for r in R])),
            "chars_median": float(np.median([r["chars"] for r in R])),
            "exact_coverage": len(cov) / len(R),
            "support_median": float(np.median([r["support"] for r in R])),
            "nb_top1": float(np.mean([r["nb_top1"] for r in R])),
            "nb_logloss": float(np.mean([r["nb_logloss"] for r in R])),
            "nb_ece": P.ece([r["nb_conf"] for r in R], [r["nb_top1"] for r in R]),
            "nb_entropy_bits_mean": float(np.mean([r["nb_entropy"] for r in R])),
        }
        if cov:
            s.update({
                "tvd_nb_exact_mean": float(np.mean([r["tvd_nb_exact"] for r in cov])),
                "tvd_nb_exact_p90": float(np.percentile([r["tvd_nb_exact"] for r in cov], 90)),
                "tvd_noise_floor_mean": float(np.mean([r["tvd_noise_floor"] for r in cov])),
                "logloss_exact_on_covered": float(np.mean([r["exact_logloss"] for r in cov])),
                "logloss_nb_on_covered": float(np.mean([r["nb_logloss"] for r in cov])),
                "exact_entropy_bits_mean": float(np.mean([r["exact_entropy"] for r in cov])),
            })
        jr = [r["js_nb_ref"] for r in R if "js_nb_ref" in r]
        if jr:
            s["js_nb_vs_reference_differential_mean"] = float(np.mean(jr))
        summary[name] = s

    prior_entropy = P.entropy_bits(np.bincount(train["path"], minlength=len(schema.paths)) / len(train["path"]))
    meta = {"seed": SEED, "n_train": int(len(train["path"])), "n_validate": int(len(val["path"])),
            "n_eval": int(len(idx)), "min_support": a.min_support, "min_rate": a.min_rate,
            "alpha": a.alpha, "levels": [l[0] for l in T.LEVELS],
            "marginal_prior_entropy_bits": prior_entropy,
            "max_entropy_bits": float(np.log2(len(schema.paths))),
            "questions_per_complaint": {"median": float(np.median(qs_sizes)),
                                        "min": int(qs_sizes.min()), "max": int(qs_sizes.max())}}
    json.dump({"meta": meta, "by_level": summary}, open(f"{a.out_dir}/step0_metrics.json", "w"), indent=2)
    with open(f"{a.out_dir}/step0_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({schema.codes[e]: v for e, v in qsets.items()}, open(f"{a.out_dir}/question_sets.json", "w"), indent=1)

    # report
    L = []
    L.append("# Step 0: ground-truth posterior feasibility\n")
    L.append(f"Training patients: {meta['n_train']:,}. Validation cases evaluated: {meta['n_eval']:,}. "
             f"Minimum support for an exact posterior: {a.min_support}.\n")
    L.append(f"Entropy of the marginal pathology distribution: {prior_entropy:.2f} bits "
             f"(uniform over {len(schema.paths)} would be {meta['max_entropy_bits']:.2f}).\n")
    L.append("| Level | Questions | Chars | Exact coverage | Median support | NB vs exact TVD (mean / p90 / noise floor) "
             "| Log loss exact / NB (covered) | NB top-1 | NB ECE | NB entropy (bits) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, s in summary.items():
        tv = (f"{s['tvd_nb_exact_mean']:.3f} / {s['tvd_nb_exact_p90']:.3f} / {s['tvd_noise_floor_mean']:.3f}"
              if "tvd_nb_exact_mean" in s else "n/a")
        ll = f"{s['logloss_exact_on_covered']:.3f} / {s['logloss_nb_on_covered']:.3f}" if "logloss_exact_on_covered" in s else "n/a"
        L.append(f"| {name} | {s['questions_median']:.0f} | {s['chars_median']:.0f} | {s['exact_coverage']:.1%} "
                 f"| {s['support_median']:.0f} | {tv} | {ll} | {s['nb_top1']:.1%} | {s['nb_ece']:.3f} "
                 f"| {s['nb_entropy_bits_mean']:.2f} |")
    full = summary[T.LEVELS[-1][0]]
    if "js_nb_vs_reference_differential_mean" in full:
        L.append(f"\nAt full information, mean JS divergence between naive Bayes and the DDXPlus reference "
                 f"differential: {full['js_nb_vs_reference_differential_mean']:.3f} nats.")
    L.append("\n## How to read this\n")
    L.append("- **Exact coverage** is the share of cases where enough training patients match the shown answers "
             "to count the posterior directly. Expect it to be high at the bottom levels and to fall as questions are added.")
    L.append("- **NB vs exact TVD** is the test of the naive Bayes engine where both exist. The noise floor is the "
             "TVD expected from counting noise alone; a mean near the floor means naive Bayes adds little bias "
             "and can stand in for counting where counting is too sparse.")
    L.append("- **NB ECE** checks calibration against the true pathology at every level, including those exact counting cannot reach.")
    L.append("- **NB entropy** traces how much uncertainty remains at each level: the information curve the models will be scored against.")
    open(f"{a.out_dir}/step0_report.md", "w").write("\n".join(L) + "\n")

    E = ["# Example renderings\n", "Each case at every level, with the top of the naive Bayes posterior.\n"]
    for i, levels, nb_, ex_, sch in examples:
        E.append(f"## Case val{i}: true pathology {sch.path_eng[sch.paths[val['path'][i]]]}\n")
        for lv in levels:
            pn = nb_.posterior(lv["obs"])
            pe, sup = ex_.posterior(lv["obs"])
            top = np.argsort(-pn)[:3]
            E.append(f"### {lv['level']} (support {sup})\n")
            E.append("```\n" + lv["text"] + "\n```")
            E.append("Naive Bayes top 3: " + "; ".join(f"{sch.path_eng[sch.paths[k]]} {pn[k]:.2f}" for k in top)
                     + (f". Exact top 3: " + "; ".join(f"{sch.path_eng[sch.paths[k]]} {pe[k]:.2f}"
                                                        for k in np.argsort(-pe)[:3]) if pe is not None else ".") + "\n")
    open(f"{a.out_dir}/step0_examples.md", "w").write("\n".join(E) + "\n")
    log(f"done; wrote report to {a.out_dir}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
