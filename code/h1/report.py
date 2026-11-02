"""Pilot report: did the calls work, what did they cost, and a first look at the
curve. The pilot is for checking the machinery and estimating cost; it is not
analysed for hypotheses (its cases are excluded from the main study).

  python report.py --cases cases_pilot.jsonl --results results_pilot.jsonl --out report_pilot.md \
      [--full-cases 300]
"""
import argparse
import collections
import json

import numpy as np

# USD per million tokens (input, output). Output includes reasoning tokens.
PRICES = {"fable": (10.0, 50.0), "astra": (10.0, 50.0),
          "argon": (2.0, 10.0),           # introductory, through 30 Nov 2026
          "argon_dec": (4.0, 20.0)}       # from 1 Dec 2026
MIX = 0.01  # uniform mass mixed into every model distribution before log scores


def H(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full-cases", type=int, default=300)
    a = ap.parse_args()

    meta = json.load(open(a.cases + ".meta.json"))
    keys, levels = meta["keys"], meta["levels"]
    K = len(keys)
    rows = [json.loads(l) for l in open(a.cases)]
    res = [json.loads(l) for l in open(a.results)]
    latest = {}
    for r in res:  # keep the last successful record per (model, prompt), else the last attempt
        k = (r["model"], r["prompt_id"], r.get("arm", "main"), r.get("rep", 0))
        if r.get("ok") or k not in latest or not latest[k].get("ok"):
            latest[k] = r
    models = sorted({k[0] for k in latest})
    n_prompts = meta["n_prompts"]
    prompts_per_case = n_prompts / meta["n_cases"]

    L = ["# Pilot report\n",
         f"{meta['n_cases']} cases, {len(rows)} case-levels, {n_prompts} distinct prompts "
         f"({len(rows) - n_prompts} levels identical to another level of the same case).\n",
         "## Did the calls work?\n",
         "| Model | Resolved model | OK | Failed | Truncated | Missing keys (mean) | Percent scale | Median s | p90 s |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        R = [r for k, r in latest.items() if k[0] == m and k[2] == "main"]
        ok = [r for r in R if r.get("ok")]
        miss = [len((r.get("parse") or {}).get("missing_keys") or []) for r in ok]
        pct = sum(bool((r.get("parse") or {}).get("rescaled_percent")) for r in ok)
        secs = [r.get("seconds", 0) for r in R]
        resolved = collections.Counter(r.get("resolved_model") for r in ok).most_common(1)
        L.append(f"| {m} | {resolved[0][0] if resolved else 'n/a'} | {len(ok)} | {len(R) - len(ok)} "
                 f"| {sum(bool(r.get('truncated')) for r in R)} | {np.mean(miss) if miss else 0:.1f} | {pct} "
                 f"| {np.median(secs) if secs else 0:.0f} | {np.percentile(secs, 90) if secs else 0:.0f} |")
    errs = collections.Counter((r["model"], (r.get("error") or "")[:120]) for r in latest.values() if not r.get("ok"))
    if errs:
        L.append("\nFailure messages:\n")
        for (m, e), n in errs.most_common(10):
            L.append(f"- {m} ({n}x): {e}")

    L += ["\n## Tokens and cost\n",
          f"Projection assumes {a.full_cases} cases at {prompts_per_case:.1f} distinct prompts per case "
          f"(as in this pilot), one call per prompt per model.\n",
          "| Model | Input tok (mean) | Output tok (mean) | Reasoning tok (mean / p90) | $ per call | Pilot $ | Projected full $ |",
          "|---|---|---|---|---|---|---|"]
    total_pilot, total_full = 0.0, 0.0
    for m in models:
        ok = [r for k, r in latest.items() if k[0] == m and r.get("ok")]
        if m == "jev" or not ok:
            L.append(f"| {m} | n/a | n/a | n/a | see OpenRouter dashboard | | |")
            continue
        ti = np.mean([r.get("input_tokens") or 0 for r in ok])
        to = np.mean([r.get("output_tokens") or 0 for r in ok])
        rt = [r.get("reasoning_tokens") or 0 for r in ok]
        pin, pout = PRICES[m]
        per = (ti * pin + to * pout) / 1e6
        pilot = per * len(ok)
        full = per * a.full_cases * prompts_per_case
        total_pilot += pilot
        total_full += full
        extra = ""
        if m == "argon":
            pin2, pout2 = PRICES["argon_dec"]
            extra = f" (${(ti * pin2 + to * pout2) / 1e6 * a.full_cases * prompts_per_case:,.0f} after 30 Nov)"
        L.append(f"| {m} | {ti:,.0f} | {to:,.0f} | {np.mean(rt):,.0f} / {np.percentile(rt, 90):,.0f} "
                 f"| {per:.3f} | {pilot:,.2f} | {full:,.0f}{extra} |")
    L.append(f"\nLanguage models only: pilot ${total_pilot:,.2f}; projected full study ${total_full:,.0f} "
             f"(standard rates; batch pricing where available is about half).")

    # first look
    by_prompt = collections.defaultdict(dict)
    for (m, pid, arm, rep), r in latest.items():
        if arm == "main" and rep == 0 and r.get("ok"):
            by_prompt[pid][m] = np.array(r["probs"])
    L += ["\n## First look (pilot cases; not for inference)\n",
          "Truth is the naive Bayes posterior. KL is from truth to the model after mixing 1% uniform "
          "mass into the model. 'Conf' is the model's top probability; 'truth@top' is the true "
          "probability of the diagnosis the model ranked first. Conf above truth@top means overconfident.\n",
          "| Level | True entropy | " + " | ".join(f"{m}: entropy / KL / conf vs truth@top" for m in models) + " |",
          "|---|---|" + "---|" * len(models)]
    for lv in levels:
        R = [r for r in rows if r["level"] == lv]
        cells = []
        for m in models:
            ent, kls, conf, tat = [], [], [], []
            for r in R:
                q = by_prompt.get(r["prompt_id"], {}).get(m)
                if q is None:
                    continue
                t = np.array(r["truth_nb"])
                qm = (1 - MIX) * q + MIX / K
                ent.append(H(q))
                kls.append(float((t[t > 0] * np.log(t[t > 0] / qm[t > 0])).sum()))
                conf.append(q.max())
                tat.append(t[q.argmax()])
            cells.append(f"{np.mean(ent):.2f} / {np.mean(kls):.2f} / {np.mean(conf):.2f} vs {np.mean(tat):.2f}"
                         if ent else "n/a")
        L.append(f"| {lv} | {np.mean([r['entropy_bits'] for r in R]):.2f} | " + " | ".join(cells) + " |")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
