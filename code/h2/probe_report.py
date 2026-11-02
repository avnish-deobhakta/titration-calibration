"""Effort probe report: what high effort costs, compared with medium on the same
prompts, and what a high-effort arm would cost before it is run.

  python probe_report.py --cases cases_pilot.jsonl --probe results_probe.jsonl --probe-arm effort_high \
      --baseline results_pilot.jsonl --baseline-arm main --arm-cases 50 --out probe_report.md
"""
import argparse
import collections
import json

import numpy as np

import clients

MIX = 0.01


def latest(path, arm):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("arm", "main") != arm:
            continue
        k = (r["model"], r["prompt_id"])
        if r.get("ok") or k not in out or not out[k].get("ok"):
            out[k] = r
    return out


def stats(x):
    x = np.asarray([v or 0 for v in x], float)
    return (x.mean(), np.percentile(x, 90), x.max()) if len(x) else (0, 0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--probe-arm", default="effort_high")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--baseline-arm", default="main")
    ap.add_argument("--arm-cases", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = json.load(open(a.cases + ".meta.json"))
    K = len(meta["keys"])
    rows = [json.loads(l) for l in open(a.cases)]
    truth = {r["prompt_id"]: np.array(r["truth_nb"]) for r in rows}
    ppc = meta["n_prompts"] / meta["n_cases"]
    hi, med = latest(a.probe, a.probe_arm), latest(a.baseline, a.baseline_arm)
    models = sorted({m for m, _ in hi})
    n_arm_calls = a.arm_cases * ppc

    L = ["# High-effort probe\n",
         f"Each model got the same prompts at high effort that it already answered at medium in the pilot, "
         f"spread across all levels. Hard cap per call: {clients.MAX_OUT:,} output tokens; timeout {clients.TIMEOUT} s.\n",
         "## Did it work, and how close to the limits?\n",
         "| Model | Effort recorded | OK | Failed | Truncated | Output tokens max (% of cap) | Seconds median / p90 / max |",
         "|---|---|---|---|---|---|---|"]
    for m in models:
        R = [r for (mm, _), r in hi.items() if mm == m]
        ok = [r for r in R if r.get("ok")]
        eff = collections.Counter(r.get("effort") for r in R).most_common(1)[0][0]
        omax = max([r.get("output_tokens") or 0 for r in R] or [0])
        sec = stats([r.get("seconds") for r in R])
        L.append(f"| {m} | {eff} | {len(ok)} | {len(R) - len(ok)} | {sum(bool(r.get('truncated')) for r in R)} "
                 f"| {omax:,} ({omax / clients.MAX_OUT:.0%}) | {np.median([r.get('seconds') or 0 for r in R]):.0f} "
                 f"/ {sec[1]:.0f} / {sec[2]:.0f} |")
    errs = collections.Counter((r["model"], (r.get("error") or "")[:150]) for r in hi.values() if not r.get("ok"))
    for (m, e), n in errs.most_common(8):
        L.append(f"- {m} ({n}x): {e}")

    L += ["\n## Tokens: high vs medium on the same prompts\n",
          "| Model | Prompts paired | Reasoning medium (mean / p90 / max) | Reasoning high (mean / p90 / max) "
          "| Output high (mean / p90 / max) | Cost ratio high / medium |",
          "|---|---|---|---|---|---|"]
    proj = {}
    for m in models:
        pairs = [(med[(m, p)], r) for (mm, p), r in hi.items() if mm == m and r.get("ok") and med.get((m, p), {}).get("ok")]
        if not pairs:
            L.append(f"| {m} | 0 | | | | |")
            continue
        rm = stats([x.get("reasoning_tokens") for x, _ in pairs])
        rh = stats([y.get("reasoning_tokens") for _, y in pairs])
        oh = stats([y.get("output_tokens") for _, y in pairs])
        cm = [clients.cost_usd(m, x.get("input_tokens"), x.get("output_tokens")) for x, _ in pairs]
        ch = [clients.cost_usd(m, y.get("input_tokens"), y.get("output_tokens")) for _, y in pairs]
        proj[m] = (np.mean(ch), np.percentile(ch, 90), max(ch))
        L.append(f"| {m} | {len(pairs)} | {rm[0]:,.0f} / {rm[1]:,.0f} / {rm[2]:,.0f} | {rh[0]:,.0f} / {rh[1]:,.0f} / {rh[2]:,.0f} "
                 f"| {oh[0]:,.0f} / {oh[1]:,.0f} / {oh[2]:,.0f} | {np.sum(ch) / max(np.sum(cm), 1e-12):.1f}x |")

    L += [f"\n## Projected cost of a high-effort arm: {a.arm_cases} cases, about {n_arm_calls:.0f} calls per model\n",
          "'Expected' uses the probe's mean cost per call; 'pessimistic' assumes every call costs what the "
          "probe's 90th percentile call cost; 'ceiling' assumes every call uses the full token cap.\n",
          "| Model | $ per call (mean / p90 / max) | Expected | Pessimistic | Ceiling |",
          "|---|---|---|---|---|"]
    tot = np.zeros(3)
    for m, (mean, p90, mx) in proj.items():
        ceil = clients.cost_usd(m, 1500, clients.MAX_OUT) * n_arm_calls
        row = np.array([mean * n_arm_calls, p90 * n_arm_calls, ceil])
        tot += row
        L.append(f"| {m} | {mean:.3f} / {p90:.3f} / {mx:.3f} | ${row[0]:,.0f} | ${row[1]:,.0f} | ${row[2]:,.0f} |")
    L.append(f"| **Total** | | **${tot[0]:,.0f}** | **${tot[1]:,.0f}** | ${tot[2]:,.0f} |")
    L.append(f"\nSuggested spending limit for the arm: ${np.ceil(tot[1] * 1.25 / 10) * 10:,.0f} "
             "(pessimistic plus 25%). The runner stops starting calls at the limit, so the ceiling cannot be reached.")

    L += ["\n## First look at calibration (tiny sample; direction only)\n",
          "KL from the naive Bayes truth to the model (1% uniform mixed in), same prompts at each effort.\n",
          "| Model | KL medium | KL high | Entropy medium / high (bits) |", "|---|---|---|---|"]
    for m in models:
        pairs = [(med[(m, p)], r, p) for (mm, p), r in hi.items() if mm == m and r.get("ok") and med.get((m, p), {}).get("ok")]
        if not pairs:
            continue
        def kl(q, t):
            q = (1 - MIX) * np.array(q) + MIX / K
            nz = t > 0
            return float((t[nz] * np.log(t[nz] / q[nz])).sum())
        def H(q):
            q = np.array(q); q = q[q > 0]
            return float(-(q * np.log2(q)).sum())
        km = np.mean([kl(x["probs"], truth[p]) for x, _, p in pairs])
        kh = np.mean([kl(y["probs"], truth[p]) for _, y, p in pairs])
        L.append(f"| {m} | {km:.2f} | {kh:.2f} | {np.mean([H(x['probs']) for x, _, _ in pairs]):.2f} / "
                 f"{np.mean([H(y['probs']) for _, y, _ in pairs]):.2f} |")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
