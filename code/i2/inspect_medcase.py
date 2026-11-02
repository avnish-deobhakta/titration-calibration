"""Inspect MedCaseReasoning for the sentence-by-sentence titration study (no model calls). Version i2.

i2 change from i1: the dataset has one config (default) with splits train, val and test, so the split is
passed as split=..., not as a config name.

For each split it reports: columns present; case counts; sentences per case_prompt (same splitter as the transfer
builder, t1); length in characters; how often the final diagnosis (or its main words) appears in the presentation;
how often the diagnostic reasoning names alternatives that were considered (a candidate source for each case's option
list); and a few full examples to read.

  python inspect_medcase.py --out-dir OUT [--split test] [--examples 6]
"""
import argparse
import collections
import json
import math
import os
import re

import numpy as np

ABBREV = ["Mr.", "Mrs.", "Ms.", "Dr.", "vs.", "e.g.", "i.e.", "approx.", "et al.", "Fig.", "No.", "St."]
STOP = {"of", "the", "and", "with", "a", "an", "in", "to", "due", "secondary", "acute", "chronic", "syndrome",
        "disease", "type", "left", "right", "primary", "infection", "associated", "related", "induced", "on", "by"}
DIFF_CUES = re.compile(r"\b(differential|ruled out|rule out|excluded|considered|less likely|unlikely|"
                       r"was not supported|argued against|versus|vs\.?|mimic|alternative)\b", re.I)


def sentences(text):
    t = text.strip()
    for i, a in enumerate(ABBREV):
        t = t.replace(a, a.replace(".", f"<D{i}>"))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(\[])", t)
    out = []
    for p in parts:
        for i, a in enumerate(ABBREV):
            p = p.replace(a.replace(".", f"<D{i}>"), a)
        if p.strip():
            out.append(p.strip())
    return out


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def leak(dx, prompt):
    """exact: the whole diagnosis string appears; words: every content word of the diagnosis appears."""
    d, p = " ".join(norm(dx)), " ".join(norm(prompt))
    exact = bool(d) and f" {d} " in f" {p} "
    words = [w for w in norm(dx) if w not in STOP and len(w) > 2]
    pw = set(norm(prompt))
    allw = bool(words) and all(w in pw for w in words)
    return exact, allw


def describe(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "min": float(v.min()), "max": float(v.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    from datasets import load_dataset
    ds = load_dataset("zou-lab/MedCaseReasoning", split=a.split)
    split = list(ds.keys())[0] if hasattr(ds, "keys") else None
    rows = ds[split] if split else ds
    cols = rows.column_names
    n_sent, n_char, exact, words, cue, dxs = [], [], 0, 0, 0, collections.Counter()
    for r in rows:
        s = sentences(r["case_prompt"])
        n_sent.append(len(s))
        n_char.append(len(r["case_prompt"]))
        e, w = leak(r["final_diagnosis"], r["case_prompt"])
        exact += e
        words += w
        cue += bool(DIFF_CUES.search(r.get("diagnostic_reasoning") or ""))
        dxs[" ".join(norm(r["final_diagnosis"]))] += 1
    N = len(n_sent)
    ns = np.array(n_sent)
    rep = {"dataset": "zou-lab/MedCaseReasoning", "split_loaded": split or a.split, "columns": cols, "cases": N,
           "sentences": describe(n_sent), "characters": describe(n_char),
           "cases_with_sentences": {k: int((ns >= k).sum()) for k in (4, 6, 8, 10, 15)},
           "diagnosis_in_presentation_exact": int(exact), "diagnosis_words_all_in_presentation": int(words),
           "reasoning_names_alternatives": int(cue), "distinct_diagnoses": len(dxs),
           "most_common_diagnoses": dxs.most_common(15)}
    L = [f"# MedCaseReasoning ({rep['split_loaded']} split): inspection\n",
         f"Columns: {', '.join(cols)}\n",
         f"Cases: {N}. Distinct final diagnoses: {len(dxs)}.\n",
         f"Sentences per presentation: median {rep['sentences']['median']:.0f} (10th to 90th percentile "
         f"{rep['sentences']['p10']:.0f} to {rep['sentences']['p90']:.0f}; range {rep['sentences']['min']:.0f} to "
         f"{rep['sentences']['max']:.0f}). Characters: median {rep['characters']['median']:.0f}.\n",
         "Cases with at least k sentences: " + ", ".join(f"{k}: {v}" for k, v in rep["cases_with_sentences"].items()) + "\n",
         f"Diagnosis string appears verbatim in the presentation: {exact} cases ({exact / N:.1%}). Every content word "
         f"of the diagnosis appears: {words} ({words / N:.1%}).\n",
         f"Reasoning names alternatives (differential, ruled out, considered, less likely and similar): {cue} "
         f"({cue / N:.1%}).\n",
         "Most common diagnoses: " + "; ".join(f"{d} ({c})" for d, c in rep["most_common_diagnoses"]) + "\n",
         "\n## Examples\n"]
    rng = np.random.default_rng(20261102)
    for i in rng.choice(N, size=min(a.examples, N), replace=False):
        r = rows[int(i)]
        s = sentences(r["case_prompt"])
        L += [f"### Case {int(i)} ({len(s)} sentences)\n", "**Presentation:**\n"]
        L += [f"{j + 1}. {x}" for j, x in enumerate(s)]
        L += [f"\n**Final diagnosis:** {r['final_diagnosis']}\n",
              "**Reasoning (first 1,500 characters):**\n", (r.get("diagnostic_reasoning") or "")[:1500] + "\n"]
        other = {k: str(r[k])[:200] for k in cols if k not in ("case_prompt", "final_diagnosis", "diagnostic_reasoning")}
        if other:
            L.append("Other fields: " + json.dumps(other) + "\n")
    open(f"{a.out_dir}/inspection.md", "w").write("\n".join(L) + "\n")
    json.dump(rep, open(f"{a.out_dir}/inspection.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
