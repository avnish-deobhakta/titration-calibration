"""Study 2 case builder (version s1). Pre-registration Sections 4.1 to 4.6. No calls to the models under test; the only
model call is option extraction by Claude Sonnet 5.5 (not under test).

  python build_study2.py --out-dir OUT --split test --n 300 --n-seq 100 --n-probe 100 [--mock] [--input FILE.jsonl]
  python build_study2.py --out-dir OUT --split val  --n 30  --n-seq 10  --n-probe 10          (pilot)

Procedure
  1. Load the split (Hugging Face zou-lab/MedCaseReasoning, or --input, a JSONL with the same columns, for testing).
  2. Pre-filter: at least 8 sentences (splitter of i1/i2) and the final diagnosis not verbatim in the presentation.
  3. Put the pre-filtered cases in a seeded random order (seed 20261102) and extract alternatives case by case in that
     order until N cases have at least 2 usable alternatives. Taking the first N eligible cases of a random order is a
     random draw of N from the eligible set, without extracting from every case.
  4. Usable alternatives: appear verbatim in diagnostic_reasoning (case-insensitive, whitespace-normalised); are not
     the final diagnosis or a synonym of it (same normalised string, one contains the other, or content-word overlap of
     0.6 or more); are not duplicates of each other (same rule); at most 6, in the extractor's order.
  5. Answer removed in a seeded 15% of the N cases (round(0.15 N)); "A diagnosis not listed here" is then correct.
  6. Options: final diagnosis (unless removed) and the alternatives in a seeded random order, keys A, B, C, ...;
     "A diagnosis not listed here" is always the last option.
  7. Steps: 0 (no sentences), 1, 2, 3, 4, 6, 8, and final (all sentences; step 8 is dropped when it equals final).
  8. Sequential subset (n-seq) and probe subset (n-probe): independent seeded draws from the N cases.

Outputs: cases_s2.jsonl, extraction_log.jsonl, review_sheet.csv (50 random cases, or all if fewer), build_report.md,
build_meta.json (counts, seeds, file hashes).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import clients2 as C2  # noqa: E402

SEED = 20261102
STEPS = [0, 1, 2, 3, 4, 6, 8]
MIN_SENT, MIN_ALT, MAX_ALT, REMOVE_FRAC, REVIEW_N = 8, 2, 6, 0.15, 50
ABBREV = ["Mr.", "Mrs.", "Ms.", "Dr.", "vs.", "e.g.", "i.e.", "approx.", "et al.", "Fig.", "No.", "St."]
STOP = {"of", "the", "and", "with", "a", "an", "in", "to", "due", "secondary", "acute", "chronic", "syndrome",
        "disease", "type", "left", "right", "primary", "infection", "associated", "related", "induced", "on", "by"}


def sentences(text):  # identical to i1/i2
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


def leak_exact(dx, prompt):
    d, p = " ".join(norm(dx)), " ".join(norm(prompt))
    return bool(d) and f" {d} " in f" {p} "


def content(s):
    return {w for w in norm(s) if w not in STOP and len(w) > 2}


def same_dx(a, b):
    na, nb = " ".join(norm(a)), " ".join(norm(b))
    if not na or not nb:
        return True
    if na == nb or f" {na} " in f" {nb} " or f" {nb} " in f" {na} ":
        return True
    ca, cb = content(a), content(b)
    return bool(ca and cb) and len(ca & cb) / len(ca | cb) >= 0.6


def verbatim(alt, reasoning):
    ws = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    return bool(ws(alt)) and ws(alt) in ws(reasoning)


def parse_list(text):
    m = re.findall(r"\[[\s\S]*?\]", text or "")
    for blob in reversed(m):
        try:
            v = json.loads(blob)
            if isinstance(v, list):
                return [str(x).strip() for x in v if isinstance(x, (str, int, float)) and str(x).strip()]
        except json.JSONDecodeError:
            continue
    return None


def filter_alts(cands, dx, reasoning):
    kept, dropped = [], []
    for c in cands:
        c = c.strip().strip(".;,")
        if not verbatim(c, reasoning):
            dropped.append((c, "not verbatim"))
        elif same_dx(c, dx):
            dropped.append((c, "same as final diagnosis"))
        elif any(same_dx(c, k) for k in kept):
            dropped.append((c, "duplicate"))
        elif len(kept) >= MAX_ALT:
            dropped.append((c, "over 6"))
        else:
            kept.append(c)
    return kept, dropped


def departure(presentation_sents, article):
    """Share of presentation sentences without a close match in the source article: a sentence is matched if some
    article sentence contains at least half of its content words (pre-registration 6.5, family effect)."""
    art = [content(x) for x in sentences(article or "")]
    art = [x for x in art if x]
    if not art:
        return None
    miss = 0
    for ps in presentation_sents:
        c = content(ps)
        if c and max(len(c & a) for a in art) / len(c) < 0.5:
            miss += 1
    return miss / len(presentation_sents)


def year_of(r):
    m = re.search(r"(19|20)\d\d", str(r.get("publication_date") or ""))
    return int(m.group(0)) if m else None


def load_rows(a):
    if a.input:
        return [json.loads(l) for l in open(a.input)]
    from datasets import load_dataset
    ds = load_dataset("zou-lab/MedCaseReasoning", split=a.split)
    return [dict(r) for r in ds]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--input")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-seq", type=int, default=100)
    ap.add_argument("--n-probe", type=int, default=100)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = load_rows(a)
    extract = C2.MockExtractor() if a.mock else C2.Extractor()

    pre = []
    n_short = n_leak = 0
    for i, r in enumerate(rows):
        s = sentences(r["case_prompt"])
        if len(s) < MIN_SENT:
            n_short += 1
        elif leak_exact(r["final_diagnosis"], r["case_prompt"]):
            n_leak += 1
        else:
            pre.append(i)
    rng = np.random.default_rng(SEED)
    order = [pre[j] for j in rng.permutation(len(pre))]

    # Resumable extraction log (so an interrupted Colab run does not pay twice).
    log_path = f"{a.out_dir}/extraction_log.jsonl"
    seen = {}
    if os.path.exists(log_path):
        for l in open(log_path):
            d = json.loads(l)
            seen[d["row"]] = d
    def do_extract(i):
        r = rows[i]
        text, meta = extract(r["final_diagnosis"], r.get("diagnostic_reasoning") or "")
        cands = parse_list(text)
        kept, dropped = filter_alts(cands or [], r["final_diagnosis"], r.get("diagnostic_reasoning") or "")
        return {"row": i, "pmcid": r.get("pmcid"), "raw": text, "parsed": cands is not None, "candidates": cands,
                "kept": kept, "dropped": dropped, "meta": meta, "eligible": len(kept) >= MIN_ALT}

    # Extraction runs in parallel chunks, but cases are taken strictly in the seeded order, so the result is the same
    # as one-at-a-time extraction (at most workers - 1 extra extractions at the end).
    import concurrent.futures as cf
    chosen, tok_in, tok_out, pos = [], 0, 0, 0
    with open(log_path, "a") as lf, cf.ThreadPoolExecutor(a.workers) as ex:
        while len(chosen) < a.n and pos < len(order):
            chunk = order[pos:pos + a.workers]
            pos += len(chunk)
            todo = [i for i in chunk if i not in seen]
            for d in ex.map(do_extract, todo):
                seen[d["row"]] = d
                lf.write(json.dumps(d) + "\n")
                lf.flush()
            for i in chunk:
                d = seen[i]
                tok_in += (d["meta"] or {}).get("input_tokens") or 0
                tok_out += (d["meta"] or {}).get("output_tokens") or 0
                if d["eligible"] and len(chosen) < a.n:
                    chosen.append((i, d))
    if len(chosen) < a.n:
        print(f"WARNING: only {len(chosen)} eligible cases found (wanted {a.n}).")
    N = len(chosen)

    rng_rm = np.random.default_rng(SEED + 1)
    removed = set(rng_rm.choice(N, size=int(round(REMOVE_FRAC * N)), replace=False).tolist())
    rng_seq = np.random.default_rng(SEED + 2)
    seq = set(rng_seq.choice(N, size=min(a.n_seq, N), replace=False).tolist())
    rng_pr = np.random.default_rng(SEED + 3)
    probe = set(rng_pr.choice(N, size=min(a.n_probe, N), replace=False).tolist())
    rng_opt = np.random.default_rng(SEED + 4)

    cases = []
    for j, (i, d) in enumerate(chosen):
        r = rows[i]
        s = sentences(r["case_prompt"])
        labels = ([] if j in removed else [r["final_diagnosis"]]) + d["kept"]
        labels = [labels[k] for k in rng_opt.permutation(len(labels))] + [C2.NOT_LISTED]
        keys = [chr(65 + k) for k in range(len(labels))]
        options = dict(zip(keys, labels))
        correct = keys[-1] if j in removed else keys[labels.index(r["final_diagnosis"])]
        steps = [k for k in STEPS if k < len(s)] + ["final"]
        texts = {str(k): " ".join(s[:len(s) if k == "final" else k]) for k in steps}
        cases.append({"case_id": f"mcr_{a.split}_{r.get('pmcid') or i}", "row": i, "split": a.split,
                      "pmcid": r.get("pmcid"), "title": r.get("title"), "journal": r.get("journal"),
                      "year": year_of(r), "n_sentences": len(s), "sentences": s,
                      "final_diagnosis": r["final_diagnosis"], "alternatives": d["kept"],
                      "answer_removed": j in removed, "options": options, "correct": correct,
                      "steps": [str(k) for k in steps], "texts": texts,
                      "sequential": j in seq, "probe": j in probe, "departure": departure(s, r.get("text"))})
    with open(f"{a.out_dir}/cases_s2.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")

    # Review sheet: 50 random cases (seeded), with the reasoning so the reviewer can check completeness.
    rng_rv = np.random.default_rng(SEED + 5)
    rv = sorted(rng_rv.choice(N, size=min(REVIEW_N, N), replace=False).tolist())
    with open(f"{a.out_dir}/review_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_no", "case_id", "final_diagnosis", "extracted_alternatives (kept)",
                    "dropped by filters (reason)", "diagnostic_reasoning",
                    "REVIEW: list acceptable? (yes / no)", "REVIEW: wrong items (not real alternatives, or synonyms)",
                    "REVIEW: important alternatives missing", "REVIEW: notes"])
        for n, j in enumerate(rv, 1):
            i, d = chosen[j]
            r = rows[i]
            w.writerow([n, cases[j]["case_id"], r["final_diagnosis"], " | ".join(d["kept"]),
                        " | ".join(f"{c} ({why})" for c, why in d["dropped"]), r.get("diagnostic_reasoning") or "",
                        "", "", "", ""])

    n_alt = np.array([len(c["alternatives"]) for c in cases]) if cases else np.array([0])
    n_steps = np.array([len(c["steps"]) for c in cases]) if cases else np.array([0])
    log = list(seen.values())
    drop_reasons = {}
    for d in log:
        for _, why in d["dropped"]:
            drop_reasons[why] = drop_reasons.get(why, 0) + 1
    rep = {"split": a.split, "rows": len(rows), "too_short": n_short, "diagnosis_verbatim": n_leak,
           "prefiltered": len(pre), "extraction_attempts": len(log), "unparseable_extractions": sum(not d["parsed"] for d in log),
           "ineligible_after_extraction": sum(not d["eligible"] for d in log), "cases": N, "answer_removed": len(removed),
           "sequential": len(seq), "probe": len(probe), "alternatives_per_case": {str(k): int((n_alt == k).sum()) for k in range(MIN_ALT, MAX_ALT + 1)},
           "options_per_case_mean": float(n_alt.mean() + 1 + 1 - len(removed) / max(N, 1)),
           "prompts_per_case": {str(k): int((n_steps == k).sum()) for k in sorted(set(n_steps.tolist()))},
           "independent_prompts_per_system": int(n_steps.sum()), "dropped_candidates": drop_reasons,
           "extractor": "mock" if a.mock else C2.EXTRACT_MODEL, "extractor_tokens": {"input": tok_in, "output": tok_out},
           "seed": SEED, "review_rows": len(rv)}
    L = [f"# Study 2 case build ({a.split} split)\n",
         f"Rows {rep['rows']}; fewer than {MIN_SENT} sentences {n_short}; diagnosis verbatim in presentation {n_leak}; "
         f"pre-filtered {len(pre)}.\n",
         f"Extraction ({rep['extractor']}): {rep['extraction_attempts']} cases tried in seeded random order, "
         f"{rep['unparseable_extractions']} unparseable, {rep['ineligible_after_extraction']} with fewer than {MIN_ALT} "
         f"usable alternatives. Candidates dropped: " + ", ".join(f"{k} {v}" for k, v in drop_reasons.items()) + ".\n",
         f"Cases built: {N} (answer removed {len(removed)}, sequential subset {len(seq)}, probe subset {len(probe)}).\n",
         "Alternatives per case: " + ", ".join(f"{k}: {v}" for k, v in rep["alternatives_per_case"].items()) + ".\n",
         "Prompts per case: " + ", ".join(f"{k}: {v}" for k, v in rep["prompts_per_case"].items()) +
         f"; {rep['independent_prompts_per_system']} independent prompts per system.\n",
         f"Extractor tokens: {tok_in:,} in, {tok_out:,} out.\n"]
    open(f"{a.out_dir}/build_report.md", "w").write("\n".join(L))
    rep["files"] = {fn: sha(f"{a.out_dir}/{fn}") for fn in ("cases_s2.jsonl", "review_sheet.csv", "extraction_log.jsonl")}
    rep["code"] = {fn: sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), fn)) for fn in ("build_study2.py", "clients2.py")}
    json.dump(rep, open(f"{a.out_dir}/build_meta.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
