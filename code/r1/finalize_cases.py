"""Study 2: final case files (version r1). Applies the author-approved manual replacements of two generated options to
the s3 build and writes the case files the runs use. Nothing else changes: keys, option order, correct answers,
subsets and every other option stay as built.

  python finalize_cases.py --build-dir RUNS/study2_build_s3 --out-dir RUNS/study2_cases_final

Edits (2026-11-02; pre-registration Section 4.3): two generated options could overlap with the final diagnosis, so
they are replaced with clearly separate alternatives. Each replacement is tagged option_source "generated_edited".
"""
import argparse
import hashlib
import json
import os
import shutil

EDITS = [
    {"case_id": "mcr_test_PMC10626292", "final_diagnosis": "Drug-induced myopathy",
     "old": "Immune-mediated necrotizing myopathy", "new": "Inclusion body myositis",
     "reason": "statin-associated immune-mediated necrotizing myopathy is itself a drug-induced myopathy"},
    {"case_id": "mcr_test_PMC8904927", "final_diagnosis": "Hypersensitivity myocarditis",
     "old": "Myopericarditis", "new": "Giant cell myocarditis",
     "reason": "myopericarditis is broad enough to include the final diagnosis"},
]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    src = f"{a.build_dir}/test/cases_s2.jsonl"
    cases = [json.loads(l) for l in open(src)]
    by = {c["case_id"]: c for c in cases}
    log = []
    for e in EDITS:
        c = by.get(e["case_id"])
        if c is None or c["final_diagnosis"] != e["final_diagnosis"]:
            raise SystemExit(f"case {e['case_id']} not found or changed; stop and ask Claude")
        keys = [k for k, v in c["options"].items() if v == e["old"]]
        if len(keys) != 1 or c["option_source"][keys[0]] != "generated" or e["old"] not in c["generated_alternatives"]:
            raise SystemExit(f"option {e['old']!r} not found once as a generated option in {e['case_id']}; ask Claude")
        if any(v.lower() == e["new"].lower() for v in c["options"].values()):
            raise SystemExit(f"{e['new']!r} is already an option in {e['case_id']}; ask Claude")
        k = keys[0]
        c["options"][k] = e["new"]
        c["option_source"][k] = "generated_edited"
        c["generated_alternatives"] = [e["new"] if x == e["old"] else x for x in c["generated_alternatives"]]
        c["alternatives"] = [e["new"] if x == e["old"] else x for x in c["alternatives"]]
        c["manual_edits"] = c.get("manual_edits", []) + [{k2: e[k2] for k2 in ("old", "new", "reason")} | {"key": k}]
        log.append({**e, "key": k})
    os.makedirs(f"{a.out_dir}/test", exist_ok=True)
    os.makedirs(f"{a.out_dir}/pilot", exist_ok=True)
    with open(f"{a.out_dir}/test/cases_s2.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    shutil.copy(f"{a.build_dir}/pilot/cases_s2.jsonl", f"{a.out_dir}/pilot/cases_s2.jsonl")  # no generated options
    rec = {"source_build": os.path.basename(os.path.normpath(a.build_dir)),
           "source_sha256": {"test": sha(src), "pilot": sha(f"{a.build_dir}/pilot/cases_s2.jsonl")},
           "edits": log, "cases": len(cases),
           "output_sha256": {"test/cases_s2.jsonl": sha(f"{a.out_dir}/test/cases_s2.jsonl"),
                             "pilot/cases_s2.jsonl": sha(f"{a.out_dir}/pilot/cases_s2.jsonl")}}
    json.dump(rec, open(f"{a.out_dir}/final_cases_record.json", "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
