"""Transfer test case builder (exploratory, added after seeing the data). Version t1.

Builds case files in the format the h3 runner reads (cases.jsonl, .prompts, .meta.json), one set per dataset:

  Semigran-45 (physician-written vignettes; jev_bench/data/cases.csv, column full_vignette)
    S0_demographics   age and sex only
    S1_first          the vignette's first sentence
    S2_half           the first half of its sentences (rounded up)
    S3_full           the whole vignette
    Options: the 39 distinct reference diagnoses of the 45 cases. Levels that would repeat the previous level's
    text (short vignettes) are kept as rows but share its prompt, so no call is duplicated.

  Zandi ophthalmic complaints (jev_bench/data/zandi_cases.csv; 40 diagnoses, each written with 3 and with 5
  descriptors)
    Z0_none           no patient information (the model's prior over the options)
    Z3_descriptors    the 3-descriptor complaint
    Z5_descriptors    the 5-descriptor complaint
    Options: the 40 published labels.

Option order is a seeded random permutation per case, as in the main study. Each row carries true_dx; there is no
probability truth for these datasets, so the analysis (transfer.py) scores against the reference diagnosis.

  python build_transfer.py --semigran cases.csv --zandi zandi_cases.csv --zandi-options zandi_options.json \
      --out-dir DIR [--seed 20261101]
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re

import numpy as np

SEMIGRAN_NAMES = {
    "acute_liver_failure": "Acute liver failure (acetaminophen toxicity)", "appendicitis": "Appendicitis",
    "asthma": "Asthma exacerbation", "copd_flare": "COPD exacerbation", "deep_vein_thrombosis": "Deep vein thrombosis",
    "heart_attack": "Acute myocardial infarction", "hemolytic_uremic_syndrome": "Hemolytic uremic syndrome",
    "kidney_stones": "Kidney stone", "malaria": "Malaria", "meningitis": "Meningitis", "pneumonia": "Pneumonia",
    "pulmonary_embolism": "Pulmonary embolism", "rocky_mountain_spotted_fever": "Rocky Mountain spotted fever",
    "stroke": "Stroke", "tetanus": "Tetanus", "acute_otitis_media": "Acute otitis media",
    "acute_pharyngitis": "Acute pharyngitis", "acute_sinusitis": "Acute sinusitis", "back_pain": "Low back pain",
    "cellulitis": "Cellulitis", "influenza": "Influenza", "mononucleosis": "Infectious mononucleosis",
    "peptic_ulcer_disease": "Peptic ulcer disease", "salmonella": "Salmonella gastroenteritis",
    "shingles": "Shingles (herpes zoster)", "urinary_tract_infection": "Urinary tract infection",
    "vertigo": "Benign paroxysmal positional vertigo", "acute_bronchitis": "Acute bronchitis",
    "acute_conjunctivitis": "Acute conjunctivitis", "allergic_rhinitis": "Allergic rhinitis",
    "bee_sting_without_anaphylaxis": "Bee sting without anaphylaxis", "canker_sore": "Canker sore (aphthous ulcer)",
    "candidal_yeast_infection": "Vaginal yeast infection", "constipation": "Constipation", "eczema": "Eczema",
    "stye": "Stye (hordeolum)", "viral_upper_respiratory_illness": "Viral upper respiratory infection",
    "vomiting": "Viral gastroenteritis / vomiting illness",
}
ABBREV = ["Mr.", "Mrs.", "Ms.", "Dr.", "vs.", "e.g.", "i.e.", "approx."]


def sentences(text):
    t = text.strip()
    for i, a in enumerate(ABBREV):
        t = t.replace(a, a.replace(".", f"<D{i}>"))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(])", t)
    out = []
    for p in parts:
        for i, a in enumerate(ABBREV):
            p = p.replace(a.replace(".", f"<D{i}>"), a)
        if p.strip():
            out.append(p.strip())
    return out


def demographics(condensed):
    m = re.match(r"\s*(\d+)\s*(y/o|yo|mo|months?|years?)\s*([mf])", condensed, re.I)
    if not m:
        return None
    n, unit, sex = int(m.group(1)), m.group(2).lower(), m.group(3).lower()
    age = f"{n} months" if unit.startswith("mo") else f"{n} years"
    return f"Patient: {'female' if sex == 'f' else 'male'}, age {age}."


def option_order(keys, case_id, seed):
    h = int(hashlib.sha256(f"{seed}:opt:{case_id}".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(h)
    return [keys[i] for i in rng.permutation(len(keys))]


def write(out_dir, name, rows, prompts, keys, names, seed, extra):
    base = f"{out_dir}/cases_{name}.jsonl"
    with open(base, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(base + ".prompts", "w") as f:
        for p in prompts.values():
            f.write(json.dumps(p) + "\n")
    meta = {"keys": keys, "names": names, "seed": seed, "dataset": name, "n_cases": len({r["case_id"] for r in rows}),
            "n_prompts": len(prompts), "levels": list(dict.fromkeys(r["level"] for r in rows)), **extra}
    json.dump(meta, open(base + ".meta.json", "w"), indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semigran", required=True)
    ap.add_argument("--zandi", required=True)
    ap.add_argument("--zandi-options", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261101)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pid = lambda cid, text: "p" + hashlib.sha256((cid + "\n" + text).encode()).hexdigest()[:16]

    # ---- Semigran
    sg = [r for r in csv.DictReader(open(a.semigran, encoding="utf-8")) if r["dataset"] == "semigran45"]
    keys = sorted({r["true_dx"] for r in sg})
    missing = [k for k in keys if k not in SEMIGRAN_NAMES]
    if missing:
        raise SystemExit(f"no display name for Semigran diagnoses: {missing}")
    names = {k: SEMIGRAN_NAMES[k] for k in keys}
    rows, prompts, skipped = [], {}, []
    for r in sg:
        cid = r["case_id"]
        demo = demographics(r["text"])
        sents = sentences(r["full_vignette"])
        if demo is None or not sents:
            skipped.append(cid)
            continue
        levels = [("S0_demographics", demo + "\nNo other information is available."),
                  ("S1_first", sents[0]),
                  ("S2_half", " ".join(sents[: math.ceil(len(sents) / 2)])),
                  ("S3_full", " ".join(sents))]
        order = option_order(keys, cid, a.seed)
        for lv, text in levels:
            p = pid(cid, text)
            prompts.setdefault(p, {"prompt_id": p, "case_id": cid, "text": text, "option_order": order})
            rows.append({"case_id": cid, "level": lv, "prompt_id": p, "true_dx": r["true_dx"],
                         "triage": r.get("triage_gold"), "n_sentences": len(sents), "chars": len(text)})
    m1 = write(a.out_dir, "semigran", rows, prompts, keys, names, a.seed, {"skipped": skipped})

    # ---- Zandi
    opts = json.load(open(a.zandi_options, encoding="utf-8"))["zandi80"]["options"]
    keys = sorted(opts)
    zd = list(csv.DictReader(open(a.zandi, encoding="utf-8")))
    by_pair = {}
    for r in zd:
        by_pair.setdefault(r["pair_id"], {})[r["descriptors"]] = r
    rows, prompts = [], {}
    for pair, d in sorted(by_pair.items()):
        if set(d) != {"3", "5"} or d["3"]["true_dx"] != d["5"]["true_dx"]:
            raise SystemExit(f"Zandi pair {pair} is incomplete or inconsistent")
        dx = d["3"]["true_dx"]
        if dx not in opts:
            raise SystemExit(f"Zandi diagnosis {dx} not among the options")
        order = option_order(keys, pair, a.seed)
        for lv, text in (("Z0_none", "No information about the patient is available."),
                         ("Z3_descriptors", f'The patient says: "{d["3"]["text"]}"'),
                         ("Z5_descriptors", f'The patient says: "{d["5"]["text"]}"')):
            p = pid(pair, text)
            prompts.setdefault(p, {"prompt_id": p, "case_id": pair, "text": text, "option_order": order})
            rows.append({"case_id": pair, "level": lv, "prompt_id": p, "true_dx": dx,
                         "triage": d["3"].get("triage_gold"), "subspecialty": d["3"].get("subspecialty"),
                         "chars": len(text)})
    m2 = write(a.out_dir, "zandi", rows, prompts, keys, opts, a.seed, {})
    for m in (m1, m2):
        print(f"{m['dataset']}: {m['n_cases']} cases, {m['n_prompts']} distinct prompts, {len(m['keys'])} options, "
              f"levels {m['levels']}" + (f"; skipped {m['skipped']}" if m.get("skipped") else ""))


if __name__ == "__main__":
    main()
