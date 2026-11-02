"""Synthetic DDXPlus-format population for testing the pipeline end to end.

Same file formats as the DDXPlus release, with a known generator: pathology
from (sex, age); symptoms independent given pathology; a pain question with an
intensity scale and a multi-choice location; a categorical travel antecedent;
chief complaint drawn at random from the patient's positive symptoms (as in
DDXPlus, which makes naive Bayes approximate rather than exact).

  python synth.py --out-dir synth --n-train 300000 --n-validate 20000
"""
import argparse
import csv
import json
import os

import numpy as np

N_SYM, N_PATH = 20, 12
# 70 locations, more than a 64-bit mask can hold, as in DDXPlus pain location
LOCS = ["chest", "back", "belly", "head", "arm", "leg"] + [f"site {i}" for i in range(64)]


def build(seed=7):
    rng = np.random.default_rng(seed)
    ev = {}
    for s in range(N_SYM):
        c = f"E_{s}"
        ev[c] = {"name": c, "code_question": c, "question_en": f"Do you have symptom {s}?",
                 "data_type": "B", "possible-values": [], "default_value": 0, "value_meaning": {}}
    ev["E_50"] = {"name": "E_50", "code_question": "E_50", "question_en": "Do you have pain somewhere?",
                  "data_type": "B", "possible-values": [], "default_value": 0, "value_meaning": {}}
    ev["E_51"] = {"name": "E_51", "code_question": "E_50", "question_en": "How intense is the pain?",
                  "data_type": "C", "possible-values": list(range(11)), "default_value": 0, "value_meaning": {}}
    ev["E_52"] = {"name": "E_52", "code_question": "E_50", "question_en": "Where is the pain located?",
                  "data_type": "M", "possible-values": [f"V_{i}" for i in range(len(LOCS))], "default_value": "",
                  "value_meaning": {f"V_{i}": {"en": l, "fr": l} for i, l in enumerate(LOCS)}}
    ev["E_60"] = {"name": "E_60", "code_question": "E_60", "question_en": "Have you traveled out of the country recently?",
                  "data_type": "C", "possible-values": ["N", "V_a", "V_b"], "default_value": "N",
                  "value_meaning": {"N": {"en": "N"}, "V_a": {"en": "Africa"}, "V_b": {"en": "Asia"}}}
    paths = [f"Disease {chr(65 + k)}" for k in range(N_PATH)]
    sym_p = np.where(rng.random((N_PATH, N_SYM)) < 0.35, rng.uniform(0.2, 0.9, (N_PATH, N_SYM)), 0.0)
    pain_p = rng.uniform(0.05, 0.9, N_PATH)
    pain_int = rng.dirichlet(np.ones(11) * 0.7, N_PATH)
    loc_p = np.where(rng.random((N_PATH, len(LOCS))) < 0.06, rng.uniform(0.3, 0.9, (N_PATH, len(LOCS))), 0.002)
    trav = rng.dirichlet([8, 1, 1], N_PATH)
    base = rng.dirichlet(np.ones(N_PATH))
    sex_eff = rng.normal(0, 0.8, N_PATH)
    age_eff = rng.normal(0, 0.03, N_PATH)
    cond = {p: {"condition_name": p, "cond-name-eng": p, "symptoms": {}, "antecedents": {},
                "severity": int(rng.integers(1, 6))} for p in paths}
    return dict(rng=rng, ev=ev, paths=paths, sym_p=sym_p, pain_p=pain_p, pain_int=pain_int,
                loc_p=loc_p, trav=trav, base=base, sex_eff=sex_eff, age_eff=age_eff, cond=cond)


def sample(g, n, rng):
    out = []
    while len(out) < n:
        sex = int(rng.random() < 0.5)
        age = int(rng.integers(1, 90))
        lp = np.log(g["base"]) + g["sex_eff"] * (1 if sex else -1) + g["age_eff"] * (age - 45)
        p = np.exp(lp - lp.max()); p /= p.sum()
        k = int(rng.choice(N_PATH, p=p))
        evs, pos = [], []
        for s in range(N_SYM):
            if rng.random() < g["sym_p"][k, s]:
                evs.append(f"E_{s}"); pos.append(f"E_{s}")
        if rng.random() < g["pain_p"][k]:
            evs.append("E_50"); pos.append("E_50")
            evs.append(f"E_51_@_{rng.choice(11, p=g['pain_int'][k])}")
            for i in range(len(LOCS)):
                if rng.random() < g["loc_p"][k, i]:
                    evs.append(f"E_52_@_V_{i}")
        t = rng.choice(3, p=g["trav"][k])
        evs.append("E_60_@_" + ["N", "V_a", "V_b"][t])
        if not pos:
            continue
        init = pos[rng.integers(len(pos))]
        out.append({"AGE": age, "DIFFERENTIAL_DIAGNOSIS": str([[g["paths"][k], 1.0]]), "SEX": "F" if sex else "M",
                    "PATHOLOGY": g["paths"][k], "EVIDENCES": str(evs), "INITIAL_EVIDENCE": init})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-train", type=int, default=300000)
    ap.add_argument("--n-validate", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    g = build()
    json.dump(g["ev"], open(f"{a.out_dir}/release_evidences.json", "w"))
    json.dump(g["cond"], open(f"{a.out_dir}/release_conditions.json", "w"))
    for name, n in (("train", a.n_train), ("validate", a.n_validate)):
        rows = sample(g, n, g["rng"])
        with open(f"{a.out_dir}/release_{name}_patients.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    print("wrote synthetic release to", a.out_dir)


if __name__ == "__main__":
    main()
