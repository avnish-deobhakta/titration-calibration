"""Build study cases: sampled from the DDXPlus test split, rendered at every
information level, with the ground-truth posterior attached.

Ground truth is fit on the training split only. Each case gets one seeded
order of its questions (shared by all levels, so levels are nested) and one
seeded order of the 49 answer options (shared by all levels and all models, so
option order cannot differ between conditions). Levels whose text is identical
within a case (a case with fewer questions than a level asks for) share one
prompt, so each distinct prompt is sent to each model once.

  python cases.py --evidences E --conditions C --train TRAIN --test TEST \
      --n-cases 30 --out cases_pilot.jsonl [--seed 20261101] [--exclude other_cases.jsonl]

Outputs:
  <out>            one row per case x level: text, prompt_id, truth vectors, entropy
  <out>.prompts    one row per distinct prompt: prompt_id, text, option order
  <out>.meta.json  option list, settings, and the hashes of the inputs
"""
import argparse
import hashlib
import json
import re

import numpy as np

import ddx
import posterior as P
import titration as T


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def option_order(keys, case_id, seed):
    h = int(hashlib.sha256(f"options:{seed}:{case_id}".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(h)
    return [keys[i] for i in rng.permutation(len(keys))]


def main():
    ap = argparse.ArgumentParser()
    for k in ("evidences", "conditions", "train", "test", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n-cases", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--min-support", type=int, default=100)
    ap.add_argument("--exclude", default=None, help="cases file whose case_ids must not be reused")
    ap.add_argument("--train-limit", type=int, default=None)
    a = ap.parse_args()

    schema = ddx.load_schema(a.evidences, a.conditions)
    train = ddx.encode_patients(schema, a.train, limit=a.train_limit)
    test = ddx.encode_patients(schema, a.test)
    print(f"train {len(train['path']):,}  test {len(test['path']):,}", flush=True)
    nb = P.NaiveBayes(schema).fit(train)
    ex = P.ExactPosterior(schema, train, min_support=a.min_support)
    qsets = T.question_sets(schema, train)

    keys = [slug(schema.path_eng[p]) for p in schema.paths]
    assert len(set(keys)) == len(keys), "option keys must be unique"
    names = {k: schema.path_eng[p] for k, p in zip(keys, schema.paths)}

    excluded = set()
    if a.exclude:
        excluded = {json.loads(l)["case_id"] for l in open(a.exclude)}
    rng = np.random.default_rng(a.seed)
    pool = [i for i in rng.permutation(len(test["path"])) if f"test{i}" not in excluded]
    chosen = pool[: a.n_cases]

    rows, prompts = [], {}
    for i in chosen:
        cid = f"test{i}"
        order = option_order(keys, cid, a.seed)
        levels = T.build_levels(schema, test["X"][i], test["sex"][i], test["band"][i],
                                test["init"][i], qsets, cid, a.seed)
        for lv in levels:
            pid = "p" + hashlib.sha256((cid + "\n" + lv["text"]).encode()).hexdigest()[:16]
            if pid not in prompts:
                prompts[pid] = {"prompt_id": pid, "case_id": cid, "text": lv["text"], "option_order": order}
            pn = nb.posterior(lv["obs"])
            pe, support = ex.posterior(lv["obs"])
            rows.append({
                "case_id": cid, "level": lv["level"], "prompt_id": pid,
                "n_questions": lv["n_questions"], "chars": len(lv["text"]),
                "true_dx": keys[int(test["path"][i])],
                "severity": schema.severity[schema.paths[int(test["path"][i])]],
                "truth_nb": [round(float(x), 8) for x in pn],
                "truth_exact": [round(float(x), 8) for x in pe] if pe is not None else None,
                "exact_support": int(support),
                "entropy_bits": P.entropy_bits(pn),
            })
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(a.out + ".prompts", "w") as f:
        for p in prompts.values():
            f.write(json.dumps(p) + "\n")

    def fsha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    meta = {"keys": keys, "names": names, "seed": a.seed, "n_cases": len(chosen),
            "levels": [l[0] for l in T.LEVELS], "min_support": a.min_support,
            "n_rows": len(rows), "n_prompts": len(prompts),
            "input_sha256": {k: fsha(getattr(a, k)) for k in ("evidences", "conditions", "train", "test")}}
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=2)
    dup = len(rows) - len(prompts)
    print(f"wrote {len(rows)} case-levels from {len(chosen)} cases; {len(prompts)} distinct prompts "
          f"({dup} levels identical to another level of the same case)")


if __name__ == "__main__":
    main()
