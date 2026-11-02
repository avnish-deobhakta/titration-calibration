"""Network truth for every case-level (pre-registered sensitivity analysis 1).

Rebuilds each case's information levels exactly as cases.py did, scores them with
the Step 0b network (code b1), and writes one line per case-level:
{"case_id", "level", "truth_net"}. Two checks guard the rebuild:
  * the naive Bayes posterior recomputed from each rebuilt observation must match
    the truth_nb stored in the cases file (max abs difference reported; must be < 1e-6);
  * the network's input width must equal the width of the saved weights.

The schema registries (answer values, multi-choice answer sets) are filled in the
same order as Step 0b (train, then validate) so the input layout matches.

  python add_net_truth.py --evidences E --conditions C --train TRAIN --validate VAL \
      --test TEST --cases cases.jsonl --net step0b_net.pt --metrics step0b_metrics.json \
      --out cases.jsonl.net.jsonl
"""
import argparse
import json

import numpy as np
import torch

import ddx
import posterior as P
import step0b as B
import titration as T


def main():
    ap = argparse.ArgumentParser()
    for k in ("evidences", "conditions", "train", "validate", "test", "cases", "net", "metrics", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--train-limit", type=int, default=None)
    a = ap.parse_args()

    meta = json.load(open(a.cases + ".meta.json"))
    rows = [json.loads(l) for l in open(a.cases)]
    schema = ddx.load_schema(a.evidences, a.conditions)
    train = ddx.encode_patients(schema, a.train, limit=a.train_limit)
    ddx.encode_patients(schema, a.validate)  # fills the registries in Step 0b's order
    enc = B.Encoder(schema)
    test = ddx.encode_patients(schema, a.test)
    state = torch.load(a.net, map_location="cpu")
    width = state["f.0.weight"].shape[1]
    if enc.dim != width:
        raise SystemExit(f"input width {enc.dim} does not match the saved network ({width}); stopping")
    enc = B.Encoder(schema)  # rebuilt so multi-choice sets first seen in the test split are encoded correctly
    if enc.dim != width:
        raise SystemExit(f"test split adds answer values unseen in training ({enc.dim} vs {width}); stopping")
    K = len(schema.paths)
    net = B.Net(width, K)
    net.load_state_dict(state)
    net.to(B.DEV)
    temp = json.load(open(a.metrics))["meta"].get("temperature", 1.0)
    nb = P.NaiveBayes(schema).fit(train)
    qsets = T.question_sets(schema, train)
    print(f"network loaded (input {width}, temperature {temp}); {len(rows)} case-levels", flush=True)

    by_case = {}
    for r in rows:
        by_case.setdefault(r["case_id"], {})[r["level"]] = r
    out, F, worst = [], [], 0.0
    for cid, levels in by_case.items():
        i = int(cid.replace("test", ""))
        built = T.build_levels(schema, test["X"][i], test["sex"][i], test["band"][i], test["init"][i],
                               qsets, cid, meta["seed"])
        for lv in built:
            r = levels[lv["level"]]
            worst = max(worst, float(np.abs(nb.posterior(lv["obs"]) - np.array(r["truth_nb"])).max()))
            F.append(enc.encode_obs(lv["obs"], test["X"][i]))
            out.append((cid, lv["level"]))
    if worst > 1e-6:
        raise SystemExit(f"rebuilt observations do not reproduce the stored truth (max diff {worst:.2e}); stopping")
    probs = B.predict(net, np.concatenate(F), temp)
    with open(a.out, "w") as f:
        for (cid, lv), p in zip(out, probs):
            f.write(json.dumps({"case_id": cid, "level": lv, "truth_net": [round(float(x), 8) for x in p]}) + "\n")
    print(f"wrote {len(out)} network truths; rebuild check passed (max naive Bayes difference {worst:.1e})")


if __name__ == "__main__":
    main()
