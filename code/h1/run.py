"""Resumable, concurrent runner. Sends every distinct prompt to every model once
and appends one JSON line per call to the results file. Rerunning the same
command skips calls that already succeeded, so an interrupted run just resumes.

  python run.py --cases cases_pilot.jsonl --models fable,astra,argon,jev \
      --out results_pilot.jsonl [--workers 6] [--limit N] [--mock]
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import threading
import time
import traceback

import clients

HARNESS = "h1"


def load_done(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("ok"):
                done.add((r["model"], r["prompt_id"], r.get("arm", "main"), r.get("rep", 0)))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="main")
    ap.add_argument("--reps", type=int, default=1, help="repeats of each prompt (noise subset)")
    ap.add_argument("--workers", type=int, default=6, help="concurrent calls per model")
    ap.add_argument("--limit", type=int, default=None, help="at most this many prompts (testing)")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    meta = json.load(open(a.cases + ".meta.json"))
    names = meta["names"]
    prompts = [json.loads(l) for l in open(a.cases + ".prompts")]
    if a.limit:
        prompts = prompts[: a.limit]
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    done = load_done(a.out)
    lock = threading.Lock()
    out = open(a.out, "a")

    def work(client, p, rep):
        options = {k: names[k] for k in p["option_order"]}
        t0 = time.time()
        rec = {"harness": HARNESS, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "model": client.name, "requested_model": client.model, "prompt_id": p["prompt_id"],
               "case_id": p["case_id"], "arm": a.arm, "rep": rep}
        try:
            probs, m = client.classify(p["text"], options)
            rec.update({"ok": probs is not None,
                        "probs": [round(float(probs[k]), 8) for k in meta["keys"]] if probs else None,
                        **{k: v for k, v in m.items() if k != "raw"}})
            if client.name == "jev":
                rec["raw"] = m.get("raw")
            if probs is None:
                rec["error"] = "unparseable"
        except Exception as e:
            rec.update({"ok": False, "error": f"{type(e).__name__}: {e}"[:1000],
                        "traceback": traceback.format_exc()[-1500:]})
        rec["seconds"] = round(time.time() - t0, 2)
        with lock:
            out.write(json.dumps(rec) + "\n")
            out.flush()
        return rec

    # all models run at the same time, each with its own pool of workers
    pools, futs, stats = [], {}, {}
    t0 = time.time()
    for name in models:
        client = clients.MockClient() if a.mock else clients.get_client(name)
        if a.mock:
            client.name = name
        todo = [(p, r) for p in prompts for r in range(a.reps)
                if (name, p["prompt_id"], a.arm, r) not in done]
        print(f"{name}: {len(todo)} calls to make ({len(prompts) * a.reps - len(todo)} already done)", flush=True)
        stats[name] = {"total": len(todo), "done": 0, "failed": 0}
        if not todo:
            continue
        ex = cf.ThreadPoolExecutor(max_workers=2 if name == "jev" else a.workers)
        pools.append(ex)
        for p, r in todo:
            futs[ex.submit(work, client, p, r)] = name
    for f in cf.as_completed(futs):
        name, r = futs[f], f.result()
        s = stats[name]
        s["done"] += 1
        s["failed"] += not r["ok"]
        if not r["ok"] and s["failed"] <= 3:
            print(f"  {name} failure: {r.get('error', '')[:300]}", flush=True)
        if s["done"] % 25 == 0 or s["done"] == s["total"]:
            print(f"  {name}: {s['done']}/{s['total']} done, {s['failed']} failed, {time.time() - t0:.0f}s", flush=True)
    for ex in pools:
        ex.shutdown()
    out.close()
    failed = {k: v["failed"] for k, v in stats.items() if v["failed"]}
    print("finished." + (f" Failures (rerun the same command to retry): {failed}" if failed else " No failures."))


if __name__ == "__main__":
    main()
