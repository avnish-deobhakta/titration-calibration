"""Resumable, concurrent runner (harness h3). Sends each selected prompt to each
model and appends one JSON line per call to the results file. Rerunning the same
command skips calls that already succeeded, so an interrupted run just resumes.

  python run.py --cases cases.jsonl --models fable,astra,argon,jev --out results.jsonl
      [--effort medium|high] [--arm main] [--max-usd 150] [--workers 6]
      [--levels L1_chief_complaint,L2_plus1] [--n-cases 50] [--per-level 2] [--limit N] [--mock]

h2 changes from h1:
  --effort    reasoning effort for the language models (recorded in every line).
  --max-usd   spending limit for this arm and results file, counting calls already
              in the file. Once reached, no new call starts; calls already running
              finish (so the overshoot is at most one call per worker). Rerun with a
              higher limit to continue where it stopped.
  --n-cases   only the first N cases of the cases file (for a sub-study arm).
  --per-level probe selection: this many prompts per level per model, each from a
              different case where possible, so every level is represented.

h3 changes from h2 (pre-registered rules):
  Retry once: a call that comes back truncated at the token cap or unparseable is
              retried once. Both attempts are logged (attempt 1 and 2). After two
              such failures the call is final and later reruns do not try it again.
              Transient errors (rate limits, server errors) are retried inside the
              client and, if they still fail, may be retried by rerunning.
  --stated-base-rates
              adds the DDXPlus base rates for the patient's sex and age band (the
              naive Bayes prior, i.e. the truth at the demographics-only level) to
              the patient information, in the case's option order.
  --cases-from / --cases-to
              select main-study cases by position (1-based, inclusive), e.g. 51 to
              100 for the stated-base-rate arm.
"""
import argparse
import collections
import concurrent.futures as cf
import datetime
import json
import os
import threading
import time
import traceback

import clients

HARNESS = "h3"
MAX_TERMINAL = 2  # attempts allowed for truncated or unparseable calls (one retry)


def terminal(r):
    """A non-transient failure: the model answered but ran out of tokens or gave no usable JSON."""
    return (not r.get("ok")) and (bool(r.get("truncated")) or r.get("error") == "unparseable")


def load_results(path, arm):
    done, spent, term = set(), collections.Counter(), collections.Counter()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("arm", "main") != arm:
                continue
            spent[r["model"]] += r.get("usd") or clients.cost_usd(r["model"], r.get("input_tokens"),
                                                                   r.get("output_tokens"))
            key = (r["model"], r["prompt_id"], r.get("rep", 0))
            if r.get("ok"):
                done.add(key)
            elif terminal(r):
                term[key] += 1
    return done, spent, term


def select_prompts(a, prompts, rows):
    """Apply --n-cases, --levels, --per-level and --limit, in that order."""
    case_order = list(dict.fromkeys(p["case_id"] for p in prompts))
    lo = (a.cases_from or 1) - 1
    hi = a.cases_to if a.cases_to else (a.n_cases if a.n_cases else len(case_order))
    if lo > 0 or hi < len(case_order):
        keep = set(case_order[lo:hi])
        prompts = [p for p in prompts if p["case_id"] in keep]
    levels_of = collections.defaultdict(list)  # prompt_id -> levels it serves
    for r in rows:
        levels_of[r["prompt_id"]].append(r["level"])
    if a.levels:
        want = set(a.levels.split(","))
        prompts = [p for p in prompts if want & set(levels_of[p["prompt_id"]])]
    if a.per_level:
        chosen, used_cases = [], set()
        level_names = list(dict.fromkeys(r["level"] for r in rows))
        if a.levels:
            level_names = [l for l in level_names if l in set(a.levels.split(","))]
        for lv in level_names:
            cands = [p for p in prompts if lv in levels_of[p["prompt_id"]] and p not in chosen]
            cands.sort(key=lambda p: p["case_id"] in used_cases)  # unused cases first, order otherwise kept
            for p in cands[: a.per_level]:
                chosen.append(p)
                used_cases.add(p["case_id"])
        prompts = chosen
    if a.limit:
        prompts = prompts[: a.limit]
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--effort", default=clients.EFFORT, choices=["low", "medium", "high"])
    ap.add_argument("--arm", default="main")
    ap.add_argument("--reps", type=int, default=1, help="repeats of each prompt (noise subset)")
    ap.add_argument("--workers", type=int, default=6, help="concurrent calls per model")
    ap.add_argument("--max-usd", type=float, default=None, help="spending limit for this arm and file")
    ap.add_argument("--n-cases", type=int, default=None, help="first N cases (same as --cases-to N)")
    ap.add_argument("--cases-from", type=int, default=None)
    ap.add_argument("--cases-to", type=int, default=None)
    ap.add_argument("--stated-base-rates", action="store_true")
    ap.add_argument("--levels", default=None, help="comma-separated level names")
    ap.add_argument("--per-level", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="at most this many prompts (testing)")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    meta = json.load(open(a.cases + ".meta.json"))
    names = meta["names"]
    prompts = [json.loads(l) for l in open(a.cases + ".prompts")]
    rows = [json.loads(l) for l in open(a.cases)]
    prompts = select_prompts(a, prompts, rows)
    prior = {r["case_id"]: r["truth_nb"] for r in rows if r["level"] == "L0_demographics"}
    key_index = {k: i for i, k in enumerate(meta["keys"])}

    def base_rate_block(p):
        pr = prior[p["case_id"]]
        lines = []
        for k in p["option_order"]:
            x = 100 * pr[key_index[k]]
            lines.append(f"- {names[k]}: {x:.2g}%" if x >= 0.1 else f"- {names[k]}: under 0.1%")
        return ("Base rates in this patient population for someone of this sex and age band, "
                "before any symptoms are known:\n" + "\n".join(lines))

    def patient_text(p):
        return base_rate_block(p) + "\n\n" + p["text"] if a.stated_base_rates else p["text"]
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    done, spent0, term = load_results(a.out, a.arm)
    lock = threading.Lock()
    spent = {"usd": float(sum(spent0.values())), "stopped": 0}
    out = open(a.out, "a")
    print(f"arm {a.arm!r}, effort {a.effort!r}: {len(prompts)} prompts selected; "
          f"${spent['usd']:.2f} already spent in this arm"
          + (f"; limit ${a.max_usd:.2f}" if a.max_usd is not None else ""), flush=True)

    def work(client, p, rep):
        rec = None
        for attempt in range(term[(client.name, p["prompt_id"], rep)] + 1, MAX_TERMINAL + 1):
            rec = attempt_once(client, p, rep, attempt)
            if rec is None or rec["ok"] or not terminal(rec):
                break
        return rec

    def attempt_once(client, p, rep, attempt):
        with lock:
            if a.max_usd is not None and spent["usd"] >= a.max_usd:
                spent["stopped"] += 1
                return None
        options = {k: names[k] for k in p["option_order"]}
        t0 = time.time()
        rec = {"harness": HARNESS, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "model": client.name, "requested_model": client.model, "effort": getattr(client, "effort", None),
               "prompt_id": p["prompt_id"], "case_id": p["case_id"], "arm": a.arm, "rep": rep,
               "attempt": attempt, "stated_base_rates": bool(a.stated_base_rates)}
        try:
            probs, m = client.classify(patient_text(p), options)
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
        rec["usd"] = round(clients.cost_usd(client.name, rec.get("input_tokens"), rec.get("output_tokens")), 6)
        with lock:
            spent["usd"] += rec["usd"]
            out.write(json.dumps(rec) + "\n")
            out.flush()
        return rec

    pools, futs, stats = [], {}, {}
    t0 = time.time()
    for name in models:
        if a.mock:
            client = clients.MockClient(effort=None if name == "jev" else a.effort)
            client.name = name
        else:
            client = clients.get_client(name, a.effort)
        todo = [(p, r) for p in prompts for r in range(a.reps)
                if (name, p["prompt_id"], r) not in done and term[(name, p["prompt_id"], r)] < MAX_TERMINAL]
        final = sum(term[(name, p["prompt_id"], r)] >= MAX_TERMINAL for p in prompts for r in range(a.reps))
        print(f"{name}: {len(todo)} calls to make ({len(prompts) * a.reps - len(todo) - final} already done, "
              f"{final} final failures after a retry)", flush=True)
        stats[name] = {"total": len(todo), "done": 0, "failed": 0, "final": 0}
        if not todo:
            continue
        ex = cf.ThreadPoolExecutor(max_workers=2 if name == "jev" else a.workers)
        pools.append(ex)
        for p, r in todo:
            futs[ex.submit(work, client, p, r)] = name
    for f in cf.as_completed(futs):
        name, r = futs[f], f.result()
        if r is None:
            continue
        s = stats[name]
        s["done"] += 1
        s["failed"] += not r["ok"]
        s["final"] += (not r["ok"]) and terminal(r) and r.get("attempt", 1) >= MAX_TERMINAL
        if not r["ok"] and s["failed"] <= 3:
            print(f"  {name} failure: {r.get('error', '')[:300]}", flush=True)
        if s["done"] % 25 == 0 or s["done"] == s["total"]:
            print(f"  {name}: {s['done']}/{s['total']} done, {s['failed']} failed, "
                  f"${spent['usd']:.2f} spent in arm, {time.time() - t0:.0f}s", flush=True)
    for ex in pools:
        ex.shutdown()
    out.close()
    final = {k: v["final"] for k, v in stats.items() if v["final"]}
    retryable = {k: v["failed"] - v["final"] for k, v in stats.items() if v["failed"] - v["final"]}
    msg = "finished."
    if final:
        msg += f" Final failures (ran out of tokens or unparseable twice; kept as failures, per protocol): {final}."
    if retryable:
        msg += f" Other failures (rerun the same command to retry): {retryable}."
    if not final and not retryable:
        msg += " No failures."
    if spent["stopped"]:
        msg += (f" SPENDING LIMIT REACHED: {spent['stopped']} calls not started (${spent['usd']:.2f} spent). "
                "Rerun with a higher --max-usd to continue.")
    print(msg)


if __name__ == "__main__":
    main()
