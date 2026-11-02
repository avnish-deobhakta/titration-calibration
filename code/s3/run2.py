"""Study 2 runner (harness s3). Resumable and concurrent; one JSON line per call (main, probe) or per conversation
(sequential). Rerunning the same command skips work already done, so an interrupted run just resumes.

  python run2.py --cases cases_s2.jsonl --arm main       --models fable,astra,argon,jev --out main.jsonl  --max-usd 450
  python run2.py --cases cases_s2.jsonl --arm sequential --models fable,astra,argon     --out seq.jsonl   --max-usd 200
  python run2.py --cases cases_s2.jsonl --arm probe      --models fable,astra,argon     --out probe.jsonl --max-usd 30
      [--workers 8] [--effort medium] [--n-cases N] [--mock]

Rules (pre-registration Sections 4.4 to 4.6 and 7):
  - main: every case x step x system, each a separate call. Truncated or unparseable: retried once at once (both
    attempts logged); after two such failures the call is final and is not tried again on rerun.
  - sequential: cases with sequential=true; one conversation per case and model; the same steps as turns (each turn
    adds the new sentences). A turn that is truncated or unparseable is retried once with the same history; a turn
    that fails twice ends the conversation (final). A transient error ends it too but is retried on rerun.
  - probe: cases with probe=true; one free-text call per case and model.
  - --max-usd counts calls already in the file. Once reached, no new call starts (running calls finish). The limit
    never selects which cases run: tasks start in case order.
Transient errors (rate limits, server errors) are retried inside the client; if they still fail the line is logged
with ok=false and no "final" flag, and a rerun tries it again.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import sys
import threading
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import clients2 as C2  # noqa: E402

C = C2.C
HARNESS = "s3"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def cost(model, meta):
    return C.cost_usd(model, (meta or {}).get("input_tokens"), (meta or {}).get("output_tokens"))


def increments(case):
    """Sequential turns: the new sentences at each step (step 0 is empty: options only)."""
    s, prev, out = case["sentences"], 0, []
    for st in case["steps"]:
        k = len(s) if st == "final" else int(st)
        out.append(" ".join(s[prev:k]))
        prev = k
    return out


def load(path):
    done, final, spent = set(), set(), 0.0
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            spent += r.get("cost_usd") or 0.0
            k = (r["model"], r["case_id"], r.get("step"))
            if r.get("ok"):
                done.add(k)
            elif r.get("final"):
                final.add(k)
    return done, final, spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--arm", required=True, choices=["main", "sequential", "probe"])
    ap.add_argument("--models", default="fable,astra,argon,jev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--effort", default=C.EFFORT)
    ap.add_argument("--n-cases", type=int)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    cases = [json.loads(l) for l in open(a.cases)][:a.n_cases]
    models = a.models.split(",")
    if a.arm != "main" and "jev" in models:
        sys.exit("Jev takes part in the main arm only (it has no conversation or free-text mode).")
    clients = {m: (C2.MockStudy2(m, seed=i) if a.mock else C2.Study2Client(m, a.effort)) for i, m in enumerate(models)}
    done, final, spent0 = load(a.out)

    tasks = []
    for c in cases:
        if a.arm == "main":
            for st in c["steps"]:
                for m in models:
                    if (m, c["case_id"], st) not in done | final:
                        tasks.append((m, c, st))
        elif c.get(a.arm if a.arm == "probe" else "sequential"):
            for m in models:
                if (m, c["case_id"], None) not in done | final:
                    tasks.append((m, c, None))
    print(f"{a.arm}: {len(tasks)} tasks to run; ${spent0:.2f} already spent in {a.out}; limit ${a.max_usd:.2f}.")

    lock = threading.Lock()
    state = {"spent": spent0, "stopped": False, "n": 0, "fail": 0}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fout = open(a.out, "a")

    def write(rec):
        with lock:
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            state["spent"] += rec.get("cost_usd") or 0.0

    def base(m, c, st):
        cl = clients[m]
        return {"harness": HARNESS, "arm": a.arm, "model": m, "model_id": cl.model, "effort": cl.effort,
                "case_id": c["case_id"], "step": st, "time": now()}

    def run_main(m, c, st):
        for attempt in (1, 2):
            try:
                probs, meta = clients[m].classify(c["texts"][st], c["options"])
            except Exception as e:
                write({**base(m, c, st), "ok": False, "attempt": attempt, "error": f"{type(e).__name__}: {e}"[:500]})
                return False
            bad = probs is None or meta.get("truncated")
            rec = {**base(m, c, st), "ok": not bad, "attempt": attempt, "probs": probs,
                   "error": None if not bad else ("truncated" if meta.get("truncated") else "unparseable"),
                   "final": bool(bad and attempt == 2), "cost_usd": cost(m, meta),
                   **{k: meta.get(k) for k in ("input_tokens", "output_tokens", "reasoning_tokens", "stop_reason",
                                               "resolved_model", "parse")},
                   "text": meta.get("text") if m != "jev" else None, "raw": meta.get("raw") if m == "jev" else None}
            write(rec)
            if not bad:
                return True
        return False

    def run_seq(m, c, _):
        turns = clients[m].converse(increments(c), c["options"])
        recs, total = [], 0.0
        for t in turns:
            for mt in (t.get("first_attempt"), t.get("meta")):
                if mt:
                    total += cost(m, mt)
            recs.append({"turn": t["turn"], "step": c["steps"][t["turn"]], "probs": t["probs"],
                         "error": t.get("error"), "attempt": t["meta"].get("attempt"),
                         "truncated": t["meta"].get("truncated"), "parse": t["meta"].get("parse"),
                         "text": t["meta"].get("text"), "input_tokens": t["meta"].get("input_tokens"),
                         "output_tokens": t["meta"].get("output_tokens"), "resolved_model": t["meta"].get("resolved_model"),
                         "first_attempt_text": (t.get("first_attempt") or {}).get("text")})
        ok = len(recs) == len(c["steps"]) and all(r["probs"] is not None for r in recs)
        transient = bool(recs and recs[-1]["error"])
        write({**base(m, c, None), "ok": ok, "final": (not ok) and not transient, "turns": recs, "cost_usd": total,
               "error": None if ok else (recs[-1]["error"] if transient else "turn failed twice")})
        return ok

    def run_probe(m, c, _):
        try:
            text, meta = clients[m].complete(C2.probe_prompt(" ".join(c["sentences"])))
        except Exception as e:
            write({**base(m, c, None), "ok": False, "error": f"{type(e).__name__}: {e}"[:500]})
            return False
        ok = bool((text or "").strip()) and not meta.get("truncated")
        write({**base(m, c, None), "ok": ok, "final": not ok, "text": text, "cost_usd": cost(m, meta),
               "error": None if ok else "empty or truncated",
               **{k: meta.get(k) for k in ("input_tokens", "output_tokens", "resolved_model")}})
        return ok

    fn = {"main": run_main, "sequential": run_seq, "probe": run_probe}[a.arm]

    def guarded(t):
        with lock:
            if state["spent"] >= a.max_usd:
                state["stopped"] = True
                return None
        try:
            ok = fn(*t)
        except Exception:
            traceback.print_exc()
            ok = False
        with lock:
            state["n"] += 1
            state["fail"] += not ok
            if state["n"] % 50 == 0:
                print(f"  {state['n']}/{len(tasks)} done, {state['fail']} not ok, ${state['spent']:.2f}", flush=True)
        return ok

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(guarded, tasks))
    fout.close()
    msg = f"Finished: {state['n']} tasks run, {state['fail']} not ok, ${state['spent']:.2f} spent in total."
    if state["stopped"]:
        msg += f" STOPPED at the ${a.max_usd:.2f} limit; rerun with a higher --max-usd to continue."
    print(msg)


if __name__ == "__main__":
    main()
