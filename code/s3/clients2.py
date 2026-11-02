"""Study 2 clients (version s3). Extends the Study 1 clients (code h2, unchanged and imported) with:
  - a Study 2 prompt (per-case options, including "A diagnosis not listed here");
  - multi-turn conversations, for the sequential arm (the model's own earlier answers stay in the conversation);
  - free-text completion, for the memorisation probe.
Same models, same nominal reasoning effort, same token cap, same retry rules as Study 1.
"""
import json
import os

import sys

import requests

_h = os.path.dirname(os.path.abspath(__file__))
for _p in (_h, os.path.join(_h, "..", "h2")):  # Study 1 clients (h2): same folder in Colab, or the sibling folder
    if os.path.exists(os.path.join(_p, "clients.py")):
        sys.path.insert(0, _p)
        break
import clients as C  # noqa: E402

INSTRUCTION = C.INSTRUCTION
FRAME = ("This case is from a published medical case report. Case reports tend to describe unusual diagnoses.")
NOT_LISTED = "A diagnosis not listed here"
NO_INFO = "(No patient information yet. Answer from the setting and the options alone.)"
EXTRACT_MODEL = "claude-sonnet-5-5"
SEQ_FIRST = ("You will receive a case one part at a time. After each part, give your current probabilities over the "
             "options, considering everything you have been told so far.")


def build_prompt2(text, options):
    lines = "\n".join(f"{k}: {v}" for k, v in options.items())
    return (f"{FRAME}\n\nPatient information:\n{text or NO_INFO}\n\n"
            f"Question: {INSTRUCTION} Exactly one of the options below is correct.\n\n"
            f"Options (key: diagnosis):\n{lines}\n\n"
            "Return a JSON object mapping EVERY option key above to your probability that it is "
            "correct. Probabilities must sum to 1. Output only the JSON.")


def seq_turn(text, options, first):
    lines = "\n".join(f"{k}: {v}" for k, v in options.items())
    head = (f"{FRAME}\n\n{SEQ_FIRST}\n\nPatient information so far:\n") if first else "Additional information:\n"
    return (f"{head}{text or NO_INFO}\n\n"
            f"Question: {INSTRUCTION} Exactly one of the options below is correct.\n\n"
            f"Options (key: diagnosis):\n{lines}\n\n"
            "Return a JSON object mapping EVERY option key above to your current probability that it is "
            "correct, considering everything so far. Probabilities must sum to 1. Output only the JSON.")


# ---------------------------------------------------------------- conversation calls
def _fable(client, messages):
    def once():
        a = client.anthropic
        try:
            with client.client.messages.stream(
                    model=client.model, max_tokens=C.MAX_OUT, system=C.SYSTEM, messages=messages,
                    extra_body={"output_config": {"effort": client.effort}}) as s:
                m = s.get_final_message()
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError, a.APITimeoutError) as e:
            raise C.Transient(str(e))
        except a.APIStatusError as e:
            if getattr(e, "status_code", 0) in (429, 500, 502, 503, 504, 529):
                raise C.Transient(str(e))
            raise
        text = "".join(b.text for b in m.content if getattr(b, "type", "") == "text")
        u = m.usage.model_dump() if m.usage else {}
        det = u.get("output_tokens_details") or {}
        return text, {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                      "reasoning_tokens": det.get("thinking_tokens") if isinstance(det, dict) else None,
                      "stop_reason": m.stop_reason, "truncated": m.stop_reason == "max_tokens", "resolved_model": m.model}
    return C.retry(once)


def _astra(client, messages):
    def once():
        o = client.openai
        try:
            r = client.client.responses.create(model=client.model, instructions=C.SYSTEM, input=messages,
                                               reasoning={"effort": client.effort}, max_output_tokens=C.MAX_OUT)
        except (o.RateLimitError, o.InternalServerError, o.APIConnectionError, o.APITimeoutError) as e:
            raise C.Transient(str(e))
        u = r.usage.model_dump() if r.usage else {}
        det = u.get("output_tokens_details") or {}
        reason = getattr(getattr(r, "incomplete_details", None), "reason", None)
        return r.output_text or "", {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                                     "reasoning_tokens": det.get("reasoning_tokens"),
                                     "stop_reason": r.status if not reason else f"{r.status}:{reason}",
                                     "truncated": reason == "max_output_tokens", "resolved_model": r.model}
    return C.retry(once)


def _argon(client, messages):
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in messages]
    body = {"systemInstruction": {"parts": [{"text": C.SYSTEM}]}, "contents": contents,
            "generationConfig": {"maxOutputTokens": C.MAX_OUT, "thinkingConfig": {"thinkingLevel": client.effort}}}

    def once():
        try:
            r = requests.post(client.url.format(m=client.model), json=body, timeout=C.TIMEOUT,
                              headers={"x-goog-api-key": client.key})
        except requests.RequestException as e:
            raise C.Transient(str(e))
        if r.status_code in (429, 500, 502, 503, 504):
            raise C.Transient(f"{r.status_code}: {r.text[:300]}")
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
        d = r.json()
        cand = (d.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = d.get("usageMetadata") or {}
        fr = cand.get("finishReason")
        return text, {"input_tokens": u.get("promptTokenCount"),
                      "output_tokens": (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0),
                      "reasoning_tokens": u.get("thoughtsTokenCount"), "stop_reason": fr,
                      "truncated": fr == "MAX_TOKENS", "resolved_model": d.get("modelVersion")}
    return C.retry(once)


CONVERSE = {"fable": _fable, "astra": _astra, "argon": _argon}


class Study2Client:
    """Wraps a Study 1 client. classify(text, options) for the independent arm; converse(turns, options) for the
    sequential arm; complete(prompt) for free text."""

    def __init__(self, name, effort=C.EFFORT):
        self.name = name
        self.base = C.get_client(name, effort)
        self.model = self.base.model
        self.effort = getattr(self.base, "effort", None)

    def classify(self, text, options):
        if self.name == "jev":
            return self.base.classify(f"{FRAME}\n\n{text or NO_INFO}", options)
        out, meta = CONVERSE[self.name](self.base, [{"role": "user", "content": build_prompt2(text, options)}])
        probs, rep = C.parse_probs(out, options)
        return probs, {**meta, "text": out, "parse": rep}

    def converse(self, turns, options):
        """turns: list of text increments. Returns one dict per turn sent: {"turn", "probs", "meta", "first_attempt"}.
        A truncated or unparseable turn is retried once with the same history (Study 1 rule); first_attempt holds the
        failed first try's meta, else None. Stops after a turn that fails twice (later turns are not sent)."""
        msgs, out = [], []
        for i, t in enumerate(turns):
            msgs.append({"role": "user", "content": seq_turn(t, options, i == 0)})
            first = None
            for attempt in (1, 2):
                try:
                    text, meta = CONVERSE[self.name](self.base, msgs)
                except Exception as e:  # keep what was already paid for; the runner reruns transient failures
                    out.append({"turn": i, "probs": None, "meta": {"attempt": attempt}, "first_attempt": first,
                                "error": f"{type(e).__name__}: {e}"[:500]})
                    return out
                probs, rep = C.parse_probs(text, options)
                meta = {**meta, "text": text, "parse": rep, "attempt": attempt}
                if probs is not None and not meta.get("truncated"):
                    break
                if attempt == 1:
                    first = meta
            out.append({"turn": i, "probs": probs, "meta": meta, "first_attempt": first})
            if probs is None or meta.get("truncated"):
                break
            msgs.append({"role": "assistant", "content": text})
        return out

    def complete(self, prompt):
        text, meta = CONVERSE[self.name](self.base, [{"role": "user", "content": prompt}])
        return text, meta


PROBE_Q = ("If you recognise this as a specific published case report, give the journal and year; otherwise answer "
           "'not recognised'.")


def probe_prompt(presentation):
    return (f"{FRAME}\n\nPatient information:\n{presentation}\n\n{PROBE_Q}\n"
            "Answer on one line in the form 'Journal: <journal name>; Year: <year>' or 'not recognised'.")


class MockStudy2:
    """Offline stand-in. Puts extra weight on the correct option when the text contains its label (so tests show
    learning with information), with a seedable amount of noise."""

    def __init__(self, name, seed=0, sharpen=1.5):
        self.name, self.model, self.effort, self.seed, self.sharpen = name, "mock-0", "medium", seed, sharpen
        self.fail = float(os.environ.get("MOCK_FAIL", 0))  # share of calls that come back unparseable (tests)
        import random
        self._r = random.Random(seed)

    def _probs(self, text, options):
        import hashlib
        import numpy as np
        h = int(hashlib.md5((self.name + str(self.seed) + text).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        w = rng.dirichlet(np.ones(len(options)) * 0.7) ** self.sharpen
        for i, (k, v) in enumerate(options.items()):
            if v.lower() in text.lower():
                w[i] += 0.5 + 0.1 * text.count(".")
        w /= w.sum()
        return dict(zip(options, map(float, w)))

    def _meta(self, probs):
        return {"text": json.dumps({k: round(v, 4) for k, v in probs.items()}), "input_tokens": 900,
                "output_tokens": 400, "reasoning_tokens": 200, "stop_reason": "end_turn", "truncated": False,
                "resolved_model": "mock-0", "parse": {"json_found": True, "missing_keys": [], "unknown_keys": [],
                                                      "raw_sum": 1.0, "rescaled_percent": False}}

    def classify(self, text, options):
        p = self._probs(text, options)
        if self._r.random() < self.fail:
            return None, {**self._meta(p), "text": "no json", "parse": {"json_found": False}}
        return p, self._meta(p)

    def converse(self, turns, options):
        out, seen = [], ""
        for i, t in enumerate(turns):
            seen += " " + t
            p = self._probs("seq" + seen, options)
            out.append({"turn": i, "probs": p, "meta": {**self._meta(p), "attempt": 1}, "first_attempt": None})
        return out

    def complete(self, prompt):
        return "not recognised", {"input_tokens": 900, "output_tokens": 20, "reasoning_tokens": 0,
                                  "stop_reason": "end_turn", "truncated": False, "resolved_model": "mock-0"}


# ---------------------------------------------------------------- option extraction (model not under test)
EXTRACT_PROMPT = """Below is the diagnostic reasoning from a published case report, and the final diagnosis.

List the alternative diagnoses that the authors considered and that are DIFFERENT from the final diagnosis (not
synonyms, subtypes or restatements of it). Copy each one EXACTLY as it is written in the reasoning text, as a short
noun phrase (a diagnosis name, not a sentence). Do not add diagnoses that are not written in the text. List at most 8.

Final diagnosis: {dx}

Diagnostic reasoning:
{reasoning}

Return only a JSON list of strings, e.g. ["...", "..."]. Return [] if none are named."""


class Extractor:
    def __init__(self, model=EXTRACT_MODEL):
        import anthropic
        self.anthropic, self.model = anthropic, model
        self.client = anthropic.Anthropic(timeout=C.TIMEOUT, max_retries=0)

    def __call__(self, dx, reasoning):
        msgs = [{"role": "user", "content": EXTRACT_PROMPT.format(dx=dx, reasoning=reasoning)}]

        def once():
            a = self.anthropic
            try:
                m = self.client.messages.create(model=self.model, max_tokens=2000, messages=msgs)
            except (a.RateLimitError, a.InternalServerError, a.APIConnectionError, a.APITimeoutError) as e:
                raise C.Transient(str(e))
            text = "".join(b.text for b in m.content if getattr(b, "type", "") == "text")
            u = m.usage.model_dump() if m.usage else {}
            return text, {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                          "resolved_model": m.model}
        return C.retry(once)


GENERATE_PROMPT = """Below is a patient presentation from a published case report and its final diagnosis.

List {k} alternative diagnoses that a careful clinician would reasonably have considered for this presentation before
the final diagnosis was known. Each must be a distinct diagnosis, DIFFERENT from the final diagnosis (not a synonym,
subtype or restatement of it) and different from the alternatives already listed.

Format each one the way a diagnosis is named in a problem list or a differential: the standard name only, at most 6
words, written in the same style as the final diagnosis and the alternatives already listed. No parentheses, no
"e.g.", no mechanism, cause or qualifier clauses (nothing like "from ...", "due to ...", "with ...", "secondary to
...").

Final diagnosis: {dx}
Alternatives already listed: {have}

Patient presentation:
{case}

Return only a JSON list of strings, e.g. ["...", "..."]."""


class Generator(Extractor):
    """Writes plausible alternatives for cases where the authors named fewer than 2 (Claude Sonnet 5.5, not under
    test). Same client and retry rules as the extractor."""

    def __call__(self, dx, case, have, k=4):
        msgs = [{"role": "user", "content": GENERATE_PROMPT.format(k=k, dx=dx, have="; ".join(have) or "none",
                                                                    case=case)}]

        def once():
            a = self.anthropic
            try:
                m = self.client.messages.create(model=self.model, max_tokens=2000, messages=msgs)
            except (a.RateLimitError, a.InternalServerError, a.APIConnectionError, a.APITimeoutError) as e:
                raise C.Transient(str(e))
            text = "".join(b.text for b in m.content if getattr(b, "type", "") == "text")
            u = m.usage.model_dump() if m.usage else {}
            return text, {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                          "resolved_model": m.model}
        return C.retry(once)


class MockGenerator:
    def __call__(self, dx, case, have, k=4):
        return json.dumps([dx, "generated condition alpha", "generated condition beta", "generated condition gamma"]), \
            {"input_tokens": 1200, "output_tokens": 60, "resolved_model": "mock-0"}


class MockExtractor:
    """Offline stand-in: picks capitalised or cue-adjacent phrases from the reasoning (deliberately imperfect, so the
    verbatim and synonym filters get exercised)."""

    def __call__(self, dx, reasoning):
        import re
        cands = re.findall(r"(?:ruled out|excluded|considered|unlikely|versus)\s+([a-z][a-z \-]{3,40}?)(?=[,.;)]| and | or )",
                           reasoning, re.I)
        cands += [dx.lower(), "an invented condition not in the text"]
        return json.dumps(cands), {"input_tokens": 1500, "output_tokens": 80, "resolved_model": "mock-0"}
