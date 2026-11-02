"""Model clients for the titration study. Each client's classify(text, options)
returns (probs, meta): probs maps every option key to a probability summing to 1;
meta records what is needed to audit the call (raw output, token usage including
reasoning tokens, stop reason, resolved model version, parse problems).

All three language models receive the identical prompt and are set to the same
nominal reasoning level ("medium"). Jev receives the same patient text as its
state and the same options as a Choice question.
"""
import json
import os
import re
import time

import requests

INSTRUCTION = "Which diagnosis best explains this patient's presentation?"
SYSTEM = "You are a diagnostic classifier. Follow the output format exactly."
EFFORT = "medium"    # default; run.py --effort overrides it per run
MAX_OUT = 32000      # hard cap on reasoning plus answer; generous so reasoning never truncates the JSON
TIMEOUT = 900        # seconds per call

FABLE_MODEL = "claude-fable-5-1"
ASTRA_MODEL = "gpt-6-astra"
ARGON_MODEL = "gemini-4-argon"
JEV_MODEL = os.environ.get("JEV_MODEL", "jev-1.13")  # pinned as in the Jev study
JEV_URL = "https://openrouter.ai/api/v1/systemone"


# USD per million tokens (input, output); output includes reasoning tokens.
PRICES = {"fable": (10.0, 50.0), "astra": (10.0, 50.0), "argon": (2.0, 10.0)}  # Argon: rate through 30 Nov 2026
PRICES_LATER = {"argon": (4.0, 20.0)}  # Argon from 1 Dec 2026


def cost_usd(model, input_tokens, output_tokens, prices=PRICES):
    """Dollar cost of one call from its real token counts (0 for Jev, billed per call on OpenRouter)."""
    if model not in prices:
        return 0.0
    pin, pout = prices[model]
    return ((input_tokens or 0) * pin + (output_tokens or 0) * pout) / 1e6


class Transient(Exception):
    """Retry-worthy failure (rate limit, server error, network)."""


def retry(fn, tries=4, base=4):
    for i in range(tries):
        try:
            return fn()
        except Transient:
            if i == tries - 1:
                raise
            time.sleep(base * 2 ** i)


def build_prompt(text, options):
    lines = "\n".join(f"{k}: {v}" for k, v in options.items())
    return (f"Patient information:\n{text}\n\n"
            f"Question: {INSTRUCTION} Exactly one of the options below is the correct diagnosis.\n\n"
            f"Options (key: diagnosis):\n{lines}\n\n"
            "Return a JSON object mapping EVERY option key above to your probability that it is "
            "the correct diagnosis. Probabilities must sum to 1. Output only the JSON.")


def _num(v):
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+(\.\d+)?", v)
        if m:
            x = float(m.group(0))
            return x / 100 if "%" in v else x
    return None


def parse_probs(text, options):
    """Parse the model's JSON into a full distribution over option keys.
    Accepts keys or display names (case-insensitive), numbers or percent strings,
    and a 0-100 scale. Returns (probs or None, report)."""
    report = {"json_found": False, "missing_keys": [], "unknown_keys": [], "raw_sum": None,
              "rescaled_percent": False}
    blobs = re.findall(r"\{.*\}", text or "", re.S)
    obj = None
    for b in reversed(blobs):  # the answer is normally the last JSON object
        try:
            obj = json.loads(b)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(obj, dict):
        return None, report
    report["json_found"] = True
    by_name = {}
    for k, name in options.items():
        by_name[k.lower()] = k
        by_name[name.lower()] = k
        by_name[re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")] = k
    vals = {}
    for k, v in obj.items():
        key = by_name.get(str(k).strip().lower())
        x = _num(v)
        if key is None:
            report["unknown_keys"].append(str(k))
            continue
        if x is not None and x >= 0:
            vals[key] = vals.get(key, 0.0) + x
    report["missing_keys"] = [k for k in options if k not in vals]
    s = sum(vals.values())
    report["raw_sum"] = s
    if s <= 0:
        return None, report
    if 50 < s < 150:  # answered on a 0-100 scale
        report["rescaled_percent"] = True
    probs = {k: vals.get(k, 0.0) / s for k in options}
    return probs, report


# ---------------------------------------------------------------- Anthropic
class FableClient:
    name, model = "fable", FABLE_MODEL

    def __init__(self, effort=EFFORT):
        self.effort = effort
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(timeout=TIMEOUT, max_retries=0)

    def call(self, prompt):
        def once():
            try:
                with self.client.messages.stream(
                        model=self.model, max_tokens=MAX_OUT, system=SYSTEM,
                        messages=[{"role": "user", "content": prompt}],
                        extra_body={"output_config": {"effort": self.effort}}) as s:
                    m = s.get_final_message()
            except (self.anthropic.RateLimitError, self.anthropic.InternalServerError,
                    self.anthropic.APIConnectionError, self.anthropic.APITimeoutError) as e:
                raise Transient(str(e))
            except self.anthropic.APIStatusError as e:
                if getattr(e, "status_code", 0) in (429, 500, 502, 503, 504, 529):
                    raise Transient(str(e))
                raise
            text = "".join(b.text for b in m.content if getattr(b, "type", "") == "text")
            u = m.usage.model_dump() if m.usage else {}
            det = u.get("output_tokens_details") or {}
            return text, {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                          "reasoning_tokens": det.get("thinking_tokens") if isinstance(det, dict) else None,
                          "stop_reason": m.stop_reason, "truncated": m.stop_reason == "max_tokens",
                          "resolved_model": m.model}
        return retry(once)


# ---------------------------------------------------------------- OpenAI
class AstraClient:
    name, model = "astra", ASTRA_MODEL

    def __init__(self, effort=EFFORT):
        self.effort = effort
        import openai
        self.openai = openai
        self.client = openai.OpenAI(timeout=TIMEOUT, max_retries=0)

    def call(self, prompt):
        def once():
            try:
                r = self.client.responses.create(
                    model=self.model, instructions=SYSTEM, input=prompt,
                    reasoning={"effort": self.effort}, max_output_tokens=MAX_OUT)
            except (self.openai.RateLimitError, self.openai.InternalServerError,
                    self.openai.APIConnectionError, self.openai.APITimeoutError) as e:
                raise Transient(str(e))
            u = r.usage.model_dump() if r.usage else {}
            det = u.get("output_tokens_details") or {}
            reason = getattr(getattr(r, "incomplete_details", None), "reason", None)
            return r.output_text or "", {
                "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                "reasoning_tokens": det.get("reasoning_tokens"),
                "stop_reason": r.status if not reason else f"{r.status}:{reason}",
                "truncated": reason == "max_output_tokens", "resolved_model": r.model}
        return retry(once)


# ---------------------------------------------------------------- Google
class ArgonClient:
    name, model = "argon", ARGON_MODEL
    url = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"

    def __init__(self, effort=EFFORT):
        self.effort = effort
        self.key = os.environ["GEMINI_API_KEY"]

    def call(self, prompt):
        body = {"systemInstruction": {"parts": [{"text": SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": MAX_OUT,
                                     "thinkingConfig": {"thinkingLevel": self.effort}}}

        def once():
            try:
                r = requests.post(self.url.format(m=self.model), json=body, timeout=TIMEOUT,
                                  headers={"x-goog-api-key": self.key})
            except requests.RequestException as e:
                raise Transient(str(e))
            if r.status_code in (429, 500, 502, 503, 504):
                raise Transient(f"{r.status_code}: {r.text[:300]}")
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
        return retry(once)


# ---------------------------------------------------------------- Jev
class JevClient:
    name, model = "jev", JEV_MODEL
    effort = None  # Jev has no reasoning-effort setting

    def __init__(self, effort=None):
        self.key = os.environ["OPENROUTER_API_KEY"]

    def classify(self, text, options):
        body = {"model": self.model, "state": text,
                "questions": {"dx": {"type": "choice", "instructions": INSTRUCTION, "criteria": dict(options)}}}

        def once():
            try:
                r = requests.post(JEV_URL, json=body, timeout=120, headers={"Authorization": f"Bearer {self.key}"})
            except requests.RequestException as e:
                raise Transient(str(e))
            if r.status_code in (429, 500, 502, 503, 504):
                raise Transient(f"{r.status_code}: {r.text[:300]}")
            r.raise_for_status()
            return r.json()
        raw = retry(once)
        probs = ((raw.get("answers") or {}).get("dx") or {}).get("probabilities")
        meta = {"raw": raw, "resolved_model": raw.get("model"), "stop_reason": "ok", "truncated": False,
                "input_tokens": None, "output_tokens": None, "reasoning_tokens": None}
        if not isinstance(probs, dict):
            return None, {**meta, "parse": {"json_found": False}}
        vals = {k: max(float(probs.get(k, 0.0)), 0.0) for k in options}
        s = sum(vals.values())
        parse = {"json_found": True, "missing_keys": [k for k in options if k not in probs],
                 "unknown_keys": [k for k in probs if k not in options], "raw_sum": s, "rescaled_percent": False}
        if s <= 0:
            return None, {**meta, "parse": parse}
        return {k: v / s for k, v in vals.items()}, {**meta, "parse": parse}


class _LLM:
    """Shared classify() for the three language models."""

    @staticmethod
    def classify(client, text, options):
        out, meta = client.call(build_prompt(text, options))
        probs, rep = parse_probs(out, options)
        return probs, {**meta, "text": out, "parse": rep}


def get_client(name, effort=EFFORT):
    if name == "jev":
        return JevClient()
    c = {"fable": FableClient, "astra": AstraClient, "argon": ArgonClient}[name](effort)
    c.classify = lambda text, options, _c=c: _LLM.classify(_c, text, options)
    return c


class MockClient:
    """Offline stand-in for testing: overconfident in a controllable way."""
    name, model = "mock", "mock-0"

    def __init__(self, sharpen=2.0, seed=0, effort=EFFORT):
        self.sharpen, self.seed, self.effort = sharpen, seed, effort

    def classify(self, text, options):
        import hashlib
        import numpy as np
        h = int(hashlib.md5((str(self.seed) + text).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        w = rng.dirichlet(np.ones(len(options)) * 0.5) ** self.sharpen
        w /= w.sum()
        probs = dict(zip(options, w))
        extra = 3000 if self.effort == "high" else 0
        return probs, {"text": json.dumps({k: round(float(v), 4) for k, v in probs.items()}),
                       "input_tokens": 1000, "output_tokens": 600 + extra, "reasoning_tokens": 300 + extra,
                       "stop_reason": "end_turn", "truncated": False, "resolved_model": "mock-0",
                       "parse": {"json_found": True, "missing_keys": [], "unknown_keys": [],
                                 "raw_sum": 1.0, "rescaled_percent": False}}
