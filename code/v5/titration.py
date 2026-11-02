"""Information levels and question-and-answer rendering.

Design rules (each guards a pitfall from the planning discussion):
  * The questions a case can show depend only on its chief complaint, fixed from
    the training split. Which questions appear therefore carries no information
    beyond the chief complaint, so the posterior can condition on answers alone.
  * Levels are nested: one seeded random order of the case's questions, and each
    level shows a longer prefix of it. Less information is always a subset.
  * Levels are fixed question counts, concentrated where uncertainty remains
    (Step 0 showed entropy falls from 5.3 bits to about 0.9 by 9 questions), plus
    two levels between 9 questions and full so the near-certain region is not a
    single jump. Counts are fixed in advance so the number shown never depends on
    the answers. A case with fewer questions than a level asks for shows all of
    them, making that level identical to full.
  * Every question shown is shown with its answer, including "No", and the text
    states that nothing else was asked.
  * A sub-question (e.g. pain location) is shown only together with its parent.
"""
import hashlib

import numpy as np

from ddx import band_label

LEVELS = [  # (name, include chief complaint, questions beyond it; None = all)
    ("L0_demographics", False, 0),
    ("L1_chief_complaint", True, 0),
    ("L2_plus1", True, 1),
    ("L3_plus2", True, 2),
    ("L4_plus4", True, 4),
    ("L5_plus8", True, 8),
    ("L6_plus12", True, 12),
    ("L7_plus20", True, 20),
    ("L8_full", True, None),
]

DETAIL = "detail:"  # unit holding the sub-questions of the chief complaint


def _informative(schema, c, col):
    t = schema.dtype[c]
    if t == "B":
        return col == 1
    if t == "C":
        return (col >= 0) & (col != schema.default[c])
    return col > 0


def question_sets(schema, pop, min_rate=0.05):
    """For each chief complaint (init column), the question units a case may show:
    top-level questions informative in >= min_rate of training patients with that
    chief complaint, ordered by that rate. Sub-questions of the chief complaint
    form one extra unit when it has any."""
    X, out = pop["X"], {}
    for e in np.unique(pop["init"]):
        rows = pop["init"] == e
        code_e = schema.codes[e]
        units = []
        for c in schema.top:
            if c == code_e:
                continue
            rate = float(_informative(schema, c, X[rows, schema.col[c]]).mean())
            if rate >= min_rate:
                units.append((rate, c))
        units = [c for _, c in sorted(units, reverse=True)]
        if schema.children[code_e]:
            units.insert(0, DETAIL + code_e)
        out[int(e)] = units
    return out


def case_order(units, case_id, seed):
    h = int(hashlib.sha256(f"{seed}:{case_id}".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(h)
    return [units[i] for i in rng.permutation(len(units))]


def level_units(order, n):
    return list(order) if n is None else list(order[:n])


def observe(schema, row, init_col, units, include_cc):
    """Build the observation dict for a case row (one row of X) at a level."""
    ev = {}
    if include_cc:
        ev[init_col] = int(row[init_col])
    for u in units:
        if u.startswith(DETAIL):
            for ch in schema.children[u[len(DETAIL):]]:
                j = schema.col[ch]
                if row[j] >= 0:
                    ev[j] = int(row[j])
            continue
        j = schema.col[u]
        ev[j] = int(row[j])
        if schema.dtype[u] != "B" or row[j] == 1:
            for ch in schema.children[u]:
                k = schema.col[ch]
                if row[k] >= 0:
                    ev[k] = int(row[k])
    return ev


def _answer(schema, c, code):
    t = schema.dtype[c]
    if t == "B":
        return "Yes" if code == 1 else "No"
    if t == "C":
        txt = schema.value_text(c, code)
        nums = [v for v in schema.values[c] if v.lstrip("-").isdigit()]
        if txt.lstrip("-").isdigit() and len(nums) >= 3:
            lo, hi = min(map(int, nums)), max(map(int, nums))
            return f"{txt} (on a scale of {lo} to {hi})"
        return {"N": "No", "Y": "Yes"}.get(txt, txt)
    vals = [schema.value_text(c, k) for k in sorted(schema.msets[c][code])]
    return "; ".join(vals) if vals else "None"


def _q(schema, c):
    q = schema.question(c).strip()
    if q.endswith("?"):
        return q
    return q.rstrip(" :.") + ":"  # statements such as "Characterize your pain:"


def render(schema, sex, band, ev, init_col, include_cc, units):
    sex_txt = "female" if sex == 1 else "male"
    lines = [f"Patient: {sex_txt}, age {band_label(band)}."]
    if not include_cc:
        lines.append("No other information is available.")
        return "\n".join(lines)
    cc = schema.codes[init_col]
    lines.append(f"Reason for visit (first question asked): {_q(schema, cc)} {_answer(schema, cc, ev[init_col])}.")
    shown = []
    for u in units:
        if u.startswith(DETAIL):
            for ch in schema.children[u[len(DETAIL):]]:
                if schema.col[ch] in ev:
                    shown.append(("  ", ch))
            continue
        shown.append(("", u))
        for ch in schema.children[u]:
            if schema.col[ch] in ev and ch != u:
                shown.append(("  ", ch))
    if shown:
        lines.append("Other questions asked, with the patient's answers:")
        for indent, c in shown:
            lines.append(f"{indent}- {_q(schema, c)} {_answer(schema, c, ev[schema.col[c]])}.")
    lines.append("No other questions were asked. Anything not listed above is unknown.")
    return "\n".join(lines)


def build_levels(schema, row, sex, band, init_col, qsets, case_id, seed):
    """All levels for one case: list of dicts with name, obs, text, n_questions."""
    order = case_order(qsets.get(int(init_col), []), case_id, seed)
    out = []
    for name, include_cc, n in LEVELS:
        units = level_units(order, n)
        ev = observe(schema, row, init_col, units, include_cc)
        obs = {"sex": int(sex), "band": int(band), "init": int(init_col) if include_cc else None, "ev": ev}
        out.append({"level": name, "obs": obs, "units": units,
                    "text": render(schema, sex, band, ev, init_col, include_cc, units),
                    "n_questions": len(units) + (1 if include_cc else 0)})
    return out
