"""DDXPlus loading and integer encoding for the information-titration study.

Each patient becomes one row of integer codes, one column per evidence:
  binary (B)      1 present, 0 absent
  categorical (C) index into the evidence's possible values (default if unrecorded)
  multi (M)       id of the recorded set of values (schema.msets[code][id] is the
                  frozenset of value indices; id 0 is the empty set)
  -1              not applicable: a sub-question whose parent question is absent

Closed world: an evidence missing from a patient's EVIDENCES list is absent
(binary) or takes its default value (categorical). This matches how DDXPlus
was generated and is the reason the prompts state which questions were asked.
"""
import ast
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd

AGE_BANDS = [(0, 14), (15, 29), (30, 44), (45, 59), (60, 74), (75, 200)]


def age_band(age):
    for i, (lo, hi) in enumerate(AGE_BANDS):
        if lo <= age <= hi:
            return i
    return len(AGE_BANDS) - 1


def band_label(i):
    lo, hi = AGE_BANDS[i]
    return f"{lo} or older" if hi >= 200 else f"{lo} to {hi}"


class Schema:
    """Evidence dictionary: types, values, parent/child structure, English text."""

    def __init__(self, evidences, conditions):
        self.raw = evidences
        self.codes = sorted(evidences, key=lambda c: int(c.split("_")[1]))
        self.col = {c: i for i, c in enumerate(self.codes)}
        self.dtype, self.values, self.default, self.parent = {}, {}, {}, {}
        for c in self.codes:
            e = evidences[c]
            self.dtype[c] = e.get("data_type", "B")
            pv = [str(v) for v in e.get("possible-values", [])]
            dv = e.get("default_value", 0)
            if self.dtype[c] != "B" and str(dv) not in pv:
                pv.append(str(dv))
            self.values[c] = pv
            self.default[c] = pv.index(str(dv)) if self.dtype[c] != "B" else 0
            p = e.get("code_question", c)
            self.parent[c] = p if (p != c and p in evidences) else None
        self.children = {c: [k for k in self.codes if self.parent[k] == c] for c in self.codes}
        self.top = [c for c in self.codes if self.parent[c] is None]
        # multi-choice answers: registry of distinct value sets, shared across splits
        self.msets = {c: [frozenset()] for c in self.codes if self.dtype[c] == "M"}
        self.mset_id = {c: {frozenset(): 0} for c in self.msets}
        # pathologies, keyed by the name used in the patients file
        self.paths = sorted(conditions)
        self.path_idx = {p: i for i, p in enumerate(self.paths)}
        self.path_eng = {p: conditions[p].get("cond-name-eng") or p for p in self.paths}
        self.severity = {p: conditions[p].get("severity") for p in self.paths}

    # English text
    def question(self, c):
        return self.raw[c].get("question_en", c).strip()

    def set_id(self, c, values):
        s = frozenset(values)
        if s not in self.mset_id[c]:
            self.mset_id[c][s] = len(self.msets[c])
            self.msets[c].append(s)
        return self.mset_id[c][s]

    def value_text(self, c, idx):
        v = self.values[c][idx]
        m = self.raw[c].get("value_meaning", {}).get(v)
        if isinstance(m, dict) and m.get("en"):
            return str(m["en"])
        return v


def load_schema(evidences_path, conditions_path):
    with open(evidences_path) as f:
        ev = json.load(f)
    with open(conditions_path) as f:
        co = json.load(f)
    return Schema(ev, co)


def _open_patients(path):
    """CSV path, or a zip containing one CSV."""
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        files = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        csvs = [n for n in files if n.endswith(".csv")]
        if not (csvs or len(files) == 1):  # the DDXPlus zips hold one file with no extension
            raise ValueError(f"expected one patient file in {path}, found {files}")
        return io.TextIOWrapper(z.open(csvs[0] if csvs else files[0]), encoding="utf-8")
    return open(path, encoding="utf-8")


def encode_patients(schema, path, limit=None):
    """Return dict of numpy arrays: X (n x n_evidence int64), path, sex, age, band,
    init (column index of initial evidence), diff (list of reference differentials)."""
    with _open_patients(path) as fh:
        df = pd.read_csv(fh, nrows=limit)
    n, m = len(df), len(schema.codes)
    X = np.zeros((n, m), dtype=np.int64)
    for c in schema.codes:  # defaults
        if schema.dtype[c] == "C":
            X[:, schema.col[c]] = schema.default[c]
    unknown = set()
    vidx = {c: {v: k for k, v in enumerate(schema.values[c])} for c in schema.codes}
    for r, items in enumerate(df["EVIDENCES"].values):
        multi = {}
        for item in ast.literal_eval(items):
            code, _, val = item.partition("_@_")
            j = schema.col.get(code)
            if j is None:
                unknown.add(code)
                continue
            t = schema.dtype[code]
            if t == "B":
                X[r, j] = 1
                continue
            if val not in vidx[code]:  # tolerate values missing from the dictionary
                vidx[code][val] = len(schema.values[code])
                schema.values[code].append(val)
            k = vidx[code][val]
            if t == "C":
                X[r, j] = k
            else:
                multi.setdefault(code, []).append(k)
        for code, ks in multi.items():
            X[r, schema.col[code]] = schema.set_id(code, ks)
    # children of an absent binary parent are not applicable
    for c in schema.codes:
        p = schema.parent[c]
        if p is not None and schema.dtype[p] == "B":
            X[X[:, schema.col[p]] == 0, schema.col[c]] = -1
    paths = df["PATHOLOGY"].map(schema.path_idx)
    if paths.isna().any():
        bad = sorted(set(df["PATHOLOGY"][paths.isna()]))
        raise ValueError(f"pathologies not in conditions file: {bad[:5]}")
    init = df["INITIAL_EVIDENCE"].map(lambda s: schema.col[str(s).partition("_@_")[0]]).values
    ages = df["AGE"].astype(int).values
    return {
        "X": X,
        "path": paths.astype(int).values,
        "sex": (df["SEX"].astype(str).str.upper() == "F").astype(int).values,
        "age": ages,
        "band": np.array([age_band(a) for a in ages]),
        "init": init.astype(int),
        "diff": df["DIFFERENTIAL_DIAGNOSIS"].values if "DIFFERENTIAL_DIAGNOSIS" in df else None,
        "unknown_codes": sorted(unknown),
    }


def save_encoded(enc, path):
    np.savez_compressed(path, **{k: v for k, v in enc.items() if k not in ("diff", "unknown_codes")})


def load_encoded(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}
