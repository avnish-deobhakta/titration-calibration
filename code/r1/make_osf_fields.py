"""Study 2: OSF form fields (version r1). Splits the registered pre-registration text into the fields of the OSF
Preregistration template, so the form holds exactly the registered text.

  python make_osf_fields.py --md preregistration_study2_registered.md --commit SHA --out osf_fields_study2.json
"""
import argparse
import json
import re

TITLE = "Sentence-by-sentence diagnostic titration on published case reports: calibration of large language models (Study 2)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = open(a.md, encoding="utf-8").read()
    if "{" + "COMMIT}" in s or "{SHA_" in s:
        raise SystemExit("the registered text still has placeholders; stop and ask Claude")
    sec = {m.group(2).strip(): m.group(3).strip()
           for m in re.finditer(r"^(#{2,3}) (.+?)\n(.*?)(?=^#{2,3} |\Z)", s, re.S | re.M)}
    g = sec.__getitem__
    tag = f"GitHub tag study2-prereg-v1 (commit {a.commit})"
    F = {
        "title": TITLE,
        "description": ("Study 2 of the information titration study (Study 1: OSF registration xb7rf). Real published case "
                        "reports from MedCaseReasoning are revealed to language models one sentence at a time, and their "
                        "probability distributions over a per-case option list are scored against the reported final "
                        "diagnosis. Confirmatory tests of five hypotheses fixed from Study 1's findings: calibration is a small "
                        "part of the error, a hard-easy effect, agreement as a reliability signal, anchoring under sequential "
                        f"disclosure, and recognising when no option fits. Code and case files: {tag}."),
        "hypotheses": g("1. Background and rationale") + "\n\n" + g("2. Hypotheses"),
        "study type": {"choice": "Observational"},
        "blinding": {"choice": ["No blinding"]},
        "is there any additional blinding in this study": (
            "Not applicable to model calls: the models never see the final diagnosis except as one unlabelled option. "
            "The analysis code was written and tested on synthetic outputs and frozen at the GitHub tag before any model "
            "output existed. If the optional physician arm runs, physicians are blind to the models' answers."),
        "study design": "\n\n".join([
            "Steps (information levels)\n" + g("4.2 Steps (information levels)"), "Options\n" + g("4.3 Options"),
            "Main arm (independent calls)\n" + g("4.4 Main arm (independent calls)"),
            "Sequential arm\n" + g("4.5 Sequential arm"), "Memorisation probe\n" + g("4.6 Memorisation probe"),
            "Secondary arm, conditional on recruitment: physicians\n"
            + g("4.7 Secondary arm, conditional on recruitment: physicians")]),
        "randomization": (
            "All random choices use seed 20261102 and are fixed in the case files before registration: case selection (a "
            "seeded order of the 744 eligible test cases, first 300 taken), the 45 answer-removed cases, the sequential and "
            "probe subsets (100 each), option order within each case, the 50 review cases, and the 5 case folds used in H1 "
            "and H2. Bootstrap resampling (10,000 case resamples) uses the same seed."),
        "explanation of existing data": (
            "No output from any model under test exists for Study 2 at registration; neither the 30-case pilot (validation "
            "split) nor the main run has started. What exists: the public MedCaseReasoning dataset; an inspection of it (code "
            "i2, no model calls); the case build, in which a model not under test (Claude Sonnet 5.5) extracted author-named "
            "alternatives and wrote alternatives where fewer than 2 were named; and the author's review of 54 option lists. "
            "Study 1 (OSF xb7rf, DDXPlus) is complete, and its exploratory results motivated these hypotheses; they are "
            "summarised under Hypotheses."),
        "data collection procedures": (
            "Data source\n" + g("3. Data") + "\n\nCase selection\n" + g("4.1 Case selection (test split, seed 20261102)")
            + "\n\nCalls are made from Google Colab by the runner (code/s3/run2.py, harness s3) at the tagged commit, with "
            "the language models at medium reasoning effort (Jev has no effort setting). Every call is logged with its "
            "tokens, cost, stop reason and the model's raw output; reruns resume and never repeat a successful call."),
        "sample size": (
            "Main arm: 300 cases, 2,370 case-steps per system (7 or 8 steps per case), four systems: 7,110 language-model "
            "calls and 2,370 Jev calls. Sequential arm: 100 cases, three language models, one conversation each (7 or 8 "
            "turns). Probe: 100 cases, three language models. Pilot: 30 validation cases, all arms, not analysed."),
        "sample size rationale": (
            "No formal power analysis. The sample is set by budget (the spending limits) and matches Study 1's 300 cases. "
            "Simulations of the analysis on synthetic outputs (221 to 300 cases) showed that the H1, H3, H4 and H5 tests "
            "recover planted effects and stay unsupported when none are planted, and that the cross-fitted H2 test has "
            "modest power (with 221 simulated cases, one of three planted over-confident forecasters reached significance)."),
        "stopping rule": (
            "Data collection stops when every planned call has succeeded or failed after its one retry, or when an arm's "
            "spending limit is reached (main $450 plus Jev, sequential $200, probe $30). A limit stops new calls only; calls "
            "run in case order and the limit never selects which cases run."),
        "manipulated variables": (
            "- Step (information level): 0 (options only), 1, 2, 3, 4, 6, 8 sentences, and final (all sentences).\n"
            "- Answer present or removed from the options (45 of 300 cases removed, seeded).\n"
            "- Disclosure mode: independent calls (main arm) or one conversation per case (sequential arm, 100 cases).\n"
            "- System: Fable, Astra, Argon, Jev."),
        "measured variables": g("5. Variables"),
        "indices": (
            "q is a system's normalised distribution over a case's K options; q' = 0.99 q + 0.01/K. Log loss = "
            "-log q'(correct). Confidence = max q. Over-confidence = confidence minus top-1 correct. Calibration part (H1) "
            "= mean held-out log-loss improvement from the cross-fitted confidence parameter t (q proportional to q'^t). "
            "Expected calibration error uses 10 equal-width bins."),
        "statistical models": "\n\n".join([g("6. Analysis plan"), "Description\n" + g("6.1 Description"),
                                           "H1\n" + g("6.2 H1"), "H2\n" + g("6.3 H2"),
                                           "H3, H4, H5\n" + g("6.4 H3, H4, H5")]),
        "transformations": (
            "Each output is parsed with Study 1's parser (last JSON object; option keys or names; a 0 to 100 scale is "
            "rescaled) and renormalised to sum to 1; a missing option counts as 0. q' mixes in 1% uniform before any "
            "logarithm. The equal-weight average of the three language models is formed where all three answered."),
        "inference criteria": (
            "Each hypothesis has its decision rule in Statistical models (an interval bound against 0, 0.05 nats, or 0.20). "
            "One-sided bootstrap p-values, (count + 1)/(B + 1) with B = 10,000; a hypothesis that must hold for each "
            "language model takes the largest of its models' p-values. Holm correction across H1 to H5 at familywise "
            "alpha 0.05."),
        "data exclusion": (
            "No case is removed for any property of the models' outputs. Eligibility (at least 8 sentences; diagnosis not "
            "verbatim in the presentation) was applied before the draw. Pilot cases come from the validation split and are "
            "never analysed."),
        "missing data": (
            "A call that is truncated or unparseable is retried once; if it fails again it is a final failure. Final "
            "failures are dropped in the primary analysis; a sensitivity analysis fills them with a uniform distribution. "
            "A sequential conversation stops at a turn that fails twice; its earlier turns are kept, and H4 uses only cases "
            "with both a valid step-1 turn and a valid final turn."),
        "exploratory analysis": (g("6.5 Exploratory (not in the hypothesis family)")
                                 + "\n\nSensitivity analysis on option source: H1 to H5 rerun on the cases without "
                                 "generated options, reported beside the primary analysis and not part of the Holm family."),
        "other": ("Full text of this registration: preregistration_study2_registered.md in the OSF project. Code, case "
                  f"files and a SHA-256 manifest: {tag}, also uploaded to the OSF project as a zip.\n\n"
                  "Relationship to Study 1\n" + g("8. Relationship to Study 1")
                  + "\n\nCost\n" + g("7. Missing data, exclusions, cost").split("- **Spending limits:**")[1].strip()
                  + "\n\nChanges between drafts (all before any call to a model under test)\n"
                  + "\n\n".join(g(k) for k in ("From v4 to the registered text (v5)", "From v3 to v4", "From v2 to v3",
                                               "From v1 to v2"))
                  + "\n\nCode and data at registration\n" + g("10. Code and data at registration")),
    }
    json.dump(F, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(F)} fields written to {a.out}")


if __name__ == "__main__":
    main()
