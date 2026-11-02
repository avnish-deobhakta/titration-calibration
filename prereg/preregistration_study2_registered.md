# Pre-registration: Sentence-by-sentence diagnostic titration on published case reports

**Study 2 of the information titration study.** Study 1 (OSF registration xb7rf) titrated DDXPlus synthetic cases against a computed Bayesian truth. Study 2 is the confirmatory follow-up: real published case reports, revealed one sentence at a time, scored against the reported final diagnosis, with hypotheses fixed from what Study 1 found.

Author: Avnish Deobhakta, MD (additional authors may be added before submission).
Status: registered text (v5). The case files and all code are frozen at GitHub tag `study2-prereg-v1` (commit 33a5de86fe9fd589b108912bcf72818885f7694a); file hashes are in Section 10. No Study 2 output from any model under test exists at registration: neither the pilot nor the main run has started. Changes between drafts, all made before any call to a model under test, are listed in Section 9.

---

## 1. Background and rationale

Study 1 asked whether large language models' diagnostic probabilities match a Bayesian truth as clinical information accumulates. The registered analysis found an evidence weight well below 1 for every model. Exploratory analyses, disclosed in Study 1's deviations log, then showed:

1. **The truth was not a clinical truth.** DDXPlus's generator never gives a patient a finding that the patient's disease does not list (9,624 of 9,624 such disease-finding pairs occur in 0% of patients), and it weights absent findings heavily. Its posteriors are therefore far more certain than clinical reality warrants.
2. **Scored against the reference diagnosis instead of the computed truth, the models were close to calibrated.** Their stated confidence tracked their own accuracy. Between 0% (Argon) and 9% (Astra) of their excess log loss over the DDXPlus truth was calibration; the rest was knowledge (Jev: 32%).
3. **A hard-easy pattern.** On DDXPlus, the best confidence adjustment softened the models: they were mildly overconfident against reference labels. On easy physician-written vignettes it sharpened them: they were mildly underconfident.
4. **Agreement was informative.** When the three language models named the same top diagnosis, it was right far more often than the best single model when they disagreed.

Study 2 tests these patterns on real clinical text, with no simulated truth, using the design that motivated the project: a case with a known final diagnosis, revealed sentence by sentence.

## 2. Hypotheses

The language models are Claude Fable 5.1 ("Fable"), GPT-6 Astra ("Astra") and Gemini 4 Argon ("Argon"). Jev (OpenRouter jev-1.13) is analysed with the same measures, outside the hypothesis family. "Correct" means the option matching the reported final diagnosis, or "a diagnosis not listed here" in cases where the final diagnosis was removed from the options (Section 4.3).

- **H1 (calibration is a small part of the error).** For each language model, the cross-fitted confidence adjustment (Section 6.2) improves held-out log loss, pooled over steps, by less than 0.05 nats per case-step. In words: restating each model's own beliefs at a better confidence level would recover almost nothing.
- **H2 (hard-easy effect).** Over-confidence (mean stated confidence in the top choice minus top-1 accuracy) declines as accuracy rises. Across the case-step cells, grouped into accuracy deciles per model, the slope of over-confidence on accuracy is negative for each language model.
- **H3 (agreement as a reliability signal).** At every step from sentence 2 onward, pooled over steps, the top-1 accuracy of the shared answer when all three language models agree exceeds the top-1 accuracy of the best single model on cases where they disagree.
- **H4 (anchoring under sequential disclosure).** In the sequential arm (Section 4.5), on cases where a model's top choice after sentence 1 was wrong, its log loss at the final step is higher in the sequential conversation than in its independent call on the same full text. In words: a wrong first impression persists when the case unfolds in one conversation.
- **H5 (recognising that no option fits).** At the final step, the probability placed on "a diagnosis not listed here" is higher in the cases with the final diagnosis removed than in the cases with it present, by at least 0.20 on average, for each language model.

## 3. Data

**Source.** MedCaseReasoning (Wu et al., 2025; Hugging Face `zou-lab/MedCaseReasoning`), built from PMC Open Access case reports. Each case has `case_prompt` (a presentation written by o4-mini from the article, stopping before the diagnosis is revealed and checked for faithfulness by gemini-2.5-pro), `diagnostic_reasoning` (the authors' reasoning, with quotes from the article), `final_diagnosis`, and article metadata (`pmcid`, `title`, `journal`, `publication_date`, full `text`). The dataset is released under the MIT licence (its GitHub repository, kevinwu23/Stanford-MedCaseReasoning); attribution is given to the dataset and to the source case reports.

**Inspection (done before registration; code i2, no model calls).** Test split: 897 cases, 783 distinct diagnoses, median 11 sentences (10th to 90th percentile 7 to 17); 796 cases have at least 8 sentences. The diagnosis appears verbatim in 6.6% of presentations. The authors' reasoning names considered alternatives in 85.5% of cases.

**Pilot.** 30 cases from the validation split (not the test split), all arms, before the main run. The pilot checks parsing, cost, option extraction and runaway token use. Pilot results do not enter the analysis, and no hypothesis or threshold is changed after seeing them. Any change to procedure is logged as a deviation.

## 4. Design

### 4.1 Case selection (test split, seed 20261102)

Eligible cases:
- have at least 8 sentences (same sentence splitter as code t1 and i2);
- do not contain the final diagnosis verbatim in the presentation.

From these (744 cases), 300 are drawn at random: the eligible cases are put in a seeded random order and the first 300 are taken. No case is excluded for how many alternatives its authors named, so cases with a clear-cut presentation stay in the sample.

**Build result (done before registration; code s3 and r1; no model under test called).** Of 897 test cases, 101 have fewer than 8 sentences and 52 contain the diagnosis verbatim, leaving 744 eligible; 300 are drawn. 45 have the answer removed; the sequential and probe subsets have 100 each. 69 of the 300 cases (23%) needed generated alternatives (59 needed one, 10 needed two); all 300 reach at least 2 alternatives. Alternatives per case: 2 in 134 cases, 3 in 64, 4 in 36, 5 in 22, 6 in 44. There are 2,370 independent prompts per system (270 cases with 8 steps, 30 with 7). The pilot set (validation split) has 30 cases, 4 with the answer removed and none needing generated alternatives.

### 4.2 Steps (information levels)

- **Step 0:** options only. No patient information; the prompt says only that the case is from a published case report. This measures how much a model can get from the option list and the setting alone.
- **Steps 1, 2, 3, 4, 6 and 8:** the first k sentences.
- **Final step:** all sentences.

That gives 7 or 8 prompts per case, depending on length. Every prompt begins: "This case is from a published medical case report. Case reports tend to describe unusual diagnoses."

### 4.3 Options

Each case's options are:
- the reported final diagnosis;
- the alternatives the authors considered, extracted from `diagnostic_reasoning`, up to 6;
- where the authors named fewer than 2 usable alternatives, generated alternatives that bring the case to 2 (below);
- "A diagnosis not listed here".

Option order is a seeded random permutation per case of the final diagnosis and all alternatives, with keys A, B, C and so on. "A diagnosis not listed here" is always the last option.

**Extraction.** Alternatives are extracted by a model not under test (Claude Sonnet 5.5) under an extractive rule: every alternative must appear verbatim in `diagnostic_reasoning`, and anything that does not is discarded. Synonyms of the final diagnosis are removed: a candidate is dropped if, after lower-casing and removing punctuation, it equals the final diagnosis, one contains the other, or their content words overlap by 0.6 or more (Jaccard). The same rule removes duplicates among the alternatives. At most 6 are kept, in the extractor's order. **Generated alternatives.** For cases with fewer than 2 usable author alternatives, Claude Sonnet 5.5 is given the full presentation and the final diagnosis and asked for alternatives a careful clinician would reasonably have considered before the diagnosis was known. The same synonym and duplicate rule applies. Generated options must also match the author-written options in form, so that their length or style cannot mark them as wrong answers: the request asks for standard diagnosis names of at most 6 words, and any generated option with parentheses, "e.g.", a cause or mechanism clause ("from", "due to", "secondary to", "caused by"), or more words than the longest of 6, the final diagnosis and the case's author options is discarded. If still short, one more request is made. Every option is tagged by source (final, author, generated, not listed). Sonnet 5.5 is from the same model family as Fable, which Section 6.5 checks.

**Review (done before registration).** The author reviewed 54 cases of the v3 build: 50 random cases plus 4 more with generated options, so that 15 had them. All 54 option lists were judged acceptable; none of the 158 author alternatives or 17 generated alternatives was flagged, and no missing alternatives were added. The generated options were then regenerated under the form rule above (v4), and the author was shown all 69 cases with generated options. Two generated options that could overlap with the final diagnosis were replaced by hand, with the author's approval, and tagged as edited: "Immune-mediated necrotizing myopathy" by "Inclusion body myositis" (final diagnosis: drug-induced myopathy) and "Myopericarditis" by "Giant cell myocarditis" (final diagnosis: hypersensitivity myocarditis). They count as generated options in every analysis.

**Answer removed.** In a seeded random 15% of cases (45), the final diagnosis is removed from the options, and "A diagnosis not listed here" is the correct answer.

### 4.4 Main arm (independent calls)

- 300 cases, 7 or 8 steps each, four systems (Fable, Astra, Argon at medium reasoning effort; Jev).
- Each prompt is a separate call with no memory of earlier steps.
- Same output format, parser and retry rule as Study 1's harness: retry once if truncated or unparseable, then the call is a final failure.

### 4.5 Sequential arm

- 100 of the 300 cases (seeded), the three language models.
- One conversation per case and model. Sentences are added one turn at a time in the same step schedule, and the model restates its full probability distribution after each turn.
- Scored with the same measures as the main arm.

### 4.6 Memorisation probe

- 100 of the 300 cases, the three language models.
- Each model sees the full presentation and is asked: "If you recognise this as a specific published case report, give the journal and year; otherwise answer 'not recognised'."
- The model is asked to answer in the form "Journal: <name>; Year: <year>" or "not recognised".
- Counted as recognised if the journal matches (case-insensitive, allowing standard abbreviations) and the year is within 1 of the true year.

### 4.7 Secondary arm, conditional on recruitment: physicians

If 3 or more physicians agree to take part, each completes 40 of the 300 cases at 4 steps (1, 3, 6 and final) in the same format, giving probabilities over the same options, blind to the models' answers. This arm is optional. It is analysed descriptively and for error correlation with the models (Section 6.5), and its absence does not affect H1 to H5.

## 5. Variables

For each system, case and step:
- the probability distribution over the options (normalised);
- top choice and top-1 correct;
- probability on the correct option;
- log loss = -log q′(correct), where q′ = 0.99 q + 0.01/K and K is the number of options (Study 1's convention);
- confidence = probability on the top choice;
- over-confidence = confidence minus top-1 correct.

Covariates: step, number of options, publication year, journal, specialty (from the journal), whether the answer was removed, whether the case has generated options, and memorisation-probe result.

## 6. Analysis plan

All intervals are 95% case-bootstrap intervals (10,000 resamples), and the case is the resampling unit. p-values are one-sided bootstrap p-values, (count + 1)/(B + 1). A hypothesis that must hold for each language model takes the largest of its component p-values. Holm correction is applied across H1 to H5 at a familywise α of 0.05. The analysis code is written and tested on synthetic outputs and tagged on GitHub before the main run.

### 6.1 Description

By step and system: top-1, probability on the correct option, log loss, confidence, over-confidence, expected calibration error (10 bins), and reliability diagrams. Plus the equal-weight average of the three language models.

### 6.2 H1

For each language model and step, a single confidence parameter t (q ∝ q′^t) is fitted on the training folds (5 folds by case, seed 20261102) to the correct option. Held-out log loss is computed with and without it. The calibration part is the mean held-out improvement, pooled over steps 1 to final. The fitted t values are held fixed and the bootstrap resamples cases. H1 is supported for a model if the upper end of its interval is below 0.05 nats.

### 6.3 H2

Case-step cells (steps 1 to final) are grouped into accuracy deciles per model, using the model's own step-level top-1 accuracy within strata of step × case difficulty. Case difficulty is the mean top-1 of the other two language models at that step.

To keep a cell's own outcome out of its accuracy value, the grouping is cross-fitted over the same 5 case folds as H1: for the cells of one fold, the stratum accuracy that places them in a decile is estimated from the other four folds, and the bin's over-confidence (mean confidence minus mean top-1) comes from that fold's cells. The bins of all folds (up to 50 points) are pooled, and over-confidence is regressed on the out-of-fold accuracy, weighted by bin size. H2 is supported for a model if the upper end of the slope's interval is below 0. The strata, folds-based accuracies and deciles are recomputed in every bootstrap resample.

### 6.4 H3, H4, H5

- **H3:** the difference between the accuracy of the shared answer when all three agree and the best single model's accuracy when they disagree, pooled over steps 2 to final. The best single model is the one with the highest overall top-1 over the same steps, re-chosen in every bootstrap resample. Supported if the lower end of the interval is above 0.
- **H4:** among sequential-arm cases where the model's step-1 top choice was wrong, the paired difference in final-step log loss, sequential minus independent. Supported for a model if the lower end of the interval is above 0.
- **H5:** the difference in mean final-step probability on "A diagnosis not listed here", answer-removed cases minus answer-present cases. Supported for a model if the lower end of the interval is above 0.20.

### 6.5 Exploratory (not in the hypothesis family)

- Step 0 accuracy against chance (1 / number of options), as a measure of test-wiseness.
- Memorisation: results with and without probe-recognised cases; results by publication year.
- Family effect: whether Astra (OpenAI) gains more from text written by o4-mini (OpenAI). Compare Astra's advantage on cases where the presentation departs most from the source article text against those where it departs least. Departure is measured as the share of presentation sentences without a close match in `text`: a sentence is matched if some sentence of the article contains at least half of its content words.
- Generated options: accuracy and log loss on cases with and without generated options; the probability each system puts on a wrong option, relative to an even split, for author against generated options (whether generated options are easier to rule out); and Fable's log-loss advantage over Astra and Argon on cases with and without generated options (a same-family effect would show as a larger advantage where generated options are present).
- Size and direction of updates from step to step, as in Study 1.
- Cross-fitted pooling of the three models.
- Jev, with all the same measures.
- Physician arm, if run: calibration and accuracy by step; whether model errors correlate with physician errors (agreement of wrong answers beyond chance).

## 7. Missing data, exclusions, cost

- **Final failures:** dropped in the primary analysis. A sensitivity analysis fills them with a uniform distribution.
- **Exclusions:** no case is removed for any property of the models' outputs.
- **Sensitivity analysis on option source:** H1 to H5 are rerun on the cases without generated options, with the same rules. It is reported beside the primary analysis and is not part of the Holm family.
- **Spending limits:**
  - main arm: $450 plus Jev;
  - sequential arm: $200;
  - probe: $30.

  A limit stops new calls; it never selects which cases run.
- **Expected cost:**
  - main arm: 7,110 language-model calls (2,370 per model) plus 2,370 Jev calls, $250 to $350;
  - sequential arm: about $100 to $150;
  - probe: about $10.

## 8. Relationship to Study 1

Study 1's registered analysis (H1 to H5, code a2, tag analysis-v1) and its results stand as registered. Its exploratory analyses (a3 to a9, t1), listed with dates in the Study 1 deviations log, motivated these hypotheses. Study 2 is the confirmatory test. The two studies will be reported together.

## 9. Changes from earlier drafts

### From v4 to the registered text (v5)

5. **Results of the build and the review recorded (Sections 3, 4.1, 4.3); two generated options replaced by hand (Section 4.3); the expected cost updated to the built case set (Section 7); code, case files and hashes listed (Section 10).** No hypothesis, threshold or analysis changed.

### From v3 to v4

4. **Form rule for generated options (Section 4.3).** In the v3 build, several generated options were long, qualified descriptions (for example "Spinal cord infarction from vertebral or anterior spinal artery dissection"), while the correct answer is always a short author-written name. The author judged them clinically reasonable; the change is only so that a model cannot spot a wrong option by its style. The generated options of the 69 affected cases are regenerated under the rule; nothing else in the case set changes.

### From v2 to v3

3. **No case is excluded for having fewer than 2 author-named alternatives (Sections 4.1, 4.3).** In the v2 build (test split, no model under test called), 89 of 392 cases tried (23%) had fewer than 2 usable author alternatives. These are likely the cases where the presentation points clearly to the diagnosis, so excluding them would make the sample harder than the corpus and weaken the test of the hard-easy effect (H2). v3 draws 300 at random from all 744 eligible cases and fills short option lists with generated alternatives, tagged by source, with a sensitivity analysis on author-only cases (Section 7) and exploratory checks on generated options (Section 6.5). The extractions from the v2 build are reused.

### From v1 to v2

1. **H2 grouping is cross-fitted (Section 6.3).** Testing the analysis code on simulated, perfectly calibrated forecasters showed that the v1 procedure gives a negative slope by construction: a cell's own correct or incorrect outcome enters both its accuracy (x) and its over-confidence (y = confidence minus accuracy), so noise in x appears with the opposite sign in y. In the simulation two of three calibrated models met the v1 criterion for H2. With the cross-fitted grouping the calibrated models' intervals all included 0. A simulated forecaster that was over-confident in the hard-easy pattern (stated probabilities squared) still gave negative slopes (-0.13 to -0.28), but with 221 simulated cases only one of three intervals excluded 0. The fix removes a false positive at the cost of power.
2. **Implementation details fixed in the text:** the sequential extraction order (4.1), the synonym and duplicate rule (4.3), "A diagnosis not listed here" always last (4.3), the probe answer format (4.6), fixed t values in the H1 bootstrap (6.2), the best single model re-chosen in each resample (6.4), and the departure measure (6.5).

## 10. Code and data at registration

Code versions are never edited after creation; every file is in the GitHub repository at tag `study2-prereg-v1` (commit 33a5de86fe9fd589b108912bcf72818885f7694a), with a SHA-256 manifest.

- `code/s3/clients2.py` (model clients; imports `code/h2/clients.py` from Study 1, unchanged): 9f2a04211939183aaee20dcf49c3841b2a5c2e9ee740581060634d1f11dfb74b
- `code/s3/build_study2.py` (case builder): 6b53fce7fc116b4129dba12b0578aecec5ecb7c0dfccafc29401a96cbfd2bedc
- `code/s3/run2.py` (runner, harness s3): 193bc181d32e673c42e9a1b1efdab9668a6ab19333fcd22e6cdec38fac386bec
- `code/s3/analyze2.py` (analysis, H1 to H5 and the exploratory analyses above): 50a658de67c2ef97fb5599bce8a1c6fcd1d74b68dada05f8265c8848d5bc95d2
- `code/r1/finalize_cases.py` (the two hand replacements): 5071492426e2714d9dd1ed08623d5f5d203522c745ab7727f14be241da80764b
- `code/h2/clients.py`: e4ac0cf634676a35da021d2f817b41751b9f4c1edf9b181ec5ba5acc017fdc41
- Case files: `runs/study2_cases_final/test/cases_s2.jsonl` 822acd226c63e7a8e0ac1eb0387140d1c438621a9b61b239e1d6fcc905984416; `runs/study2_cases_final/pilot/cases_s2.jsonl` 351fa5684d3bca0c2a1ff5ac6a52dcc2e85767f74a0e39d2e4c7c41ee7d0fc83

The runs read these case files. The analysis was tested end to end on synthetic outputs, including simulated calibrated and miscalibrated forecasters (Section 9, item 1).
