# Pre-registration (draft v1): Sentence-by-sentence diagnostic titration on published case reports

**Study 2 of the information titration study.** Study 1 (OSF registration xb7rf) titrated DDXPlus synthetic cases against a computed Bayesian truth. Study 2 is the confirmatory follow-up: real published case reports, revealed one sentence at a time, scored against the reported final diagnosis, with hypotheses fixed from what Study 1 found.

Author: Avnish Deobhakta, MD (additional authors may be added before submission).
Status: DRAFT for author review. Not yet registered. No Study 2 model outputs exist.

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

**Source.** MedCaseReasoning (Wu et al., 2025; Hugging Face `zou-lab/MedCaseReasoning`), built from PMC Open Access case reports. Each case has `case_prompt` (a presentation written by o4-mini from the article, stopping before the diagnosis is revealed and checked for faithfulness by gemini-2.5-pro), `diagnostic_reasoning` (the authors' reasoning, with quotes from the article), `final_diagnosis`, and article metadata (`pmcid`, `title`, `journal`, `publication_date`, full `text`). The dataset card lists an open licence; attribution is given to the dataset and to the source case reports.

**Inspection (done before registration; code i2, no model calls).** Test split: 897 cases, 783 distinct diagnoses, median 11 sentences (10th to 90th percentile 7 to 17); 796 cases have at least 8 sentences. The diagnosis appears verbatim in 6.6% of presentations. The authors' reasoning names considered alternatives in 85.5% of cases.

**Pilot.** 30 cases from the validation split (not the test split), all arms, before the main run. The pilot checks parsing, cost, option extraction and runaway token use. Pilot results do not enter the analysis, and no hypothesis or threshold is changed after seeing them. Any change to procedure is logged as a deviation.

## 4. Design

### 4.1 Case selection (test split, seed 20261102)

Eligible cases:
- have at least 8 sentences (same sentence splitter as code t1 and i2);
- do not contain the final diagnosis verbatim in the presentation;
- have at least 2 alternatives that can be extracted verbatim from `diagnostic_reasoning` (Section 4.3).

From these, 300 cases are drawn at random.

### 4.2 Steps (information levels)

- **Step 0:** options only. No patient information; the prompt says only that the case is from a published case report. This measures how much a model can get from the option list and the setting alone.
- **Steps 1, 2, 3, 4, 6 and 8:** the first k sentences.
- **Final step:** all sentences.

That gives 7 or 8 prompts per case, depending on length. Every prompt begins: "This case is from a published medical case report. Case reports tend to describe unusual diagnoses."

### 4.3 Options

Each case's options are:
- the reported final diagnosis;
- the alternatives the authors considered, extracted from `diagnostic_reasoning`, between 2 and 6 of them;
- "A diagnosis not listed here".

Option order is a seeded random permutation per case.

**Extraction.** Alternatives are extracted by a model not under test (Claude Sonnet 5.5) under an extractive rule: every alternative must appear verbatim in `diagnostic_reasoning`, and anything that does not is discarded. Synonyms of the final diagnosis are removed. The author reviews 50 random cases before the main run and records agreement.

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

Covariates: step, number of options, publication year, journal, specialty (from the journal), whether the answer was removed, and memorisation-probe result.

## 6. Analysis plan

All intervals are 95% case-bootstrap intervals (10,000 resamples), and the case is the resampling unit. p-values are one-sided bootstrap p-values, (count + 1)/(B + 1). A hypothesis that must hold for each language model takes the largest of its component p-values. Holm correction is applied across H1 to H5 at a familywise α of 0.05. The analysis code is written and tested on synthetic outputs and tagged on GitHub before the main run.

### 6.1 Description

By step and system: top-1, probability on the correct option, log loss, confidence, over-confidence, expected calibration error (10 bins), and reliability diagrams. Plus the equal-weight average of the three language models.

### 6.2 H1

For each language model and step, a single confidence parameter t (q ∝ q′^t) is fitted on the training folds (5 folds by case, seed 20261102) to the correct option. Held-out log loss is computed with and without it. The calibration part is the mean held-out improvement, pooled over steps 1 to final. H1 is supported for a model if the upper end of its interval is below 0.05 nats.

### 6.3 H2

Case-step cells (steps 1 to final) are grouped into accuracy deciles per model, using the model's own step-level top-1 accuracy within strata of step × case difficulty. Case difficulty is the mean top-1 of the other two language models at that step.

Over-confidence is regressed on accuracy across cells, weighted by cell size. H2 is supported for a model if the upper end of the slope's interval is below 0.

### 6.4 H3, H4, H5

- **H3:** the difference between the accuracy of the shared answer when all three agree and the best single model's accuracy when they disagree, pooled over steps 2 to final. The best single model is the one with the highest overall top-1. Supported if the lower end of the interval is above 0.
- **H4:** among sequential-arm cases where the model's step-1 top choice was wrong, the paired difference in final-step log loss, sequential minus independent. Supported for a model if the lower end of the interval is above 0.
- **H5:** the difference in mean final-step probability on "A diagnosis not listed here", answer-removed cases minus answer-present cases. Supported for a model if the lower end of the interval is above 0.20.

### 6.5 Exploratory (not in the hypothesis family)

- Step 0 accuracy against chance (1 / number of options), as a measure of test-wiseness.
- Memorisation: results with and without probe-recognised cases; results by publication year.
- Family effect: whether Astra (OpenAI) gains more from text written by o4-mini (OpenAI). Compare Astra's advantage on cases where the presentation departs most from the source article text against those where it departs least. Departure is measured as the share of presentation sentences without a close match in `text`.
- Size and direction of updates from step to step, as in Study 1.
- Cross-fitted pooling of the three models and the base-rate statement.
- Jev, with all the same measures.
- Physician arm, if run: calibration and accuracy by step; whether model errors correlate with physician errors (agreement of wrong answers beyond chance).

## 7. Missing data, exclusions, cost

- **Final failures:** dropped in the primary analysis. A sensitivity analysis fills them with a uniform distribution.
- **Exclusions:** no case is removed for any property of the models' outputs.
- **Spending limits:**
  - main arm: $450 plus Jev;
  - sequential arm: $200;
  - probe: $30.

  A limit stops new calls; it never selects which cases run.
- **Expected cost:**
  - main arm: about 7,500 language-model calls, $250 to $350;
  - sequential arm: about $100 to $150;
  - probe: about $10.

## 8. Relationship to Study 1

Study 1's registered analysis (H1 to H5, code a2, tag analysis-v1) and its results stand as registered. Its exploratory analyses (a3 to a9, t1), listed with dates in the Study 1 deviations log, motivated these hypotheses. Study 2 is the confirmatory test. The two studies will be reported together.
