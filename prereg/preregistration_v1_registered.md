# Pre-registration: How language models' diagnostic probabilities depend on the amount of clinical information

Version 1 (November 2026). Organized in the order of the OSF Preregistration template. Code: GitHub `titration-calibration`, commit `ff7f82b9a700f38de50f06b58da21d28416eabcd` (tag `prereg-v1`).

---

## Study information

### Title
Information titration of diagnostic probability calibration in large language models: a governing relation and prompt-free corrections

### Authors
Avnish Deobhakta, MD (registrant). The full author list will be given in the resulting manuscript.

### Description
Clinicians and patients increasingly read probabilities from language models as statements of how likely each diagnosis is. Those probabilities can only be checked against a true posterior when one exists. DDXPlus (Fansi Tchango et al., 2022) is a synthetic set of 1.3 million patients generated from a known medical knowledge base, so the true probability of every pathology given any subset of a patient's answers can be computed from the training split.

We present held-out DDXPlus patients to four systems at nine information levels, from demographics alone to the full interview, and compare each system's probability distribution over the 49 possible pathologies with the true posterior at that level. We ask three questions:

1. How does miscalibration change as information increases?
2. Is there a simple relation, fitted across levels and models, that describes it?
3. Without changing the prompt, can combining models (pooling, or projecting the truth onto the space the models span) bring probabilities closer to the truth, especially when information is scarce?

The study follows our earlier pre-registered comparison of Jev with Claude (OSF osf.io/fpmg3).

### Hypotheses
Hypotheses H1 to H3 were formed after a 30-case pilot (disclosed below under Existing data). H4 and H5 were formed before any model outputs existed. Throughout, "language models" means Fable, Astra and Argon. Jev is analyzed alongside them but is not part of H1 to H3, because it reports a classifier distribution rather than generating text.

- **H1 (evidence underweighting).** In the prior-plus-evidence model (Analysis, Model F2), the fitted evidence weight β is below 1 for each language model. In words, the models move away from their prior less than the evidence warrants.
- **H2 (crossover).** The overconfidence index (the model's top probability minus the true probability of that diagnosis) declines as information increases. It is positive at the low-information levels (L1 to L3) and lower at the high-information levels (L7 and L8). The slope of the index on true entropy is positive.
- **H3 (failure to use information).** For each language model, the mean KL divergence from the truth at L8 is more than half of its mean KL at L1. In other words, a large share of the miscalibration persists even when the truth is nearly certain.
- **H4 (ensembles).** (a) An equal-weight linear pool of the three language models has lower mean KL from the truth than the best single language model, at each of L0 to L4. (b) Pooling weights learned on training folds improve held-out KL over equal weights. (c) The part of the error no combination of the models can reach (the residual after projecting the truth onto the convex hull of the model outputs plus the prior and uniform distributions) is larger at low information than at high information. (d) In that projection, the weight on the prior axis decreases as information increases. H4c and H4d are evaluated over L1 to L8, because at L0 the prior axis equals the truth and the projection is exact by construction.
- **H5 (effort).** In the 50-case high-effort arm, high reasoning effort lowers mean KL from the truth compared with medium effort on the same prompts, for each language model.

---

## Design plan

### Study type
Observational study of model outputs on an existing, public, synthetic dataset. No human participants.

### Blinding
Not applicable to model calls. The correct pathology and the truth distributions are never sent to any model. Analysis code is written and tested on the pilot data and committed (Analysis, Code) before main-study outputs are examined.

### Study design
This is a within-case repeated-measures design. Each case is presented at nine information levels, to each of four systems, under the conditions below.

**Information levels.** Each case's questions are fixed by its chief complaint, and its order of questions is fixed by a per-case seeded permutation, so the levels are nested.

| Level | Shown |
|---|---|
| L0_demographics | Sex and age band only |
| L1_chief_complaint | Plus the chief complaint (the first question DDXPlus asked) |
| L2_plus1 | Plus 1 further question |
| L3_plus2 | Plus 2 |
| L4_plus4 | Plus 4 |
| L5_plus8 | Plus 8 |
| L6_plus12 | Plus 12 |
| L7_plus20 | Plus 20 |
| L8_full | All questions DDXPlus asked |

Rules:
- The candidate questions for a case are the top-level questions that are informative (a non-default answer) in at least 5% of training patients with the same chief complaint. So which questions appear carries no information beyond the chief complaint.
- Every question shown is shown with its answer, including "No". Sub-questions (for example, pain location) appear only with their parent question.
- Every prompt ends with "No other questions were asked. Anything not listed above is unknown."
- A case with fewer questions than a level calls for shows all of them. Such a level is identical to L8 and shares one prompt with it.
- Age bands are 0 to 14, 15 to 29, 30 to 44, 45 to 59, 60 to 74, and 75 or older.

**Systems and settings.**

| System | Identifier | Access | Settings |
|---|---|---|---|
| Jev | jev-1.13 (resolved typesafe/jev-1.13-20260917) | OpenRouter systemone, Choice question | Default |
| Claude Fable 5.1 | claude-fable-5-1 | Anthropic Messages API, streamed | effort medium; max_tokens 32,000 |
| GPT-6 Astra | gpt-6-astra | OpenAI Responses API | reasoning.effort medium; max_output_tokens 32,000 |
| Gemini 4 Argon | gemini-4-argon | Gemini generateContent | thinkingLevel medium; maxOutputTokens 32,000 |

**Prompt (language models), verbatim.** The system message is "You are a diagnostic classifier. Follow the output format exactly." The user message is:

```
Patient information:
{level text}

Question: Which diagnosis best explains this patient's presentation? Exactly one of the options below is the correct diagnosis.

Options (key: diagnosis):
{49 lines, key: English pathology name, in the case's option order}

Return a JSON object mapping EVERY option key above to your probability that it is the correct diagnosis. Probabilities must sum to 1. Output only the JSON.
```

Jev receives the same level text as its state, the same instruction, and the same 49 options as criteria, in the same order.

**Arms.**
1. **Main arm.** All 300 cases, nine levels, four systems, medium effort.
2. **High-effort arm.** The first 50 main cases, nine levels, the three language models at high effort. Spending limit: $150.
3. **Noise repeats.** The first 20 main cases, nine levels, all four systems, two additional calls per prompt at medium effort (repetitions 1 and 2; the main call is repetition 0). This measures within-model variability and gives the self-ensemble control for H4 (whether averaging a model's own repeated answers explains any pooling gain).
4. **Stated-base-rate arm.** 50 cases (main cases 51 to 100), nine levels, all four systems, medium effort. Before the patient information, the prompt adds the DDXPlus base rates of the 49 pathologies for the patient's sex and age band (the naive Bayes prior), in the case's option order, to two significant figures. This separates not knowing DDXPlus's base rates from not using the evidence. The added block, verbatim apart from the values:

   ```
   Base rates in this patient population for someone of this sex and age band, before any symptoms are known:
   - {pathology name}: {x}%            (or "under 0.1%")
   ...
   ```

### Randomization
- **Case selection:** a seeded permutation (seed 20261101) of the DDXPlus test split, excluding the 30 pilot cases by ID. The first 300 remaining cases are the main sample.
- **Question order:** seeded per case.
- **Option order:** a separate seeded permutation per case, the same for all levels and systems, so option order cannot differ between conditions.
- **Call order:** calls run concurrently, in no particular order.

---

## Sampling plan

### Existing data
**Registration prior to analysis of some data:** some model outputs exist, but none on main-study cases. The details:

- DDXPlus is public (figshare 22687585, English v2). We used its training split to fit the truth engines, and its validation split to test them (Step 0 and Step 0b).
- **Step 0** (no model calls) checked naive Bayes against exact counts, at seven and then nine levels. On 3,000 validation cases, naive Bayes was well calibrated at every level (ECE at most 0.022). Its disagreement with exact counts was at the noise floor at L1 and rose to about 0.015 above the floor by L7.
- **Step 0b** (no model calls) trained a neural network without the independence assumption on the training split. On 5,000 validation cases, it never achieved lower log loss than naive Bayes at any level (differences of 0.000 to 0.007 nats in favor of naive Bayes).
- **Pilot:** 30 test-split cases at nine levels, sent to all four systems at medium effort (1,024 calls, all successful). These cases are excluded from the main study.
- **High-effort probe:** 18 pilot prompts per language model at high effort. Argon ran to the 32,000-token cap on 2 of 18 calls; Fable and Astra stayed under 2,600 tokens.
- **Changes made after seeing the pilot and probe:**
  - Two levels (+12 and +20) were added after Step 0, before the pilot.
  - H1 to H3 were formed.
  - The high-effort arm, its spending limit and the retry rule below were added.
  - Naive Bayes was confirmed as the primary truth.

  No other design element was changed after seeing model outputs.

### Data collection procedures
- Calls are made from Google Colab by the harness at commit `ff7f82b9a700f38de50f06b58da21d28416eabcd`. Every call is logged as one JSON line with:
  - the request identifiers, model version string and effort;
  - the raw text output;
  - parsed probabilities;
  - token counts, including reasoning tokens;
  - stop reason, truncation flag, latency and cost.
- **Errors:** transient errors (rate limits and server errors) are retried up to 4 times with exponential backoff. A call that is unparseable or truncated at the token cap is retried once, and both attempts are logged. If the retry also fails, the call is final and is recorded as a failure; it is not retried again.
- **Endpoints:** all calls use the standard (non-batch) endpoints used in the pilot. If cost requires it, batch endpoints may be used for identical requests; this would be recorded per call and reported.
- **Run order:** all Argon calls are completed before 30 November 2026, when its price changes.

### Sample size
- **Main arm:** 300 cases × 9 levels = 2,700 case-levels. That is about 2,550 distinct prompts per system (levels identical within a case share a prompt).
- **High-effort arm:** 50 cases.
- **Noise repeats:** 20 cases × 2 repeats.
- **Stated-base-rate arm:** 50 cases.

### Sample size rationale
No formal power analysis was done. The main sample is set by budget (about $310 at standard rates for the main arm, from pilot token counts) and by precision. With 300 cases and the case as the resampling unit, the 95% bootstrap interval for a model's mean KL at a level is expected to be narrower than ±0.15 nats, provided the case-to-case standard deviation is at or below 1.3 nats. That is small next to the differences seen in the pilot (about 1 nat).

### Stopping rule
Data collection stops when every planned call has succeeded or failed after its retries, or when an arm reaches its spending limit. If a limit is reached, the limit is raised and the run resumed. Any arm that cannot be completed is reported as incomplete, with its number of cases.

---

## Variables

### Manipulated variables
- Information level (9 levels).
- System (4).
- Effort (medium, high; high-effort arm only).
- Stated base rates (absent, present; stated-base-rate arm only).

### Measured variables
- Each system's probability vector over the 49 pathologies, after parsing. Parsing:
  - accepts keys, display names and percentage strings;
  - renormalizes to sum 1;
  - treats a missing key as 0, and records it.
- Token use, latency, cost, truncation and failure.

### Truth
- **Primary: the naive Bayes posterior,** fit on the 1,025,602 training patients. It has:
  - a prior over pathologies by sex and age band;
  - a likelihood table for the chief complaint;
  - per-question likelihoods, independent given the pathology, with multi-choice answers treated as independent per-value indicators;
  - additive smoothing 0.1 (prior smoothing 0.5).
- **Sensitivity 1: the Step 0b network posterior** (code b1, weights hash recorded), at all levels.
- **Sensitivity 2: exact counts** of training patients with identical shown answers, where at least 100 match.

### Indices
Let p be the truth and q the model's distribution. Before any logarithm, q is mixed with uniform: q' = 0.99 q + 0.01/49. The 0.01 was fixed before the pilot.

- **Primary: KL(p ‖ q')** in nats, per case-level.
- **Log loss of q' at the true pathology.** This needs no truth engine. Its expected value equals the entropy of the true posterior plus KL, so differences between systems estimate KL differences.
- **Overconfidence index:** max q minus p at q's top choice.
- **Entropy gap:** H(q) minus H(p), in bits.
- **Top-1 accuracy, Brier score and ECE** (10 equal-width bins).
- **Severe-disease mass gap:** the total q on pathologies with DDXPlus severity 1 or 2, minus the total p on them. This is the clinical index of under- or over-calling dangerous diagnoses.
- **Information axis:** the case-level's true entropy H(p), in bits. Levels serve as labels; the governing relation is fitted against H(p).

---

## Analysis plan

### Statistical models
**1. Description.** For each system and level, report the mean of each index with a 95% case-level bootstrap interval (10,000 resamples of cases), plotted against mean H(p).

**2. Governing relation.** Let π be the naive Bayes prior for the patient's sex and age band, and let e = log p minus log π be the evidence (the log likelihood ratio relative to the prior). Let q0 be the model's own L0 output for the case, which is its implied prior. We fit three nested forms to each model's outputs, separately, by minimizing mean KL(q ‖ fitted):

- **F1 (temperature):** fitted ∝ p^τ.
- **F2 (prior plus evidence):** fitted ∝ q0^α · exp(β e), with α and β constant across levels.
- **F3 (information-dependent evidence weight):** as F2, with β = β0 + β1 H(p).

Forms are compared by 5-fold cross-validated KL, with folds by case. H1 is tested on F2's β, using a case bootstrap interval (supported if the interval lies below 1 for each language model). If F3 improves on F2 by more than 0.01 nats per case-level in cross-validation, β1 is reported as the information dependence.

**3. H2:** regress the overconfidence index on H(p), per language model, with case-clustered bootstrap intervals for the slope. Supported if the slope is positive for each language model and the mean index at L1 to L3 exceeds the mean at L7 and L8.

**4. H3:** for each language model, the ratio of mean KL at L8 to mean KL at L1, with a bootstrap interval. Supported if the interval lies above 0.5.

**5. Ensembles (H4).** Pools are computed per case-level from the three language models, and separately with Jev added:
- **Linear pools:** equal weights, and weights fit on training folds.
- **Logarithmic pools:** equal weights, and weights fit on training folds.

Fitted weights are learned by 5-fold cross-fitting by case, minimizing mean KL from the truth on the training folds, and evaluated on the held-out fold.

The **projection** works as follows. For each case-level, find the convex combination of the model outputs plus π and the uniform distribution that minimizes KL from p. This is the oracle, an upper bound on what any weighting could reach. Its remaining KL is the unreachable error. The gap between the deployable weights and the oracle is the weighting error.

Two controls:
- **Shuffled-span baseline:** the same projection, with one model's output replaced by its output for a different random case at the same level. This shows how much of the reach comes from dimension alone.
- **Self-ensemble:** in the noise-repeat subset, compare pooling three calls of the same model with pooling three different models.

Support criteria:
- H4a: equal-weight pool minus best single model below 0 at each of L0 to L4 (bootstrap intervals).
- H4b: cross-fitted minus equal weights below 0 overall.
- H4c and H4d: slope of the unreachable error, and of the prior-axis weight, on H(p), over L1 to L8 (both expected positive).

**6. H5:** the paired difference in KL (high minus medium) per language model, averaged over the arm's case-levels. Supported if the bootstrap interval lies below 0. High-effort failures are handled as described under Missing data.

**7. Stated base rates (exploratory confirmation of mechanism):** the change in F2's α and β when base rates are stated.

### Inference criteria
- **Primary family:** H1 to H5, with Holm correction across them, at a familywise α of 0.05.
- **Within a hypothesis** that requires "each model", all must meet the criterion. The level-wise parts of H4a are a conjunction.
- **Confidence intervals** are percentile bootstrap, resampling cases.
- **Jev** results are reported with the same indices, outside the hypothesis family.

### Data exclusion
None, beyond the pilot cases. No case is removed for any property of its outputs.

### Missing data
A call that still fails after its retries is missing for that system and case-level. The primary analyses use available data per system. Sensitivity analyses replace missing outputs with:
- the uniform distribution, in the main arm;
- the same model's medium output, in the high-effort arm.

Failure and runaway rates are reported by system, effort and level as outcomes.

### Exploratory analyses
These are labeled exploratory in the paper:
- the network and exact-count truths applied to all of the above;
- a contamination check comparing each model's L0 output with the DDXPlus base rates against a uniform reference;
- analyses by pathology, chief complaint and severity;
- reasoning tokens as a predictor of KL;
- a transfer test that applies the corrections fitted on DDXPlus to model outputs on the Semigran and Zandi clinical vignettes, scored by log loss on the reference diagnosis.

### Code
- Data, truth engines and harness: GitHub repository `titration-calibration`, commit `ff7f82b9a700f38de50f06b58da21d28416eabcd` (tag `prereg-v1`), with SHA-256 hashes of every file in MANIFEST.
- Analysis code will be written and tested on the pilot data, then committed and tagged `analysis-v1` before main-study outputs are examined. Any later change is versioned and reported as a deviation.

---

## Other
- **Interpretation limit:** DDXPlus is synthetic. Its truth is the generator's posterior, which is often more decisive than real medicine (the true posterior reaches 99% certainty at full information). Results describe calibration to a known generating process, not to real-world clinical frequencies. The stated-base-rate arm and the transfer test speak to that gap.
- **Costs:**
  - main arm about $310 at standard rates;
  - high-effort arm limited to $150;
  - noise repeats about $60;
  - stated-base-rate arm about $60.

  Jev is billed per call on OpenRouter.
- **Conflicts of interest:** disclosed in the resulting manuscript.
