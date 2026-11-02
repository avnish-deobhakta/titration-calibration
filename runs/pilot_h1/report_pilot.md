# Pilot report

30 cases, 270 case-levels, 256 distinct prompts (14 levels identical to another level of the same case).

## Did the calls work?

| Model | Resolved model | OK | Failed | Truncated | Missing keys (mean) | Percent scale | Median s | p90 s |
|---|---|---|---|---|---|---|---|---|
| argon | gemini-4-argon | 256 | 0 | 0 | 0.0 | 0 | 8 | 11 |
| astra | gpt-6-astra | 256 | 0 | 0 | 0.0 | 0 | 13 | 16 |
| fable | claude-fable-5-1 | 256 | 0 | 0 | 0.0 | 0 | 7 | 12 |
| jev | typesafe/jev-1.13-20260917 | 256 | 0 | 0 | 0.0 | 0 | 0 | 0 |

## Tokens and cost

Projection assumes 300 cases at 8.5 distinct prompts per case (as in this pilot), one call per prompt per model.

| Model | Input tok (mean) | Output tok (mean) | Reasoning tok (mean / p90) | $ per call | Pilot $ | Projected full $ |
|---|---|---|---|---|---|---|
| argon | 819 | 774 | 59 / 182 | 0.009 | 2.40 | 24 ($48 after 30 Nov) |
| astra | 794 | 1,065 | 430 / 620 | 0.061 | 15.67 | 157 |
| fable | 1,308 | 767 | 101 / 482 | 0.051 | 13.17 | 132 |
| jev | n/a | n/a | n/a | see OpenRouter dashboard | | |

Language models only: pilot $31.23; projected full study $312 (standard rates; batch pricing where available is about half).

## First look (pilot cases; not for inference)

Truth is the naive Bayes posterior. KL is from truth to the model after mixing 1% uniform mass into the model. 'Conf' is the model's top probability; 'truth@top' is the true probability of the diagnosis the model ranked first. Conf above truth@top means overconfident.

| Level | True entropy | argon: entropy / KL / conf vs truth@top | astra: entropy / KL / conf vs truth@top | fable: entropy / KL / conf vs truth@top | jev: entropy / KL / conf vs truth@top |
|---|---|---|---|---|---|
| L0_demographics | 5.32 | 5.18 / 0.21 / 0.07 vs 0.06 | 4.37 / 0.81 / 0.15 vs 0.05 | 5.27 / 0.16 / 0.07 vs 0.05 | 2.78 / 2.67 / 0.38 vs 0.03 |
| L1_chief_complaint | 2.40 | 3.14 / 0.98 / 0.38 vs 0.37 | 2.49 / 1.43 / 0.51 vs 0.33 | 3.42 / 1.19 / 0.36 vs 0.29 | 1.35 / 2.95 / 0.68 vs 0.26 |
| L2_plus1 | 1.99 | 3.10 / 1.25 / 0.39 vs 0.35 | 2.40 / 1.60 / 0.53 vs 0.37 | 3.02 / 1.45 / 0.46 vs 0.34 | 1.24 / 2.97 / 0.73 vs 0.24 |
| L3_plus2 | 1.89 | 2.97 / 1.01 / 0.42 vs 0.41 | 2.42 / 1.55 / 0.53 vs 0.36 | 2.86 / 1.51 / 0.49 vs 0.38 | 1.31 / 2.68 / 0.71 vs 0.29 |
| L4_plus4 | 1.44 | 2.68 / 1.15 / 0.47 vs 0.46 | 2.30 / 1.50 / 0.54 vs 0.42 | 2.62 / 1.54 / 0.51 vs 0.46 | 1.33 / 2.56 / 0.68 vs 0.35 |
| L5_plus8 | 1.05 | 2.40 / 1.12 / 0.52 vs 0.55 | 1.99 / 1.46 / 0.61 vs 0.51 | 2.31 / 1.56 / 0.58 vs 0.54 | 1.36 / 2.21 / 0.68 vs 0.35 |
| L6_plus12 | 0.87 | 2.08 / 0.85 / 0.58 vs 0.63 | 1.72 / 1.34 / 0.68 vs 0.54 | 2.24 / 1.27 / 0.60 vs 0.58 | 1.36 / 1.92 / 0.68 vs 0.45 |
| L7_plus20 | 0.24 | 1.39 / 1.05 / 0.71 vs 0.68 | 1.45 / 1.36 / 0.72 vs 0.65 | 1.86 / 1.42 / 0.68 vs 0.59 | 1.47 / 2.15 / 0.64 vs 0.46 |
| L8_full | 0.12 | 0.81 / 0.57 / 0.83 vs 0.82 | 1.13 / 0.90 / 0.79 vs 0.73 | 1.62 / 0.79 / 0.70 vs 0.77 | 1.17 / 1.82 / 0.72 vs 0.67 |
