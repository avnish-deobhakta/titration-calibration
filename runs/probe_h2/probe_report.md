# High-effort probe

Each model got the same prompts at high effort that it already answered at medium in the pilot, spread across all levels. Hard cap per call: 32,000 output tokens; timeout 900 s.

## Did it work, and how close to the limits?

| Model | Effort recorded | OK | Failed | Truncated | Output tokens max (% of cap) | Seconds median / p90 / max |
|---|---|---|---|---|---|---|
| argon | high | 16 | 2 | 2 | 32,000 (100%) | 29 / 140 / 337 |
| astra | high | 18 | 0 | 0 | 2,525 (8%) | 19 / 29 / 35 |
| fable | high | 18 | 0 | 0 | 1,404 (4%) | 8 / 14 / 15 |
- argon (2x): unparseable

## Tokens: high vs medium on the same prompts

| Model | Prompts paired | Reasoning medium (mean / p90 / max) | Reasoning high (mean / p90 / max) | Output high (mean / p90 / max) | Cost ratio high / medium |
|---|---|---|---|---|---|
| argon | 16 | 40 / 104 / 209 | 2,049 / 4,406 / 5,159 | 2,787 / 5,178 / 5,852 | 3.3x |
| astra | 18 | 372 / 541 / 678 | 917 / 1,486 / 1,888 | 1,562 / 2,112 / 2,525 | 1.5x |
| fable | 18 | 0 / 0 / 0 | 224 / 672 / 745 | 900 / 1,339 / 1,404 | 1.2x |

## Projected cost of a high-effort arm: 50 cases, about 427 calls per model

'Expected' uses the probe's mean cost per call; 'pessimistic' assumes every call costs what the probe's 90th percentile call cost; 'ceiling' assumes every call uses the full token cap.

| Model | $ per call (mean / p90 / max) | Expected | Pessimistic | Ceiling |
|---|---|---|---|---|
| argon | 0.029 / 0.053 / 0.060 | $13 | $23 | $138 |
| astra | 0.086 / 0.112 / 0.133 | $37 | $48 | $689 |
| fable | 0.058 / 0.080 / 0.092 | $25 | $34 | $689 |
| **Total** | | **$74** | **$105** | $1,516 |

Suggested spending limit for the arm: $140 (pessimistic plus 25%). The runner stops starting calls at the limit, so the ceiling cannot be reached.

## First look at calibration (tiny sample; direction only)

KL from the naive Bayes truth to the model (1% uniform mixed in), same prompts at each effort.

| Model | KL medium | KL high | Entropy medium / high (bits) |
|---|---|---|---|
| argon | 0.33 | 0.22 | 1.84 / 1.75 |
| astra | 0.57 | 0.57 | 1.61 / 1.62 |
| fable | 0.60 | 0.48 | 2.23 / 2.15 |
