# Step 0: ground-truth posterior feasibility

Training patients: 1,025,602. Validation cases evaluated: 3,000. Minimum support for an exact posterior: 100.

Entropy of the marginal pathology distribution: 5.38 bits (uniform over 49 would be 5.61).

| Level | Questions | Chars | Exact coverage | Median support | NB vs exact TVD (mean / p90 / noise floor) | Log loss exact / NB (covered) | NB top-1 | NB ECE | NB entropy (bits) |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0 | 64 | 100.0% | 106085 | 0.000 / 0.000 / 0.009 | 3.670 / 3.670 | 6.8% | 0.005 | 5.31 |
| L1_chief_complaint | 1 | 210 | 99.6% | 2292 | 0.017 / 0.029 / 0.017 | 1.855 / 1.855 | 37.4% | 0.010 | 2.67 |
| L2_20pct | 9 | 798 | 51.3% | 105 | 0.028 / 0.060 / 0.019 | 1.162 / 1.164 | 77.2% | 0.011 | 0.89 |
| L3_50pct | 21 | 1639 | 13.1% | 1 | 0.037 / 0.084 / 0.023 | 0.787 / 0.783 | 93.7% | 0.007 | 0.23 |
| L4_full | 40 | 3098 | 0.7% | 0 | 0.019 / 0.041 / 0.018 | 0.687 / 0.698 | 99.3% | 0.001 | 0.02 |

At full information, mean JS divergence between naive Bayes and the DDXPlus reference differential: 0.381 nats.

## How to read this

- **Exact coverage** is the share of cases where enough training patients match the shown answers to count the posterior directly. Expect it to be high at the bottom levels and to fall as questions are added.
- **NB vs exact TVD** is the test of the naive Bayes engine where both exist. The noise floor is the TVD expected from counting noise alone; a mean near the floor means naive Bayes adds little bias and can stand in for counting where counting is too sparse.
- **NB ECE** checks calibration against the true pathology at every level, including those exact counting cannot reach.
- **NB entropy** traces how much uncertainty remains at each level: the information curve the models will be scored against.
