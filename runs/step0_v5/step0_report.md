# Step 0: ground-truth posterior feasibility

Training patients: 1,025,602. Validation cases evaluated: 3,000. Minimum support for an exact posterior: 100.

Entropy of the marginal pathology distribution: 5.38 bits (uniform over 49 would be 5.61).

| Level | Questions | Chars | Exact coverage | Median support | NB vs exact TVD (mean / p90 / noise floor) | Log loss exact / NB (covered) | NB top-1 | NB ECE | NB entropy (bits) |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0 | 64 | 100.0% | 106085 | 0.000 / 0.000 / 0.009 | 3.670 / 3.670 | 6.8% | 0.005 | 5.31 |
| L1_chief_complaint | 1 | 210 | 99.6% | 2292 | 0.017 / 0.029 / 0.017 | 1.855 / 1.855 | 37.4% | 0.010 | 2.67 |
| L2_plus1 | 2 | 327 | 92.6% | 1570 | 0.019 / 0.034 / 0.017 | 1.736 / 1.736 | 45.2% | 0.015 | 2.33 |
| L3_plus2 | 3 | 398 | 81.9% | 1001 | 0.022 / 0.040 / 0.018 | 1.657 / 1.658 | 52.8% | 0.022 | 1.98 |
| L4_plus4 | 5 | 540 | 66.3% | 377 | 0.026 / 0.050 / 0.020 | 1.558 / 1.557 | 63.1% | 0.013 | 1.51 |
| L5_plus8 | 9 | 833 | 47.4% | 76 | 0.029 / 0.062 / 0.021 | 1.291 / 1.293 | 76.8% | 0.013 | 0.91 |
| L6_plus12 | 13 | 1137 | 32.6% | 13 | 0.033 / 0.070 / 0.022 | 1.114 / 1.111 | 85.3% | 0.010 | 0.57 |
| L7_plus20 | 21 | 1704 | 12.6% | 0 | 0.039 / 0.087 / 0.024 | 0.874 / 0.871 | 93.8% | 0.006 | 0.23 |
| L8_full | 40 | 3098 | 0.7% | 0 | 0.019 / 0.041 / 0.018 | 0.687 / 0.698 | 99.3% | 0.001 | 0.02 |

At full information, mean JS divergence between naive Bayes and the DDXPlus reference differential: 0.381 nats.

## How to read this

- **Exact coverage** is the share of cases where enough training patients match the shown answers to count the posterior directly. Expect it to be high at the bottom levels and to fall as questions are added.
- **NB vs exact TVD** is the test of the naive Bayes engine where both exist. The noise floor is the TVD expected from counting noise alone; a mean near the floor means naive Bayes adds little bias and can stand in for counting where counting is too sparse.
- **NB ECE** checks calibration against the true pathology at every level, including those exact counting cannot reach.
- **NB entropy** traces how much uncertainty remains at each level: the information curve the models will be scored against.
