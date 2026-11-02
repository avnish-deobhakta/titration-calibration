# Step 0b: does naive Bayes' independence assumption matter?

Network trained on 1,005,090 training patients with study-style random question subsets; 5,000 validation cases scored at every level. Temperature fitted on held-out training patients: 1.00 (1.00 means the network needed no calibration correction).

## A. Which engine is closer to the truth (works at every level)

Log loss against each patient's real pathology. The gap (naive Bayes minus network) equals KL(truth || naive Bayes) minus KL(truth || network), in nats: positive means naive Bayes is further from the truth by that much. Within about 0.01 of zero means the two are equally good.

| Level | Log loss NB | Log loss network | Gap NB minus network (95% CI) | ECE NB / network | Top-1 NB / network | Entropy NB / network (bits) | TVD network vs NB (mean / p90) |
|---|---|---|---|---|---|---|---|
| L0_demographics | 3.6661 | 3.6666 | -0.0005 (-0.0015, +0.0004) | 0.004 / 0.002 | 6.7% / 6.5% | 5.31 / 5.31 | 0.013 / 0.016 |
| L1_chief_complaint | 1.8559 | 1.8563 | -0.0004 (-0.0016, +0.0009) | 0.010 / 0.011 | 37.4% / 37.4% | 2.68 / 2.68 | 0.016 / 0.027 |
| L2_plus1 | 1.6138 | 1.6189 | -0.0051 (-0.0076, -0.0025) | 0.014 / 0.015 | 45.3% / 45.1% | 2.33 / 2.35 | 0.029 / 0.053 |
| L3_plus2 | 1.3805 | 1.3869 | -0.0064 (-0.0093, -0.0035) | 0.013 / 0.014 | 52.5% / 52.2% | 2.00 / 2.03 | 0.033 / 0.066 |
| L4_plus4 | 1.0693 | 1.0747 | -0.0054 (-0.0087, -0.0021) | 0.011 / 0.010 | 62.8% / 62.8% | 1.54 / 1.57 | 0.035 / 0.081 |
| L5_plus8 | 0.6620 | 0.6668 | -0.0048 (-0.0087, -0.0009) | 0.015 / 0.014 | 76.5% / 76.1% | 0.93 / 0.96 | 0.031 / 0.094 |
| L6_plus12 | 0.4140 | 0.4206 | -0.0067 (-0.0102, -0.0031) | 0.008 / 0.008 | 85.3% / 85.0% | 0.59 / 0.61 | 0.024 / 0.095 |
| L7_plus20 | 0.1695 | 0.1761 | -0.0066 (-0.0094, -0.0039) | 0.007 / 0.006 | 93.6% / 93.7% | 0.24 / 0.26 | 0.014 / 0.056 |
| L8_full | 0.0150 | 0.0145 | +0.0005 (-0.0006, +0.0015) | 0.002 / 0.001 | 99.4% / 99.4% | 0.02 / 0.02 | 0.002 / 0.000 |

## B. Agreement with exact counts where they exist

| Level | Exact coverage | TVD NB vs exact | TVD network vs exact | Noise floor | Log loss exact / NB / network (covered cases) |
|---|---|---|---|---|---|
| L0_demographics | 100.0% | 0.000 | 0.013 | 0.009 | 3.6661 / 3.6661 / 3.6666 |
| L1_chief_complaint | 99.6% | 0.017 | 0.018 | 0.017 | 1.8629 / 1.8630 / 1.8634 |
| L2_plus1 | 92.6% | 0.019 | 0.030 | 0.017 | 1.7380 / 1.7382 / 1.7438 |
| L3_plus2 | 82.4% | 0.022 | 0.038 | 0.018 | 1.6649 / 1.6653 / 1.6734 |
| L4_plus4 | 67.0% | 0.026 | 0.048 | 0.020 | 1.5742 / 1.5728 / 1.5797 |
| L5_plus8 | 48.0% | 0.030 | 0.054 | 0.021 | 1.3063 / 1.3081 / 1.3151 |
| L6_plus12 | 32.8% | 0.033 | 0.056 | 0.022 | 1.1582 / 1.1304 / 1.1443 |
| L7_plus20 | 13.0% | 0.038 | 0.060 | 0.024 | 0.9786 / 0.9445 / 0.9734 |
| L8_full | 0.7% | 0.018 | 0.022 | 0.016 | 0.5937 / 0.5943 / 0.6060 |

## How to read this

- If the gap in A is near zero at every level, naive Bayes' independence assumption costs nothing measurable, and it stays the primary truth with this as supporting evidence.
- If the gap is clearly positive at the upper levels, the network is closer to the truth there; the study should then use the network (or report both) as the truth at those levels.
- A negative gap means the network is worse than naive Bayes (undertrained or overfitted); naive Bayes stays.
- B is the old check (Step 0) repeated for the network: a network TVD near the noise floor means it agrees with exact counting as well as counting agrees with itself.
