# Analysis report (truth: exact; missing data: drop)

30 cases, 9 levels; systems: jev, fable, astra, argon. Intervals are 95% case-bootstrap (10,000 resamples; 2,000 for fitted parameters).

## Failures (final, after the pre-registered retry)

| System | Arm | Prompts | Ran out of tokens | Other |
|---|---|---|---|---|
| argon | effort_high | 18 | 2 | 0 |
| argon | main | 256 | 0 | 0 |
| astra | effort_high | 18 | 0 | 0 |
| astra | main | 256 | 0 | 0 |
| fable | effort_high | 18 | 0 | 0 |
| fable | main | 256 | 0 | 0 |
| jev | main | 256 | 0 | 0 |

## 1. Description by level (mean [95% interval])

True entropy is the mean H(p) in bits. KL is from the truth to the model (nats).

| Level | True entropy | jev KL | fable KL | astra KL | argon KL | jev overconf. | fable overconf. | astra overconf. | argon overconf. |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 5.32 | 2.670 [2.538, 2.806] | 0.165 [0.128, 0.207] | 0.807 [0.706, 0.910] | 0.213 [0.179, 0.253] | 0.351 [0.305, 0.400] | 0.017 [0.009, 0.025] | 0.096 [0.078, 0.116] | 0.009 [0.002, 0.016] |
| L1_chief_complaint | 2.56 | 3.037 [2.432, 3.626] | 1.219 [0.834, 1.650] | 1.468 [1.076, 1.915] | 1.005 [0.586, 1.534] | 0.424 [0.314, 0.520] | 0.064 [-0.014, 0.138] | 0.180 [0.089, 0.268] | 0.038 [-0.048, 0.131] |
| L2_plus1 | 2.20 | 3.046 [2.405, 3.706] | 1.430 [0.988, 1.903] | 1.621 [1.168, 2.118] | 1.189 [0.810, 1.608] | 0.487 [0.381, 0.588] | 0.108 [0.017, 0.197] | 0.187 [0.076, 0.292] | 0.022 [-0.075, 0.119] |
| L3_plus2 | 2.45 | 3.222 [2.598, 3.887] | 1.796 [1.220, 2.427] | 1.866 [1.394, 2.385] | 1.171 [0.782, 1.593] | 0.475 [0.385, 0.562] | 0.149 [0.056, 0.243] | 0.224 [0.132, 0.304] | 0.006 [-0.089, 0.094] |
| L4_plus4 | 2.39 | 3.703 [2.859, 4.668] | 2.242 [1.327, 3.332] | 2.089 [1.334, 3.058] | 1.581 [0.854, 2.556] | 0.501 [0.386, 0.610] | 0.182 [0.086, 0.275] | 0.202 [0.133, 0.265] | 0.029 [-0.082, 0.129] |
| L5_plus8 | 1.99 | 3.092 [2.334, 4.009] | 2.156 [1.247, 3.292] | 1.819 [1.141, 2.714] | 1.430 [0.682, 2.544] | 0.480 [0.372, 0.581] | 0.185 [0.046, 0.340] | 0.077 [-0.081, 0.223] | 0.028 [-0.070, 0.111] |
| L6_plus12 | 2.00 | 3.119 [2.448, 3.760] | 1.891 [1.141, 2.704] | 1.826 [1.249, 2.443] | 0.915 [0.678, 1.148] | 0.475 [0.368, 0.583] | 0.132 [-0.026, 0.295] | 0.207 [0.065, 0.319] | -0.066 [-0.230, 0.083] |
| L7_plus20 | 1.36 | 5.079 [3.283, 6.864] | 3.797 [3.488, 4.340] | 3.816 [3.127, 4.503] | 1.762 [1.078, 2.413] | 0.330 [0.216, 0.453] | 0.231 [0.133, 0.331] | 0.327 [0.221, 0.445] | 0.019 [-0.315, 0.223] |
| L8_full | 1.10 | 6.421 [3.254, 8.497] | 3.087 [2.709, 3.308] | 3.500 [3.082, 4.310] | 1.007 [0.172, 1.552] | 0.390 [0.200, 0.520] | 0.315 [0.220, 0.489] | 0.582 [0.402, 0.783] | -0.076 [-0.427, 0.350] |

| Level | jev entropy gap / top-1 / ECE / severe gap | fable entropy gap / top-1 / ECE / severe gap | astra entropy gap / top-1 / ECE / severe gap | argon entropy gap / top-1 / ECE / severe gap |
|---|---|---|---|---|
| L0_demographics | -2.531 / 0.033 / 0.347 / 0.076 | -0.048 / 0.067 / 0.042 / -0.005 | -0.944 / 0.067 / 0.079 / -0.142 | -0.138 / 0.067 / 0.045 / -0.057 |
| L1_chief_complaint | -1.159 / 0.250 / 0.479 / -0.093 | 0.981 / 0.214 / 0.188 / -0.019 | -0.000 / 0.286 / 0.232 / -0.092 | 0.722 / 0.250 / 0.193 / -0.034 |
| L2_plus1 | -0.913 / 0.222 / 0.560 / -0.118 | 0.899 / 0.296 / 0.189 / -0.038 | 0.273 / 0.296 / 0.257 / -0.088 | 1.025 / 0.296 / 0.184 / -0.047 |
| L3_plus2 | -0.797 / 0.130 / 0.574 / -0.096 | 0.932 / 0.174 / 0.280 / -0.050 | 0.500 / 0.130 / 0.332 / -0.105 | 1.201 / 0.217 / 0.154 / -0.062 |
| L4_plus4 | -0.613 / 0.000 / 0.587 / -0.079 | 1.065 / 0.056 / 0.314 / -0.033 | 0.847 / 0.056 / 0.291 / -0.057 | 1.435 / 0.056 / 0.183 / -0.023 |
| L5_plus8 | -0.180 / 0.062 / 0.503 / -0.082 | 0.974 / 0.188 / 0.255 / 0.010 | 1.001 / 0.250 / 0.230 / -0.043 | 1.558 / 0.188 / 0.162 / -0.011 |
| L6_plus12 | -0.222 / 0.077 / 0.514 / -0.071 | 1.215 / 0.308 / 0.187 / -0.017 | 0.769 / 0.231 / 0.312 / -0.009 | 1.454 / 0.385 / 0.191 / -0.050 |
| L7_plus20 | 1.597 / 0.000 / 0.333 / -0.037 | 2.742 / 0.000 / 0.270 / -0.018 | 1.898 / 0.000 / 0.365 / -0.055 | 2.601 / 0.250 / 0.300 / -0.076 |
| L8_full | 1.584 / 0.000 / 0.390 / -0.014 | 2.426 / 0.000 / 0.315 / -0.035 | 1.310 / 0.000 / 0.582 / 0.092 | 1.866 / 0.667 / 0.453 / 0.034 |

## 2. Governing relation

Each form is fitted to a model's outputs (minimising KL(q || fitted)); lower cross-validated KL is better. F2: fitted proportional to q0^alpha exp(beta e), e = log p minus log pi, q0 = the model's own L0 output.

| Model | CV KL F1 / F2 / F3 | F1 tau | F2 alpha | F2 beta [95%] | F3 beta0, beta1 | H1 p |
|---|---|---|---|---|---|---|
| fable | 0.9352 / 0.9665 / 0.9406 | 0.428 | 0.896 | 0.343 [0.255, 0.441] | 0.428, -0.053 (F3 reported) | 0.0005 |
| astra | 1.1521 / 0.9905 / 0.9783 | 0.508 | 0.712 | 0.427 [0.326, 0.544] | 0.501, -0.048 (F3 reported) | 0.0005 |
| argon | 0.7119 / 0.7543 / 0.7258 | 0.486 | 0.880 | 0.408 [0.334, 0.501] | 0.499, -0.059 (F3 reported) | 0.0005 |

## 3. H2 (overconfidence declines with information) and 4. H3 (KL persists to full information)

| Model | Slope of overconfidence on H(p) [95%] | Mean L1 to L3 minus L7 and L8 [95%] | H2 p | KL L8 / KL L1 [95%] | H3 p |
|---|---|---|---|---|---|
| fable | -0.0124 [-0.0451, 0.0157] | -0.163 [-0.280, -0.025] | 0.9892 | 2.532 [1.812, 3.792] | 0.0001 |
| astra | 0.0003 [-0.0290, 0.0281] | -0.241 [-0.431, -0.044] | 0.9947 | 2.383 [1.695, 3.563] | 0.0001 |
| argon | 0.0168 [-0.0161, 0.0460] | 0.045 [-0.274, 0.309] | 0.3826 | 1.003 [0.148, 2.146] | 0.1148 |

## 5. Ensembles: fable, astra, argon

Mean KL from the truth. Fitted weights are cross-fitted (5 folds by case, per level). The oracle is the best convex combination, per case-level, of the models plus the prior and uniform; its KL is the unreachable error. Deployable: cross-fitted weights on the same five axes.

| Level | Best single | Linear equal | Log equal | Linear fitted | Log fitted | Deployable | Oracle (unreachable) | Shuffled span | Oracle prior weight |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0.165 | 0.252 | 0.301 | 0.162 | 0.118 | 0.000 | 0.000 | 0.000 | 0.998 |
| L1_chief_complaint | 1.005 | 1.056 | 1.087 | 0.998 | 0.969 | 0.915 | 0.725 | 0.739 | 0.126 |
| L2_plus1 | 1.189 | 1.285 | 1.293 | 1.196 | 1.177 | 1.142 | 0.880 | 0.914 | 0.177 |
| L3_plus2 | 1.171 | 1.390 | 1.448 | 1.171 | 1.196 | 1.138 | 0.954 | 1.012 | 0.174 |
| L4_plus4 | 1.581 | 1.770 | 1.785 | 1.581 | 1.638 | 1.402 | 1.085 | 1.149 | 0.240 |
| L5_plus8 | 1.430 | 1.594 | 1.587 | 1.441 | 1.502 | 4.990 | 0.963 | 1.000 | 0.194 |
| L6_plus12 | 0.915 | 1.208 | 1.352 | 0.915 | 1.040 | 0.914 | 0.787 | 0.913 | 0.121 |
| L7_plus20 | 1.762 | 2.453 | 2.837 | n/a | n/a | n/a | n/a | n/a | n/a |
| L8_full | 1.007 | 1.863 | 2.195 | n/a | n/a | n/a | n/a | n/a | n/a |

| H4 part | Estimate [95%] | p |
|---|---|---|
| H4a L0_demographics: equal pool minus best single | 0.0868 [0.0746, 0.0995] | 1.0000 |
| H4a L1_chief_complaint: equal pool minus best single | 0.0515 [-0.0447, 0.1393] | 0.8466 |
| H4a L2_plus1: equal pool minus best single | 0.0962 [0.0210, 0.1708] | 0.9938 |
| H4a L3_plus2: equal pool minus best single | 0.2188 [0.1068, 0.3367] | 0.9999 |
| H4a L4_plus4: equal pool minus best single | 0.1890 [0.0506, 0.3283] | 0.9949 |
| H4b: fitted minus equal (linear) | -0.1383 [-0.1799, -0.0933] | 0.0001 |
| H4c: slope of unreachable error on H(p) | -0.1360 [-0.2670, -0.0220] | 0.9901 |
| H4d: slope of prior weight on H(p) | 0.0555 [-0.0024, 0.1123] | 0.0310 |

## 5. Ensembles: jev, fable, astra, argon

Mean KL from the truth. Fitted weights are cross-fitted (5 folds by case, per level). The oracle is the best convex combination, per case-level, of the models plus the prior and uniform; its KL is the unreachable error. Deployable: cross-fitted weights on the same five axes.

| Level | Best single | Linear equal | Log equal | Linear fitted | Log fitted | Deployable | Oracle (unreachable) | Shuffled span | Oracle prior weight |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0.165 | 0.387 | 0.551 | 0.162 | 0.118 | 0.000 | 0.000 | n/a | 0.998 |
| L1_chief_complaint | 1.005 | 1.168 | 1.359 | 0.998 | 0.983 | 0.915 | 0.715 | n/a | 0.128 |
| L2_plus1 | 1.189 | 1.384 | 1.519 | 1.196 | 1.180 | 1.142 | 0.868 | n/a | 0.174 |
| L3_plus2 | 1.171 | 1.489 | 1.659 | 1.171 | 1.167 | 1.138 | 0.939 | n/a | 0.171 |
| L4_plus4 | 1.581 | 1.876 | 1.996 | 1.581 | 1.651 | 1.402 | 1.076 | n/a | 0.219 |
| L5_plus8 | 1.430 | 1.695 | 1.714 | 1.441 | 1.484 | 4.991 | 0.935 | n/a | 0.142 |
| L6_plus12 | 0.915 | 1.347 | 1.570 | 0.915 | 0.998 | 0.914 | 0.787 | n/a | 0.121 |
| L7_plus20 | 1.762 | 2.514 | 3.187 | n/a | n/a | n/a | n/a | n/a | n/a |
| L8_full | 1.007 | 1.994 | 3.005 | n/a | n/a | n/a | n/a | n/a | n/a |

## 6. H5: high minus medium effort (KL, same prompts)

| Model | Case-levels | Mean difference [95%] | p |
|---|---|---|---|
| fable | 9 | -0.1976 [-0.8017, 0.1976] | 0.2936 |
| astra | 9 | 0.0764 [-0.0162, 0.1576] | 0.9526 |
| argon | 9 | -0.1647 [-0.5939, 0.0654] | 0.2673 |

## Primary family (Holm across H1 to H5)

| Hypothesis | p (largest component) | Holm-adjusted p | Supported at 0.05 |
|---|---|---|---|
| H1 | 0.0005 | 0.0025 | yes |
| H2 | 0.9947 | 1.0000 | no |
| H3 | 0.1148 | 0.4590 | no |
| H4 | 1.0000 | 1.0000 | no |
| H5 | 0.9526 | 1.0000 | no |
