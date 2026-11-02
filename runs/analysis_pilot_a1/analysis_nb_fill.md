# Analysis report (truth: nb; missing data: fill)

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
| L0_demographics | 5.32 | 2.670 [2.538, 2.806] | 0.165 [0.128, 0.207] | 0.806 [0.706, 0.910] | 0.213 [0.179, 0.253] | 0.351 [0.305, 0.400] | 0.017 [0.009, 0.025] | 0.096 [0.078, 0.116] | 0.009 [0.002, 0.016] |
| L1_chief_complaint | 2.40 | 2.951 [2.340, 3.529] | 1.194 [0.824, 1.610] | 1.425 [1.047, 1.870] | 0.982 [0.578, 1.481] | 0.419 [0.315, 0.515] | 0.068 [-0.003, 0.136] | 0.179 [0.090, 0.258] | 0.014 [-0.082, 0.108] |
| L2_plus1 | 1.99 | 2.965 [2.336, 3.615] | 1.447 [1.026, 1.888] | 1.604 [1.165, 2.075] | 1.247 [0.870, 1.645] | 0.486 [0.384, 0.589] | 0.119 [0.034, 0.202] | 0.161 [0.047, 0.271] | 0.043 [-0.051, 0.136] |
| L3_plus2 | 1.89 | 2.675 [2.002, 3.364] | 1.512 [0.998, 2.075] | 1.546 [1.092, 2.029] | 1.013 [0.662, 1.406] | 0.423 [0.321, 0.526] | 0.104 [0.025, 0.192] | 0.178 [0.095, 0.255] | 0.007 [-0.069, 0.083] |
| L4_plus4 | 1.44 | 2.564 [1.804, 3.399] | 1.536 [0.903, 2.267] | 1.496 [0.929, 2.187] | 1.147 [0.635, 1.797] | 0.334 [0.211, 0.450] | 0.055 [-0.041, 0.153] | 0.129 [0.061, 0.197] | 0.015 [-0.065, 0.092] |
| L5_plus8 | 1.05 | 2.212 [1.546, 2.941] | 1.563 [0.932, 2.306] | 1.461 [0.910, 2.103] | 1.118 [0.588, 1.811] | 0.331 [0.207, 0.454] | 0.042 [-0.078, 0.170] | 0.104 [-0.016, 0.227] | -0.029 [-0.126, 0.062] |
| L6_plus12 | 0.87 | 1.924 [1.347, 2.527] | 1.272 [0.791, 1.811] | 1.344 [0.829, 1.896] | 0.849 [0.514, 1.250] | 0.228 [0.088, 0.363] | 0.017 [-0.103, 0.143] | 0.135 [0.020, 0.252] | -0.050 [-0.165, 0.065] |
| L7_plus20 | 0.24 | 2.153 [1.301, 3.104] | 1.419 [0.879, 2.010] | 1.360 [0.755, 2.016] | 1.047 [0.559, 1.589] | 0.180 [0.053, 0.306] | 0.095 [-0.028, 0.221] | 0.069 [-0.043, 0.187] | 0.030 [-0.096, 0.162] |
| L8_full | 0.12 | 1.816 [0.968, 2.804] | 0.786 [0.456, 1.163] | 0.898 [0.466, 1.393] | 0.573 [0.238, 1.025] | 0.053 [-0.095, 0.204] | -0.068 [-0.184, 0.051] | 0.059 [-0.056, 0.179] | 0.015 [-0.102, 0.144] |

| Level | jev entropy gap / top-1 / ECE / severe gap | fable entropy gap / top-1 / ECE / severe gap | astra entropy gap / top-1 / ECE / severe gap | argon entropy gap / top-1 / ECE / severe gap |
|---|---|---|---|---|
| L0_demographics | -2.531 / 0.033 / 0.347 / 0.076 | -0.048 / 0.067 / 0.042 / -0.005 | -0.944 / 0.067 / 0.079 / -0.142 | -0.138 / 0.067 / 0.045 / -0.057 |
| L1_chief_complaint | -1.047 / 0.267 / 0.469 / -0.055 | 1.024 / 0.233 / 0.184 / 0.005 | 0.086 / 0.300 / 0.227 / -0.061 | 0.739 / 0.300 / 0.199 / -0.010 |
| L2_plus1 | -0.746 / 0.233 / 0.550 / -0.077 | 1.036 / 0.300 / 0.195 / -0.013 | 0.413 / 0.333 / 0.225 / -0.062 | 1.114 / 0.300 / 0.189 / -0.015 |
| L3_plus2 | -0.584 / 0.267 / 0.499 / -0.102 | 0.973 / 0.333 / 0.214 / -0.038 | 0.527 / 0.300 / 0.280 / -0.077 | 1.083 / 0.367 / 0.148 / -0.054 |
| L4_plus4 | -0.114 / 0.300 / 0.382 / -0.066 | 1.183 / 0.400 / 0.213 / -0.008 | 0.860 / 0.367 / 0.210 / -0.055 | 1.233 / 0.367 / 0.137 / -0.028 |
| L5_plus8 | 0.306 / 0.333 / 0.345 / -0.001 | 1.261 / 0.500 / 0.172 / 0.040 | 0.940 / 0.467 / 0.184 / -0.010 | 1.345 / 0.500 / 0.109 / 0.009 |
| L6_plus12 | 0.500 / 0.433 / 0.252 / -0.033 | 1.376 / 0.600 / 0.158 / 0.012 | 0.855 / 0.533 / 0.224 / 0.003 | 1.213 / 0.633 / 0.157 / -0.014 |
| L7_plus20 | 1.230 / 0.467 / 0.190 / -0.010 | 1.625 / 0.600 / 0.174 / 0.000 | 1.211 / 0.667 / 0.154 / 0.001 | 1.153 / 0.700 / 0.124 / 0.000 |
| L8_full | 1.056 / 0.667 / 0.101 / 0.039 | 1.504 / 0.767 / 0.244 / 0.020 | 1.014 / 0.733 / 0.100 / 0.036 | 0.690 / 0.833 / 0.206 / 0.038 |

## 2. Governing relation

Each form is fitted to a model's outputs (minimising KL(q || fitted)); lower cross-validated KL is better. F2: fitted proportional to q0^alpha exp(beta e), e = log p minus log pi, q0 = the model's own L0 output.

| Model | CV KL F1 / F2 / F3 | F1 tau | F2 alpha | F2 beta [95%] | F3 beta0, beta1 | H1 p |
|---|---|---|---|---|---|---|
| fable | 0.9448 / 0.9954 / 0.9445 | 0.297 | 0.595 | 0.300 [0.247, 0.361] | 0.330, -0.051 (F3 reported) | 0.0005 |
| astra | 1.1366 / 1.0797 / 1.0494 | 0.320 | 0.507 | 0.328 [0.264, 0.403] | 0.352, -0.044 (F3 reported) | 0.0005 |
| argon | 0.8491 / 0.8840 / 0.8403 | 0.322 | 0.606 | 0.325 [0.270, 0.386] | 0.354, -0.051 (F3 reported) | 0.0005 |

## 3. H2 (overconfidence declines with information) and 4. H3 (KL persists to full information)

| Model | Slope of overconfidence on H(p) [95%] | Mean L1 to L3 minus L7 and L8 [95%] | H2 p | KL L8 / KL L1 [95%] | H3 p |
|---|---|---|---|---|---|
| fable | 0.0184 [-0.0023, 0.0363] | 0.084 [-0.031, 0.201] | 0.0720 | 0.658 [0.344, 1.182] | 0.2049 |
| astra | 0.0218 [0.0016, 0.0396] | 0.109 [-0.030, 0.248] | 0.0597 | 0.630 [0.323, 1.052] | 0.2325 |
| argon | 0.0121 [-0.0086, 0.0301] | -0.001 [-0.145, 0.143] | 0.4985 | 0.584 [0.207, 1.364] | 0.3882 |

## 5. Ensembles: fable, astra, argon

Mean KL from the truth. Fitted weights are cross-fitted (5 folds by case, per level). The oracle is the best convex combination, per case-level, of the models plus the prior and uniform; its KL is the unreachable error. Deployable: cross-fitted weights on the same five axes.

| Level | Best single | Linear equal | Log equal | Linear fitted | Log fitted | Deployable | Oracle (unreachable) | Shuffled span | Oracle prior weight |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0.165 | 0.252 | 0.300 | 0.162 | 0.118 | 0.000 | 0.000 | 0.000 | 0.998 |
| L1_chief_complaint | 0.982 | 1.037 | 1.064 | 0.979 | 0.956 | 0.907 | 0.715 | 0.744 | 0.123 |
| L2_plus1 | 1.247 | 1.308 | 1.319 | 1.275 | 1.245 | 1.238 | 0.909 | 0.930 | 0.165 |
| L3_plus2 | 1.013 | 1.187 | 1.226 | 1.013 | 1.038 | 1.027 | 0.830 | 0.892 | 0.138 |
| L4_plus4 | 1.147 | 1.253 | 1.261 | 1.153 | 1.188 | 1.216 | 0.773 | 0.842 | 0.143 |
| L5_plus8 | 1.118 | 1.244 | 1.229 | 1.118 | 1.153 | 1.382 | 0.760 | 0.770 | 0.142 |
| L6_plus12 | 0.849 | 0.959 | 1.019 | 0.866 | 0.899 | 0.860 | 0.610 | 0.677 | 0.086 |
| L7_plus20 | 1.047 | 1.065 | 1.106 | 1.081 | 1.138 | 1.076 | 0.618 | 0.723 | 0.071 |
| L8_full | 0.573 | 0.593 | 0.613 | 0.588 | 0.656 | 0.579 | 0.324 | 0.434 | 0.000 |

| H4 part | Estimate [95%] | p |
|---|---|---|
| H4a L0_demographics: equal pool minus best single | 0.0868 [0.0747, 0.0996] | 1.0000 |
| H4a L1_chief_complaint: equal pool minus best single | 0.0550 [-0.0352, 0.1375] | 0.8805 |
| H4a L2_plus1: equal pool minus best single | 0.0610 [-0.0551, 0.1604] | 0.8642 |
| H4a L3_plus2: equal pool minus best single | 0.1739 [0.0850, 0.2686] | 1.0000 |
| H4a L4_plus4: equal pool minus best single | 0.1063 [-0.0066, 0.2164] | 0.9678 |
| H4b: fitted minus equal (linear) | -0.0737 [-0.1296, -0.0137] | 0.0078 |
| H4c: slope of unreachable error on H(p) | 0.0199 [-0.0662, 0.1131] | 0.2987 |
| H4d: slope of prior weight on H(p) | 0.0576 [0.0132, 0.1028] | 0.0022 |

## 5. Ensembles: jev, fable, astra, argon

Mean KL from the truth. Fitted weights are cross-fitted (5 folds by case, per level). The oracle is the best convex combination, per case-level, of the models plus the prior and uniform; its KL is the unreachable error. Deployable: cross-fitted weights on the same five axes.

| Level | Best single | Linear equal | Log equal | Linear fitted | Log fitted | Deployable | Oracle (unreachable) | Shuffled span | Oracle prior weight |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0.165 | 0.387 | 0.550 | 0.162 | 0.118 | 0.000 | 0.000 | n/a | 0.997 |
| L1_chief_complaint | 0.982 | 1.149 | 1.331 | 0.979 | 0.965 | 0.907 | 0.707 | n/a | 0.125 |
| L2_plus1 | 1.247 | 1.409 | 1.526 | 1.275 | 1.247 | 1.238 | 0.898 | n/a | 0.163 |
| L3_plus2 | 1.013 | 1.272 | 1.384 | 1.013 | 1.026 | 1.027 | 0.814 | n/a | 0.133 |
| L4_plus4 | 1.147 | 1.327 | 1.389 | 1.153 | 1.195 | 1.216 | 0.763 | n/a | 0.130 |
| L5_plus8 | 1.118 | 1.307 | 1.294 | 1.118 | 1.139 | 1.382 | 0.728 | n/a | 0.112 |
| L6_plus12 | 0.849 | 1.025 | 1.105 | 0.866 | 0.905 | 0.860 | 0.587 | n/a | 0.086 |
| L7_plus20 | 1.047 | 1.089 | 1.218 | 1.085 | 1.126 | 1.080 | 0.581 | n/a | 0.071 |
| L8_full | 0.573 | 0.665 | 0.795 | 0.588 | 0.646 | 0.579 | 0.310 | n/a | 0.000 |

## 6. H5: high minus medium effort (KL, same prompts)

| Model | Case-levels | Mean difference [95%] | p |
|---|---|---|---|
| fable | 23 | -0.0927 [-0.3359, 0.0616] | 0.1898 |
| astra | 23 | 0.0021 [-0.0628, 0.0569] | 0.5558 |
| argon | 23 | -0.0724 [-0.2519, 0.0180] | 0.2086 |

## Primary family (Holm across H1 to H5)

| Hypothesis | p (largest component) | Holm-adjusted p | Supported at 0.05 |
|---|---|---|---|
| H1 | 0.0005 | 0.0025 | yes |
| H2 | 0.4985 | 1.0000 | no |
| H3 | 0.3882 | 1.0000 | no |
| H4 | 1.0000 | 1.0000 | no |
| H5 | 0.5558 | 1.0000 | no |
