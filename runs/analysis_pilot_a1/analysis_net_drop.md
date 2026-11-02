# Analysis report (truth: net; missing data: drop)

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
| L0_demographics | 5.32 | 2.672 [2.540, 2.807] | 0.165 [0.128, 0.208] | 0.808 [0.706, 0.913] | 0.213 [0.178, 0.253] | 0.352 [0.305, 0.400] | 0.017 [0.009, 0.026] | 0.096 [0.078, 0.116] | 0.009 [0.002, 0.017] |
| L1_chief_complaint | 2.40 | 2.933 [2.328, 3.502] | 1.186 [0.823, 1.592] | 1.412 [1.041, 1.845] | 0.968 [0.573, 1.455] | 0.417 [0.314, 0.514] | 0.066 [-0.005, 0.134] | 0.177 [0.089, 0.256] | 0.012 [-0.083, 0.105] |
| L2_plus1 | 2.01 | 2.938 [2.322, 3.566] | 1.438 [1.019, 1.877] | 1.585 [1.150, 2.047] | 1.221 [0.852, 1.615] | 0.487 [0.385, 0.588] | 0.120 [0.035, 0.204] | 0.163 [0.050, 0.272] | 0.044 [-0.050, 0.136] |
| L3_plus2 | 1.90 | 2.689 [2.015, 3.381] | 1.512 [0.990, 2.095] | 1.553 [1.090, 2.056] | 1.010 [0.648, 1.423] | 0.426 [0.324, 0.529] | 0.109 [0.029, 0.196] | 0.182 [0.099, 0.259] | 0.011 [-0.065, 0.086] |
| L4_plus4 | 1.47 | 2.530 [1.783, 3.354] | 1.520 [0.889, 2.251] | 1.483 [0.921, 2.172] | 1.136 [0.629, 1.785] | 0.331 [0.209, 0.446] | 0.054 [-0.042, 0.153] | 0.128 [0.060, 0.195] | 0.012 [-0.068, 0.090] |
| L5_plus8 | 1.08 | 2.181 [1.520, 2.913] | 1.544 [0.915, 2.287] | 1.447 [0.895, 2.091] | 1.103 [0.575, 1.797] | 0.332 [0.208, 0.454] | 0.042 [-0.077, 0.167] | 0.108 [-0.010, 0.229] | -0.028 [-0.124, 0.063] |
| L6_plus12 | 0.91 | 1.895 [1.328, 2.484] | 1.249 [0.773, 1.786] | 1.325 [0.814, 1.879] | 0.825 [0.493, 1.224] | 0.228 [0.089, 0.363] | 0.021 [-0.098, 0.145] | 0.139 [0.024, 0.254] | -0.047 [-0.161, 0.068] |
| L7_plus20 | 0.27 | 2.135 [1.299, 3.069] | 1.391 [0.863, 1.967] | 1.331 [0.741, 1.974] | 1.021 [0.544, 1.557] | 0.180 [0.053, 0.306] | 0.096 [-0.026, 0.222] | 0.070 [-0.042, 0.187] | 0.034 [-0.090, 0.165] |
| L8_full | 0.13 | 1.807 [0.962, 2.793] | 0.783 [0.454, 1.161] | 0.892 [0.462, 1.387] | 0.571 [0.234, 1.024] | 0.054 [-0.093, 0.205] | -0.067 [-0.183, 0.052] | 0.060 [-0.055, 0.179] | 0.016 [-0.102, 0.144] |

| Level | jev entropy gap / top-1 / ECE / severe gap | fable entropy gap / top-1 / ECE / severe gap | astra entropy gap / top-1 / ECE / severe gap | argon entropy gap / top-1 / ECE / severe gap |
|---|---|---|---|---|
| L0_demographics | -2.532 / 0.033 / 0.347 / 0.075 | -0.050 / 0.067 / 0.042 / -0.006 | -0.945 / 0.067 / 0.079 / -0.143 | -0.139 / 0.067 / 0.045 / -0.058 |
| L1_chief_complaint | -1.046 / 0.267 / 0.469 / -0.054 | 1.025 / 0.233 / 0.184 / 0.006 | 0.088 / 0.300 / 0.227 / -0.060 | 0.741 / 0.300 / 0.199 / -0.009 |
| L2_plus1 | -0.767 / 0.233 / 0.550 / -0.077 | 1.015 / 0.300 / 0.195 / -0.013 | 0.392 / 0.333 / 0.225 / -0.062 | 1.093 / 0.300 / 0.189 / -0.015 |
| L3_plus2 | -0.598 / 0.267 / 0.499 / -0.101 | 0.959 / 0.333 / 0.214 / -0.037 | 0.513 / 0.300 / 0.280 / -0.076 | 1.069 / 0.367 / 0.148 / -0.053 |
| L4_plus4 | -0.137 / 0.300 / 0.382 / -0.064 | 1.160 / 0.400 / 0.213 / -0.005 | 0.837 / 0.367 / 0.210 / -0.053 | 1.210 / 0.367 / 0.137 / -0.026 |
| L5_plus8 | 0.278 / 0.333 / 0.345 / -0.001 | 1.233 / 0.500 / 0.172 / 0.040 | 0.912 / 0.467 / 0.184 / -0.010 | 1.317 / 0.500 / 0.109 / 0.009 |
| L6_plus12 | 0.458 / 0.433 / 0.252 / -0.031 | 1.335 / 0.600 / 0.158 / 0.014 | 0.814 / 0.533 / 0.224 / 0.005 | 1.172 / 0.633 / 0.157 / -0.012 |
| L7_plus20 | 1.198 / 0.467 / 0.190 / -0.009 | 1.593 / 0.600 / 0.174 / 0.002 | 1.178 / 0.667 / 0.154 / 0.002 | 1.121 / 0.700 / 0.124 / 0.002 |
| L8_full | 1.048 / 0.667 / 0.101 / 0.041 | 1.496 / 0.767 / 0.244 / 0.022 | 1.006 / 0.733 / 0.100 / 0.038 | 0.682 / 0.833 / 0.206 / 0.039 |

## 2. Governing relation

Each form is fitted to a model's outputs (minimising KL(q || fitted)); lower cross-validated KL is better. F2: fitted proportional to q0^alpha exp(beta e), e = log p minus log pi, q0 = the model's own L0 output.

| Model | CV KL F1 / F2 / F3 | F1 tau | F2 alpha | F2 beta [95%] | F3 beta0, beta1 | H1 p |
|---|---|---|---|---|---|---|
| fable | 0.8492 / 0.9161 / 0.8761 | 0.306 | 0.659 | 0.306 [0.257, 0.357] | 0.331, -0.047 (F3 reported) | 0.0005 |
| astra | 1.0444 / 0.9946 / 0.9683 | 0.328 | 0.546 | 0.336 [0.274, 0.407] | 0.356, -0.040 (F3 reported) | 0.0005 |
| argon | 0.7623 / 0.8076 / 0.7753 | 0.329 | 0.667 | 0.330 [0.279, 0.383] | 0.353, -0.044 (F3 reported) | 0.0005 |

## 3. H2 (overconfidence declines with information) and 4. H3 (KL persists to full information)

| Model | Slope of overconfidence on H(p) [95%] | Mean L1 to L3 minus L7 and L8 [95%] | H2 p | KL L8 / KL L1 [95%] | H3 p |
|---|---|---|---|---|---|
| fable | 0.0191 [-0.0015, 0.0369] | 0.084 [-0.031, 0.202] | 0.0722 | 0.661 [0.345, 1.183] | 0.1998 |
| astra | 0.0223 [0.0024, 0.0400] | 0.109 [-0.029, 0.249] | 0.0587 | 0.632 [0.324, 1.050] | 0.2294 |
| argon | 0.0123 [-0.0083, 0.0302] | -0.003 [-0.145, 0.142] | 0.5057 | 0.590 [0.206, 1.377] | 0.3810 |

## 5. Ensembles: fable, astra, argon

Mean KL from the truth. Fitted weights are cross-fitted (5 folds by case, per level). The oracle is the best convex combination, per case-level, of the models plus the prior and uniform; its KL is the unreachable error. Deployable: cross-fitted weights on the same five axes.

| Level | Best single | Linear equal | Log equal | Linear fitted | Log fitted | Deployable | Oracle (unreachable) | Shuffled span | Oracle prior weight |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0.165 | 0.252 | 0.301 | 0.162 | 0.117 | 0.001 | 0.001 | 0.001 | 0.990 |
| L1_chief_complaint | 0.968 | 1.025 | 1.053 | 0.967 | 0.946 | 0.895 | 0.709 | 0.739 | 0.120 |
| L2_plus1 | 1.221 | 1.289 | 1.301 | 1.245 | 1.221 | 1.208 | 0.891 | 0.916 | 0.161 |
| L3_plus2 | 1.010 | 1.188 | 1.228 | 1.010 | 1.031 | 1.021 | 0.824 | 0.885 | 0.137 |
| L4_plus4 | 1.136 | 1.241 | 1.247 | 1.142 | 1.177 | 1.205 | 0.756 | 0.825 | 0.144 |
| L5_plus8 | 1.103 | 1.228 | 1.213 | 1.103 | 1.136 | 1.322 | 0.748 | 0.758 | 0.140 |
| L6_plus12 | 0.825 | 0.936 | 0.997 | 0.842 | 0.874 | 0.836 | 0.589 | 0.655 | 0.078 |
| L7_plus20 | 1.021 | 1.039 | 1.079 | 1.056 | 1.112 | 1.050 | 0.599 | 0.706 | 0.085 |
| L8_full | 0.571 | 0.591 | 0.609 | 0.586 | 0.653 | 0.577 | 0.323 | 0.433 | 0.000 |

| H4 part | Estimate [95%] | p |
|---|---|---|
| H4a L0_demographics: equal pool minus best single | 0.0870 [0.0747, 0.0999] | 1.0000 |
| H4a L1_chief_complaint: equal pool minus best single | 0.0573 [-0.0317, 0.1380] | 0.8936 |
| H4a L2_plus1: equal pool minus best single | 0.0679 [-0.0506, 0.1666] | 0.8838 |
| H4a L3_plus2: equal pool minus best single | 0.1787 [0.0915, 0.2728] | 1.0000 |
| H4a L4_plus4: equal pool minus best single | 0.1046 [-0.0094, 0.2153] | 0.9654 |
| H4b: fitted minus equal (linear) | -0.0751 [-0.1309, -0.0154] | 0.0069 |
| H4c: slope of unreachable error on H(p) | 0.0159 [-0.0687, 0.1069] | 0.3292 |
| H4d: slope of prior weight on H(p) | 0.0567 [0.0128, 0.1020] | 0.0016 |

## 5. Ensembles: jev, fable, astra, argon

Mean KL from the truth. Fitted weights are cross-fitted (5 folds by case, per level). The oracle is the best convex combination, per case-level, of the models plus the prior and uniform; its KL is the unreachable error. Deployable: cross-fitted weights on the same five axes.

| Level | Best single | Linear equal | Log equal | Linear fitted | Log fitted | Deployable | Oracle (unreachable) | Shuffled span | Oracle prior weight |
|---|---|---|---|---|---|---|---|---|---|
| L0_demographics | 0.165 | 0.388 | 0.551 | 0.162 | 0.117 | 0.001 | 0.001 | n/a | 0.989 |
| L1_chief_complaint | 0.968 | 1.138 | 1.318 | 0.967 | 0.954 | 0.895 | 0.700 | n/a | 0.122 |
| L2_plus1 | 1.221 | 1.389 | 1.506 | 1.245 | 1.221 | 1.208 | 0.879 | n/a | 0.158 |
| L3_plus2 | 1.010 | 1.276 | 1.388 | 1.010 | 1.020 | 1.021 | 0.810 | n/a | 0.135 |
| L4_plus4 | 1.136 | 1.313 | 1.370 | 1.142 | 1.180 | 1.205 | 0.746 | n/a | 0.132 |
| L5_plus8 | 1.103 | 1.289 | 1.275 | 1.103 | 1.119 | 1.322 | 0.714 | n/a | 0.111 |
| L6_plus12 | 0.825 | 1.002 | 1.081 | 0.842 | 0.882 | 0.836 | 0.566 | n/a | 0.078 |
| L7_plus20 | 1.021 | 1.065 | 1.194 | 1.060 | 1.099 | 1.055 | 0.563 | n/a | 0.085 |
| L8_full | 0.571 | 0.661 | 0.790 | 0.587 | 0.645 | 0.578 | 0.308 | n/a | 0.000 |

## 6. H5: high minus medium effort (KL, same prompts)

| Model | Case-levels | Mean difference [95%] | p |
|---|---|---|---|
| fable | 23 | -0.0882 [-0.3103, 0.0567] | 0.1735 |
| astra | 23 | -0.0004 [-0.0638, 0.0528] | 0.5237 |
| argon | 21 | -0.0742 [-0.2648, 0.0232] | 0.2209 |

## Primary family (Holm across H1 to H5)

| Hypothesis | p (largest component) | Holm-adjusted p | Supported at 0.05 |
|---|---|---|---|
| H1 | 0.0005 | 0.0025 | yes |
| H2 | 0.5057 | 1.0000 | no |
| H3 | 0.3810 | 1.0000 | no |
| H4 | 1.0000 | 1.0000 | no |
| H5 | 0.5237 | 1.0000 | no |
