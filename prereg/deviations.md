# Deviations and clarifications

1. Analysis code a2 (tag analysis-v1), written before any main-study output: the evidence term e = log p minus log pi uses the truth at its stored precision (8 decimals, so values below 5e-9 are floored at 5e-9). An earlier draft (a1, run only on the excluded pilot) floored p at 1e-6, which shrank strong evidence; it was replaced before tagging. For the exploratory exact-count truth, zero counts are floored at half a count (0.5 / support).
2. Bootstrap counts: 10,000 case resamples for means, slopes and contrasts; 2,000 refits for fitted parameters (each requires an optimization).
3. Fitted pooling weights (H4b) and the deployable projection weights are fitted per information level.
