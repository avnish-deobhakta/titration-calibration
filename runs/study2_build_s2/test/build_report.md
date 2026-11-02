# Study 2 case build (test split)

Rows 897; fewer than 8 sentences 101; diagnosis verbatim in presentation 52; pre-filtered 744.

Extraction (claude-sonnet-5-5): first 300 cases of the seeded random order. Extraction log holds 392 cases (0 unparseable). Author candidates dropped: over 6 51, not verbatim 19, duplicate 3, same as final diagnosis 1.

Cases topped up with generated alternatives: 69 of 300 (by number generated: 0: 231, 1: 59, 2: 10); still short after generation: 0.

Cases built: 300 (answer removed 45, sequential subset 100, probe subset 100).

Alternatives per case: 2: 134, 3: 64, 4: 36, 5: 22, 6: 44.

Prompts per case: 7: 30, 8: 270; 2370 independent prompts per system.

Extractor tokens: 139,066 in, 22,389 out. Generator tokens: 54,970 in, 7,552 out.

Review sheet: 54 cases (50 random, 4 extra with generated options).
