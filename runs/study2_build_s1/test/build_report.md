# Study 2 case build (test split)

Rows 897; fewer than 8 sentences 101; diagnosis verbatim in presentation 52; pre-filtered 744.

Extraction (claude-sonnet-5-5): 392 cases tried in seeded random order, 0 unparseable, 89 with fewer than 2 usable alternatives. Candidates dropped: over 6 51, not verbatim 19, duplicate 3, same as final diagnosis 1.

Cases built: 300 (answer removed 45, sequential subset 100, probe subset 100).

Alternatives per case: 2: 82, 3: 82, 4: 48, 5: 33, 6: 55.

Prompts per case: 7: 27, 8: 273; 2373 independent prompts per system.

Extractor tokens: 181,961 in, 27,188 out.
