# titration-calibration

Code for the information-titration study of diagnostic probability calibration in language models (DDXPlus; Jev, Claude Fable 5.1, GPT-6 Astra, Gemini 4 Argon).

- `code/<version>/`: every code version, never edited after creation (v1 to v5: data, truth engines and levels; b1: Step 0b network; h1 to h3: model-calling harness).
- `notebooks/`: the Colab notebooks that ran each step, with the SHA-256 of every file they used.
- `runs/`: reports and manifests of each run (model outputs and data are not stored here).
- `prereg/`: the pre-registration text. Tag `prereg-v1` marks the code frozen at registration.
- `MANIFEST_sha256.txt`: hash of every file in this commit.

## Study 2 (MedCaseReasoning, sentence by sentence)

- `code/s3/`: clients, case builder, runner and analysis; `code/r1/`: final case files and OSF form.
- `runs/study2_cases_final/`: the case files the runs use (MedCaseReasoning, MIT licence).
- `prereg/preregistration_study2_registered.md`: the registered text. Tag `study2-prereg-v1` marks the frozen code and cases.
