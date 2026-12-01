# Task board

| # | Task | Owner | Status |
|---|---|---|---|
| F1 | Project setup + agent rules | Claude Code | done |
| F2 | Clip loading and normalisation | Claude Code | done |
| F3 | Phone-channel simulator | Claude Code | done |
| F4 | Anti-spoofing metrics (EER) | Claude Code | done |
| F5 | Manifest + leak-free splits | Claude Code | done |
| F6 | PyTorch ClipDataset | Claude Code | done |
| F7 | Evaluation harness | Claude Code | done |
| F8 | Hindi manifest: IndicSynth fakes + Kathbath reals | Claude Code | done (part written; merged in F9) |
| A1 | `docs/licences.md`: confirm licences of Svarah, MLAAD, HAV-DF, ASVspoof 2019 LA, with links | Antigravity | done |
| A2 | `notebooks/01_explore_indicsynth.ipynb`: durations, speaker/system counts, real vs fake spectrograms | Antigravity | ready (run after F8) |
| A3 | `notebooks/02_channel_listening.ipynb`: same clip through every phone preset | Antigravity | done |
| A4 | Notebooks: manifest is now `data/manifests/hindi_v1.csv`, script is `scripts/fetch_hindi.py`, `check_no_leaks(df, ["freevc24"])` takes the held-out list; audit cell should read native sample rate with `sf.info`, not report `SR` for the ffmpeg fallback | Antigravity | done |
| A5 | `notebooks/03_first_results.ipynb`: EER per preset (seen vs unseen, AASIST vs Zigard v0), EER per unseen system from `metrics_by_system.csv`, training curve (`history.csv`) and learned layer weights (`layer_weights.json`) | Antigravity | ready (run after M3 & M5) |
| A6 | `docs/results/first-results.md`: 1-page write-up of first results incl. source-confound limitation and 16-bit fakes vs 24-bit reals (Kathbath PCM_24, IndicSynth PCM_16) | Antigravity | drafted (fill after M3 & M5) |
| F9 | MLAAD Hindi + manifest builder, AASIST baseline, XLS-R feature cache, Zigard v0 head (plan 2026-12-01) | Claude Code | in progress |
