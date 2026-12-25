# Zigard: F44 plan, better exams and machine-touched copies (2026-12-25)

Follows `2026-12-22-zigard-next-steps.md`, which ended with "no more training rounds on these test sets". The author reopened model work on 2026-12-25. This plan keeps that rule: the new round is judged on a new practice exam, and `test` / `test_unseen` are not attached to the job.

## Why
- The Open model trains on 4 cloning tools. On `test`, nearly all its misses are one tool it never saw (Voxtral: 56/56 clean, 82/82 G.711, 78/79 Opus).
- Validation holds only tools the model trains on and sits near 0 % EER, so it cannot tell which version handles new tools (F36, F41-F43).

## Exams
1. **Practice exam** (split `practice`, for choosing): fakes of the 5 non-commercial tools the Open models never train on (XTTS v2, Voxtral, Indri, Veena, Ringg; `hindi_v5` train and val rows) against the 1,453 val reals. Clips and speaker groups are separate from `test`, but the tools are the same as in `test`. Used for research selection only, never for training or calibration.
2. **Final exam** (F45, to build): Hindi clips from cloning tools that appear nowhere in the project, scored once, for the model we would release.

## Copies (training data)
Real train clips (400 each from Kathbath, FLEURS, IndicVoices) passed through SNAC, Mimi (codecs), BigVGAN v2, SpeechT5 HiFi-GAN (vocoders): label fake. The same clips through the same resampling, padding and band-limit without a model ("sham"): label real, so the processing itself is no cue. Licences: MIT, CC BY 4.0, MIT, MIT. Vocos is left out because F5-TTS-style tools such as IndicF5 (`test_unseen`) use it. SNAC is also Veena's codec, so Veena in the practice exam is not fully new to the `copies` and `codecs` arms.

## Arms
9 seeds each, Zigard 2.2 Open's recipe with SWA (epochs 8-19), 300M encoder, then the 9-seed average: `base` (no copies, no sham), `copies` (all four + sham), `codecs` (SNAC, Mimi + sham), `vocoders` (BigVGAN, HiFi-GAN + sham).

## Rule (written before any result)
- An arm passes if its 9-seed average beats `base` on the practice exam in all three conditions (clean, G.711, Opus), with the paired 95 % CI below 0 in at least two of them, and at least 7 of its 9 seeds have a lower mean EER than the `base` seed mean.
- Also reported, not used to choose: EER per tool, especially Voxtral, and Veena separately.
- If several pass, take the lowest mean practice EER. Only that arm is then scored, once, on `test` and `test_unseen` against 2.2 Open.
- If none passes, stop and report before adding tools or fine-tuning.
- No release without the final exam and the author's OK.

## Where it runs
Kaggle only, private: `zigard-f44-features` (GPU) then `zigard-f44-train` (CPU). Code: `scripts/kaggle/copies_features.py`, `scripts/kaggle/copies_train.py`.
