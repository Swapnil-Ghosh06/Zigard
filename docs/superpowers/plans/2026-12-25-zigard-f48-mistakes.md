# Zigard: F48 plan, learn from the larger model's mistakes (2026-12-25)

The author's idea: find what the model misses, get training clips like it, retrain, repeat. This is one round of it, for Zigard 2.2 Open Large (F47).

## The mistakes (packed model, single 4 s windows)
Fakes called "likely real", clean / G.711 / Opus:
- Voxtral (`test`, 182 clips): 9.3 / 23.1 / 6.6 %. VoxCPM2 (`test_unseen`, 939): 1.6 / 1.8 / 1.4 %. Every other tool in `test` and `test_unseen`: at most 0.2 %.
- On the final exam (F45) MOSS-TTS is the weak spot (EER 7.98 / 10.00 / 11.10 %).

## New training tools
| Tool | Licence (model card) | Why |
|---|---|---|
| Libra TTS (`Ekam/Libra-TTS`, 8 preset voices) | Apache-2.0 | language model + Qwen3-TTS codec at 12.5 frames/s; expected to be close to Voxtral's kind of decoder, not verified |
| Audio8 Realistic Air (`Edge0/Audio8-TTS-Realistic-Air`, clones a reference) | Apache-2.0 | two-stage language model + its own 44.1 kHz codec |

Not used: Voxtral (non-commercial), VoxCPM2 (Apache-2.0, but a held-out test tool), VibeVoice Hindi (MIT, but its card limits it to research), the five F45 exam tools and their clips.

500 clips per tool. Texts: `train` rows of `texts_hi.csv`, 70-110 characters. References for Audio8: 4 s crops of real `train` clips; it needs their words, which Whisper (large-v3-turbo) writes down. All rows go into `train`; `val`, z-scoring and calibration data stay as they are.
Clip checks as in F45, fixed there: at least 4 s, not silent, tool dropped at a median Whisper character error rate of 0.5 or more.

## Arm (one, fixed)
F46's recipe exactly (frozen XLS-R 1B, one-class head, SWA epochs 8-19, 9 seeds, average) on `hindi_v5` + the new clips. The nine F46 heads are the baseline.

## Rule (written before any clip exists)
1. Practice exam: lower EER than the F46 average in all three conditions, 95 % CI (paired speaker-cluster bootstrap) below 0 in at least two.
2. Only if 1 holds, score `test` and `test_unseen` once: no condition with the 95 % CI wholly above 0.
3. Voxtral and VoxCPM2 are reported separately whatever they show.

Both pass: the new model replaces the F47 candidate only after a fresh exam from tools used nowhere so far (the F45 set is used up). Any fail: F47 stays the candidate; report, and no second try on the same practice result.

The practice exam is mostly Voxtral, and Voxtral is what these tools were chosen for, so a pass there shows the idea works on Voxtral, not on new tools in general.

## Where it runs
Kaggle only, private: `zigard-f48-gen` (GPU, a 3-clip trial first), `zigard-f48-features` (GPU), `zigard-f48-train-{a,b,c}` (CPU).
