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

## Result (2026-12-25): passes rules 1 and 2, fresh exam still to do
Clips: Libra 500 of 500 kept (median character error 0.059), Audio8 496 of 500 (0.086). The 402 reference voices are all `train` voices in `hindi_v5`; the other 8 are Libra's presets.

EER %, average of 9 seeds, F46 large -> new, difference [95 % CI]:
| Split | clean | G.711 | Opus |
|---|---|---|---|
| practice | 3.66 -> 0.62, -3.04 [-4.08, -1.87] | 5.65 -> 1.03, -4.62 [-6.46, -2.59] | 4.74 -> 0.89, -3.85 [-5.00, -2.15] |
| test | 3.25 -> 1.03, -2.22 [-3.74, +0.10] | 4.66 -> 1.72, -2.94 [-5.55, +0.13] | 4.05 -> 1.36, -2.69 [-4.47, +0.28] |
| test_unseen (no OmniVoice) | 2.79 -> 1.99, -0.80 [-1.36, -0.19] | 3.19 -> 2.50, -0.70 [-1.24, -0.01] | 3.74 -> 3.00, -0.73 [-1.25, -0.24] |

Rule 3, per tool (clean / G.711 / Opus):
- Voxtral, practice: 7.64 / 12.60 / 10.42 -> 1.22 / 2.04 / 1.73. Voxtral, `test`: 9.28 / 13.76 / 11.48 -> 2.20 / 3.85 / 3.30.
- VoxCPM2, `test_unseen`: 5.11 / 6.07 / 6.18 -> 3.11 / 3.52 / 4.15.

Worse: own IndicF5 clips 1.59 / 1.59 / 3.41 -> 2.50 / 3.16 / 4.36, MLAAD IndicF5 0.43 / 0.75 / 1.08 -> 0.43 / 0.99 / 1.39, and small rises for FreeVC and most tools that were already near 0.
On `test` the three intervals include 0. The gain comes mainly from Voxtral and VoxCPM2, the two tools the mistakes list pointed at, so it is not evidence for new tools in general; the fresh exam is for that.
