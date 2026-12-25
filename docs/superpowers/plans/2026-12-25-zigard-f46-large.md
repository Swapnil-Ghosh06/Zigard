# Zigard: F46 plan, a larger and more accurate second model (2026-12-25)

The author chose on 2026-12-25 to have two models:
- **Fast (Zigard 2.2 Open, 300M):** warns during a live call.
- **Accurate (this round, XLS-R 1B):** checks the recording after the call, where a slower answer is fine.

F40 already found the 1B encoder better on `test_unseen` (2.38 / 2.84 / 3.76 % vs 3.54 / 3.91 / 5.05 %) with 3 seeds that disagreed a lot (2.0-5.5 %). This round makes it steadier; it does not search for a new recipe.

## Candidate (one, fixed)
Frozen XLS-R 1B, Zigard 2.2 Open's data and one-class head (`hindi_v5`, `--commercial-only`), SWA over epochs 8-19, 9 seeds, z-averaged. No other arm.

## Rule (written before any F46 result)
Compared with Zigard 2.2 Open (paired speaker-cluster bootstrap, OmniVoice left out of `test_unseen` as before), the candidate passes if:
1. `test_unseen`: lower EER in all three conditions (clean, G.711, Opus), with the 95 % CI below 0 in at least two;
2. `test`: no condition with the 95 % CI wholly above 0;
3. practice exam: no condition with the 95 % CI wholly above 0.

If it fails, the F40 3-seed average is not swapped in; report and stop.

`test` and `test_unseen` have been used in many rounds, and F40 already showed the 1B result on them. A pass is a confirmation of a steadier model, not fresh evidence. The fresh check is F45 (Hindi clips from cloning tools found nowhere in the project), needed before any release, together with the author's OK.

## Also measured
- Seconds per 4 s window on 4 CPU cores, 32-bit and 8-bit weights, and whether 8-bit changes the scores.
- Voxtral separately.

## Where it runs
Kaggle only, private. `zigard-f46-train-{a,b,c}` (CPU, 3 seeds each), `zigard-f46-practice` (GPU, 1B features of the practice exam), `zigard-f46-practice-score` (CPU), `zigard-f46-speed` (CPU).
