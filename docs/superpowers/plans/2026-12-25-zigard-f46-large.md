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

## Result (2026-12-25): the candidate passes all three checks; F45 decides next
9-seed average, EER % (clean / G.711 / Opus), change vs Zigard 2.2 Open in points with the paired 95 % CI:

| Exam | 2.2 Open | Large | Change |
|---|---|---|---|
| `test_unseen` | 3.54 / 3.91 / 5.05 | 2.79 / 3.19 / 3.74 | -0.75 [-1.37, -0.19] / -0.71 [-1.44, -0.14] / -1.31 [-2.10, -0.55] |
| `test` | 3.42 / 5.02 / 4.84 | 3.25 / 4.66 / 4.05 | -0.17 [-0.72, +0.11] / -0.36 [-0.93, +0.13] / -0.80 [-1.44, -0.14] |
| practice | 3.92 / 6.00 / 5.38 | 3.66 / 5.65 / 4.74 | -0.26 [-0.99, +0.37] / -0.35 [-1.02, +0.52] / -0.64 [-1.93, +0.17] |

- The gain on `test_unseen` is smaller than F40's 3-seed result (2.38 / 2.84 / 3.76). Single seeds still vary: 2.33-4.90 % on clean `test_unseen`.
- Voxtral barely improves: `test` 9.89 / 15.93 / 14.97 to 9.28 / 13.76 / 11.48, practice 8.05 / 12.97 / 12.36 to 7.64 / 12.60 / 10.42. VoxCPM2 does not improve (4.70 / 5.96 / 6.50 to 5.11 / 6.07 / 6.18).
- Speed on 4 Kaggle CPU cores: 3.55 s per 4 s window, 2.42 s with 8-bit weights (300M: 1.61 and 1.13 s, F41). On 500 clean `test_unseen` clips 8-bit weights keep the ranking (Spearman 0.996; EER 2.0 vs 1.6 %). Measured with the three F40 heads.
- Runs: `runs/2026-12-25-f46-*`, `runs/2026-12-25-bootstrap-ci-f46-{test,test_unseen,practice}`.
