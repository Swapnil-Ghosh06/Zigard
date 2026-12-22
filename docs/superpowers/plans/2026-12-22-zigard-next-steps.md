# Zigard: current plan (2026-12-22)

Replaces the F22 plan (2026-12-03) as the current plan. History and numbers: `docs/TASKS.md` and `docs/superpowers/2026-12-18-handoff.md`.

## Goal
A model fast enough to screen live calls that catches cloning tools it has never seen.
The 300M encoder stays the product model; 1B is only a possible second check.

## Where we are
- Public: Zigard 2.2 Open (v0.3.0). Nothing since then has passed the release rule.
- Best candidate: half-size + SWA (F42, 9 seeds). EER clean / G.711 / Opus:

| | 2.2 Open | Half-size + SWA |
|---|---|---|
| Unseen tools | 3.54 / 3.91 / 5.05 % | 3.18 / 3.54 / 4.22 % |
| Seen tools | 3.42 / 5.02 / 4.84 % | 4.35 / 5.94 / 5.94 % |

- Speed: half-size + 8-bit weights is 2.2x faster than 2.2 on 4 CPU cores (F41).

## Steps, in order

1. **F43: one last training round for the seen-tools gap.**
   - No training: z-average the existing F42 `swa` and `half-swa` scores. This needs the full encoder, so it is not faster than 2.2.
   - Training, 9 seeds each, full and half size: a longer SWA window (`--epochs 30 --swa-from 8`) and a later one (`--epochs 30 --swa-from 18`).
   - Kaggle CPU, on the cached features, so it uses no GPU quota.
   - Compare with 2.2 and the F42 averages using `scripts/bootstrap_ci.py --exclude-unseen mlaad/OmniVoice`.
   - Stop after this round whatever the result. Every extra round picked on the same test sets makes the numbers less trustworthy.
2. **Release decision** (the author handed this to Claude on 2026-12-22; the rule was fixed before any F43 result).
   - Candidates: the 9-seed average of each F43 arm. The free `swa` + `half-swa` average is reported too.
   - A candidate passes if none of its six EERs (seen and unseen, clean / G.711 / Opus) is higher than 2.2's.
   - If one passes, propose it as Zigard 2.3 Open; if several pass, prefer half-size for speed, then the lower mean unseen EER.
   - If none passes, keep 2.2.
3. **If 2.3 goes ahead:** check 8-bit weights on the chosen head (all presets, seen and unseen), calibrate thresholds, run the pseudo-calls, then package. Publishing needs the author's OK.
4. **Paper:** update it if 2.3 ships, then the author's Overleaf and arXiv steps.
5. **After that, only if the author wants more:** fresh cloning tools as a new held-out test, then more training tools. Adding tools does not always help (Kokoro did, Veena did not).

## Rules for this plan
- All training, feature extraction and scoring runs on Kaggle, never on the author's Mac. The Mac only pushes jobs, downloads small results and does light CSV work.
- Overnight Kaggle runs are fine. Run `kaggle quota` before any GPU job.
- Kaggle datasets and kernels stay private, on one account.
- Public wording: research preview, no accuracy claims, licence-clean models only.
