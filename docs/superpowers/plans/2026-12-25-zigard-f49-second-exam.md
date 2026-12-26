# Zigard: F49 plan, fresh exam for the F48 model (2026-12-25)

F48's retrained larger model passed the practice and main tests, but its gain is mostly on Voxtral and VoxCPM2, the tools its clips were chosen for, and those sets are not new. This exam uses tools that appear nowhere in the project and is scored once.

## Fakes
200 Hindi clips per tool, texts from `texts_hi.csv` `test` rows (70-160 characters), references from real `test` clips as in F45.

| Tool | Licence (model card) | Voice | Runs on |
|---|---|---|---|
| VoXtream3 | CC BY-NC 4.0 (private evaluation only, never trained on) | clones the reference | CPU |
| Supertonic 3 | OpenRAIL | 10 preset voices | CPU |
| Kitten TTS 2 Mini | Apache-2.0 | 4 Hindi preset voices | CPU |
| svara-TTS v1 | Apache-2.0 | 2 Hindi preset voices | GPU |

Known limits, fixed before scoring: only one of the four clones a given voice; VoXtream3 decodes with Mimi, as Maya 2 did in F45; svara decodes with SNAC, as Veena does (Veena is a test tool, not training data). Left out: Higgs TTS 3 and Drama 3 (restrictive own licences), Magpie TTS (heavy install), ZONOS3-Small (same family as an F45 tool), fine-tunes of tools already used.

## Reals
The real clips of `test_unseen`, as in F45. Only the fake side is new.

## Checks before scoring
As in F45: at least 4 s after trimming, not silent; a tool is dropped only for failing to run or for a median Whisper character error rate of 0.5 or more, decided before any score is seen, and that is reported. With fewer than three tools left, more unused tools are added before scoring.

## Rule (written before any clip exists)
F48 nine-seed average vs the F47 candidate's nine-seed average (F46), all tools pooled, paired speaker-cluster bootstrap. The F48 model replaces the F47 candidate if its EER is lower in at least two of the three conditions (clean, G.711, Opus) and no condition has its 95 % CI wholly above 0. EER per tool is reported whatever it shows.
- Pass: pack and check the F48 model as F47 was; publishing waits for the author's OK.
- Fail: F47 stays the candidate; report. No second try on this set.

## Where it runs
Kaggle only, private: `zigard-f49-gen-cpu` (VoXtream3, Supertonic, Kitten; no GPU hours), `zigard-f49-gen-gpu` (svara), a 3-clip trial first; then features (GPU) and scoring (CPU).

## Result (2026-12-26): pass
Clip checks: Kitten 198/200 kept, Supertonic 191/198, VoXtream3 200/200, svara 200/200 (9 clips under 4 s); median Whisper CER 0.059 / 0.047 / 0.064 / 0.081, so every tool stays. 789 fakes, 6,395 real `test_unseen` clips per condition.

| Condition | 2.2 Open | Large (F46) | Retrained (F48) | Δ F48 − F46 (pp) [95 % CI] |
|---|---|---|---|---|
| clean | 1.24 | 0.64 | 0.26 | −0.38 [−0.61, −0.08] |
| G.711 | 1.77 | 1.02 | 0.76 | −0.25 [−0.59, +0.18] |
| Opus | 2.65 | 1.27 | 0.88 | −0.39 [−0.90, −0.12] |

Lower in all three conditions, no CI wholly above 0: **F48 replaces F47 as the candidate.** Per tool (EER %, F46 → F48, clean/G.711/Opus): VoXtream3 1.00/2.10/3.00 → 0.50/2.00/1.50; svara 0.02/0.05/0.12 → 0.00/0.04/0.46 (worse on Opus); Kitten and Supertonic at most 0.02 for both. Source: `runs/2026-12-26-bootstrap-ci-f49-exam/` (`table.md`, `per_tool.csv`). Packing: kernel `zigard-f48-pack` (`large_train.py` PART "pack" with NEW = True), then `zigard-f48-check`. Publishing waits for the author.

## Packing and check (2026-12-26)
Packed run `runs/2026-12-26-xlsr1b-head-v2c2l-oc-ens9` (nine F48 heads, calibrated on 1,453 validation reals over G.711); from-audio check passed (20/20 fakes likely cloned, reals 17 likely real + 3 unsure, median score difference 0.00005). At the calibrated cut-offs the retrained model calls more real `test_unseen` clips cloned than F47 (2.0 / 2.8 / 3.3 % vs 1.1 / 1.3 / 2.4 %, mostly Lahaja's unseen accents) and almost no fakes real (0.1 / 0.0 / 0.1 % vs 0.3 / 0.4 / 0.3 %). The cut-offs are not retuned on test data. Reported to the author before any publishing decision.
