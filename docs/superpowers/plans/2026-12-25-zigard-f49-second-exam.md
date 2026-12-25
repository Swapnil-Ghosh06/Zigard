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
