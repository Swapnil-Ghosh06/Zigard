# Zigard: a cloned-voice detector for Indian phone calls (v1 design)

Date: 2026-11-30 · Status: approved in conversation ("let's start building")

## Why

Indian scam calls more and more often use cloned voices ("Papa, I've had an accident, send money on UPI").
Most public detectors are trained on clean English studio audio. They get worse on Hindi or Indian-English
speech that has gone through a narrowband phone line. Zigard targets that gap.

The owner wants two things from it:
1. A deep ML portfolio project: our own data pipeline, training and honest evaluation, not an API wrapper.
2. A credible start for a startup, with banks, fintechs and call centres as customers, and a consumer app later.

## Goals for v1 (about 6 weeks)

- A model that takes a **3–10 s phone-quality clip** in **Hindi or Indian English** and outputs P(cloned).
- A **phone-channel simulator** that turns clean audio into call-like audio.
- A **public evaluation report** showing:
  (a) how an off-the-shelf detector does on Indian phone audio, compared with
  (b) Zigard, broken down by language, by channel condition, and on **a cloning system held out from training**.
- A simple **demo**: upload a clip, get a score.
- Runs on the owner's MacBook Air M3 (24 GB). Colab is only a fallback if training on the Mac is too slow.

## Non-goals for v1

- Listening to live calls, or any phone app.
- Languages other than Hindi and Indian English. Hinglish code-mixing is a stretch goal, and only if data turns up.
- A hosted cloud product or API.
- Recording any audio ourselves. **All data comes from public datasets** (owner's decision).

## Anti-goals (it fails if any of these are true, even if it "works")

- It only catches fakes from cloning systems it saw in training. A held-out system is always kept for testing.
- The headline numbers come from clean audio rather than the phone-channel versions.
- Real and fake clips differ in something trivial (sample rate, silence, loudness, file format) and the model
  learns that instead of the voice. Every clip goes through the same preprocessing.
- A speaker appears in both train and test.

## Data (public only)

| Role | Dataset | Licence (verify before use) | Notes |
|---|---|---|---|
| Real + fake Indian speech (main) | **IndicSynth** (ACL 2025) | CC BY-NC 4.0 | 12 Indian languages incl. Hindi; real clips come from IndicSUPERB/Kathbath, so real and fake are matched |
| Extra real Hindi speech | **Kathbath** (AI4Bharat) | CC0 | Same source as IndicSynth's real side |
| Real Indian-English speech | **Svarah** (AI4Bharat) | to check (gated, HF token) | Indian-accented English |
| English baseline / pretraining | **ASVspoof 2019 LA** | check LICENSE.txt in the official download | Standard benchmark; used to reproduce a known baseline |
| Held-out "unseen cloner" test | **MLAAD** (Hindi part, if present) and/or **HAV-DF** audio | to check | Must come from cloning systems not in the training set |

**Licence warning for the startup path:** IndicSynth is non-commercial. That's fine for research and the portfolio.
A paid product would need the model retrained on commercially usable data, for example fakes we generate ourselves
from CC0 Kathbath speech using permissively licensed open TTS. That's a later phase, not v1.

Raw data lives in `data/` and is never committed. A `data/SOURCES.md` file records where each file came from and its licence.

## Approaches considered

1. **Pretrained speech encoder + small classifier head (chosen).** Use a self-supervised encoder
   (wav2vec2 / XLS-R family, multilingual) as the base, fine-tune or freeze it, and put a light head on top
   (AASIST-style or a pooled MLP). Pros: strongest published results on unseen attacks, and multilingual
   pretraining helps Hindi. Con: the encoder is large (~300M params), so the Mac needs small batches.
2. **AASIST from scratch on raw waveforms.** Small and fast on the Mac. Con: known to generalise worse to
   unseen cloners. **Kept as the off-the-shelf baseline**: its published English checkpoint is the
   "existing detector" in the report.
3. **Hand-built features (LFCC/CQCC) + GMM or small CNN.** Simple and very fast. Con: weak on modern
   neural TTS. Only an extra row in the results table if time allows.

## How it works (decided parts)

- **Phone-channel simulator** (`src/zigard/channel/`): resample to 8 kHz, then one of G.711 μ-law/A-law,
  Opus at low bitrate, or G.722, plus optional background noise, band-limiting and packet loss.
  It's applied randomly during training and in fixed, named presets for evaluation.
  Note: the installed ffmpeg has **no AMR encoder** (the main mobile codec). AMR is a stretch goal that
  needs an ffmpeg built with opencore-amr.
- **Splits:** by speaker, and by cloning system for the held-out test.
- **Metrics:** EER (the standard anti-spoofing metric), plus false alarm rate at a fixed miss rate. Reported
  per language × channel preset × seen/unseen cloner.
- **Experiment logging:** every run saves its config, metrics and plots under `runs/<date>-<name>/`.
  Later, a custom Claude Code skill (`/log-experiment`) will standardise this.
- **Stack:** Python 3.12 via `uv`, PyTorch (MPS backend), torchaudio, Hugging Face `datasets` and
  `transformers`, ffmpeg for codecs, pytest for the pipeline code.

## Repo layout and who owns what

```
src/zigard/{data,channel,models,train,eval}/   Claude Code
tests/                                         Claude Code
configs/                                       Claude Code
notebooks/                                     Antigravity (exploration, plots)
demo/                                          Antigravity (upload-a-clip page)
docs/ (except superpowers/)                    Antigravity (README, report drafts, licence notes)
docs/superpowers/                              Claude Code (specs and plans)
AGENTS.md, docs/TASKS.md                       shared; edit with care
data/, runs/                                   gitignored
```

Rule: each tool edits only its own folders. Shared files change in small commits.

## Left to the builder

- Exact encoder checkpoint and whether to freeze it (decide from memory/speed tests on the Mac).
- The noise source for the channel simulator (any permissively licensed noise set).
- Clip length and batch size.
- Demo technology (Gradio is the default suggestion).

---

## v1.1 changes (2026-12-01, approved: "yes add MLAAD")

**What we learned from the data**
- IndicSynth Hindi has only **two** cloners: `xtts_v2` (TTS) and `freevc24` (voice conversion). There is no vits.
  It has 101 speakers, and every one is both a freevc24 source and a target (~50 targets per source).
- Holding out freevc24 would leave **one** training cloner, which is too few to learn "cloned voice" rather than "xtts_v2".

**Decision: add MLAAD Hindi** (`mueller91/MLAAD`, `fake/hi/`, CC BY-NC 4.0, gated; 9 systems × 1,000 clips, ~3.6 GB).

| Role | Systems |
|---|---|
| Train / val / seen-test | IndicSynth `xtts_v2`; MLAAD `xtts_v2`, `Indri-TTS-0.1`, `OmniVoice`, `Ringg Squirrel TTS v1.0`, `Veena` |
| `test_unseen` only | IndicSynth `freevc24` (VC); MLAAD `IndicF5`, `VoxCPM2`, `Voxtral`, `bark` |

- MLAAD's xtts_v2 stays on the training side because the same model family is already in training via IndicSynth.
- MLAAD system names are prefixed `mlaad/` in the manifest, so they never collide with IndicSynth names.
- MLAAD fakes have no human speaker id. Their "speaker" is a group of the source text file (`mlaad/<system>/g<k>`),
  so a seen system's clips spread over train/val/test without the same source text appearing in two splits.
- Real Hindi clips still come only from Kathbath. **Known limitation:** every real clip comes from one corpus and every fake from
  two others, so the source dataset is still correlated with the label. The identical preprocessing (trim, band-limit, tiling,
  channel) is the mitigation, and the report must say so.

**Models (weeks 3–4)**
- **Baseline = published AASIST** (clovaai/aasist, MIT; weights trained on English ASVspoof 2019 LA), evaluated zero-shot.
  This is the report's "existing detector".
- **Zigard v0 = frozen XLS-R 300M** (`facebook/wav2vec2-xls-r-300m`, Apache 2.0) + a small trained head. Features are mean/std
  pooled per layer and cached once per clip × channel preset. Training samples a random preset per clip each epoch.
  The head learns a weighting over layers, followed by an MLP. This fits the MacBook. Fine-tuning the encoder is a later step.
- Open risk: if Kathbath access never arrives, the fallback for real Hindi speech is Google FLEURS `hi_in` (CC BY 4.0, ungated).
  It has no speaker ids, so speaker-disjoint splits for real clips would be weaker.

---

## v1.2 changes (2026-12-02, approved: "yes go with C"): F10 + F12

### Why

First results: Zigard v0 has 0.6–1.2% EER on seen cloners and 6.7–10.7% on unseen ones; AASIST is worse than chance.
The seen-cloner number is suspicious. Validation EER hit 0 after one epoch, so early stopping ended at epoch 6
and the learned layer weights stayed almost uniform. Two shortcuts could explain it:
1. **Source:** every real clip is from Kathbath, every fake from IndicSynth or MLAAD.
2. **Bit depth:** Kathbath files are 24-bit PCM, the fakes are 16-bit PCM.

The owner wants numbers they can trust before building the demo and product on them. F12 measures how much
Zigard depends on these shortcuts and then removes them. F10 makes every run reproducible and stops a
single bad clip or a saturated validation set from silently breaking a run.

### Goals
- **Measure** (before any fix): how today's Zigard v0 scores real Hindi from a corpus it never saw.
- **Fix:** remove the bit-depth difference for every clip, and train on reals from two corpora.
- **Re-measure** with the same tests, so the report shows before vs after, broken down by real-clip source.
- F10: runs record what produced them; caching survives bad clips; training survives a saturated validation set; evaluation shows progress.

### Non-goals
- IndicVoices. Access has been requested (gated, CC BY 4.0). The design leaves room to add it as another
  real source later, first as an **unseen real corpus** (test only), which is the real test of the source shortcut.
- More cloners (F13), noise (F14), fine-tuning (F15), English (F16), product work (F17+).
- AASIST re-runs. Its numbers stand as the "existing detector" result.

### Anti-goals (it fails if any of these are true)
- A FLEURS speaker appears in two splits.
- The before/after comparison uses different test clips, or doesn't record which preprocessing produced each run.
- The fix adds a new real-vs-fake difference: for example, FLEURS reals keep a format the fakes don't have.

### Data: FLEURS Hindi (`google/fleurs`, `hi_in`, CC BY 4.0, ungated)
Checked on 2026-12-02: one parquet per split, 16 kHz **32-bit float** WAV, read sentences, about 11 s each (minimum 3.1 s).
There are no speaker ids, but FLEURS's train speakers are different from its validation/test speakers.

| FLEURS split | clips | size | Zigard split |
|---|---|---|---|
| train | 2,120 | 1.5 GB | train |
| validation | 239 | 0.16 GB | val |
| test | 418 | 0.31 GB | test **and** test_unseen (same reals in both, like Kathbath today) |

- **Speaker key:** `fleurs/<fleurs split>/<id>`. FLEURS splits map one-to-one onto ours (table above). This rests on
  FLEURS's own speaker separation, and the report says so.
- `source = "fleurs"`, `system = "bonafide"`, `label = 0`, `language = "hi"`.
- All FLEURS clips go through the same `drop_short` rule (≥ 4 s of speech after trimming) and the unloadable check.
- Recorded in `data/SOURCES.md` (Antigravity row; Claude adds a TASKS.md row).
- Real counts after the change: train reals ≈ 2,349 Kathbath + ~2,100 FLEURS. Class balance stays handled by `pos_weight`.

### How it works

**Phase 1: baseline on today's model (no retraining, today's preprocessing).**
- New manifest `data/manifests/hindi_v2.csv` = today's clips + FLEURS clips. Existing assignments are kept exactly
  (same build seed and inputs), so every Kathbath/IndicSynth/MLAAD clip stays in the split it was in.
- `evaluate.py` gains `--model zigard --head <run>/head.pt`, which runs the XLS-R encoder live on each clip and applies the
  saved head (`XLSRDetector`). The product demo needs this too.
- **Run A (v0, preprocessing v1):** v0 head on splits **val, test and test_unseen**, presets `clean`, `g711_mulaw`, `opus_nb`.
  Test reals = 699 Kathbath + 418 FLEURS; the same reals appear in test_unseen. About 1 h live.
  It runs **before** the 16-bit change lands, at a commit the run records (F10).
- New per-source results, `metrics_by_real_source.csv`: for each real source, that source's reals vs all fakes →
  EER and FPR@FNR5 per split × preset.
  Also report the **false-alarm rate on each real source at the threshold that misses 5% of val fakes** (taken from the
  same run's val scores), the operating point a deployed model would actually use.

**Phase 2: fix.**
- `load_clip` quantises every clip to 16-bit right after reading, before resampling: `round(x·32768)/32768`, clipped to
  [-1, 32767/32768], no dither. soundfile reads 16-bit PCM as k/32768, so the 16-bit fakes are **bit-for-bit unchanged**.
  Only Kathbath's 24-bit and FLEURS's float audio lose precision. A test pins this.
- Preprocessing version constant `PREPROCESS_VERSION = 2` in `zigard.data.audio`. It's recorded in the cache meta and in every run (F10).
- **Run B (v0, preprocessing v2), the bit-depth check (owner's choice: "B"):** the same v0 head, same splits and presets as
  Run A, now with 16-bit input. No retraining, about 1 h. A vs B isolates how much v0 relied on bit depth.
- Rebuild the feature cache from `hindi_v2.csv` (all 6 presets; val on `clean` + `g711_mulaw`), about 3 h. Retrain the head → `runs/<date>-xlsr-head-v1`.

**Phase 3: re-measure.**
- **Run C (v1, preprocessing v2):** v1 head live, same splits and presets as A and B. Produces `metrics_by_real_source.csv`.
- **The before/after table uses only live runs A, B and C**: same clips, same 3 presets, same code path. If any clip fails in
  one run, the comparison is restricted to clips scored in all three, and the count is reported.
  v1's cached-feature numbers for all 6 presets (from `train_head.py`) are reported separately as "v1, all presets".
- Duration-only control re-run on v2 (`duration_control.csv`).
- The report (Antigravity, A6/A7 follow-up) shows the table: EER and false-alarm rate per real source (Kathbath vs FLEURS)
  × preset × split, for A, B and C.
- Reading the result:
  - A: FLEURS-real EER far above Kathbath-real EER means the source shortcut is real.
  - A → B: the part of the gap that bit depth alone explains.
  - B → C: the rest, from FLEURS in training, the 16-bit cache and the new stopping rule together. These are **not** separated (owner chose B over C).
  - FLEURS is a *seen* source for v1, so a small gap in C is not proof against shortcuts. The unseen-corpus test waits for IndicVoices.

### F10 (in the same plan)
- **M11 + M2:** every run's `config.json` records `git_sha` and `git_dirty`, `PREPROCESS_VERSION`, the channel preset
  definitions, and the feature store's meta. The cache meta also pins `PREPROCESS_VERSION` and a fingerprint of `PRESETS`,
  so changing either raises `StaleCacheError` (the existing mechanism).
- **M3:** `cache_features` converts features to float16 as each batch finishes, not at the end. A clip that fails to
  load or encode is retried once, then written to `<cache>/failures.csv` and left out. One bad clip no longer loses
  the preset. `load_split` accepts a cache whose idx is a **subset** of the split (and checks there are no duplicates or
  unknown rows, which covers M4). It logs how many clips are missing.
- **M5:** early stopping and best-epoch choice use **validation loss** (same weighted BCE). Val EER is still logged.
  A NaN val EER no longer crashes training. *(My call: on a saturated val set EER ties at 0, which is what stopped v0 at epoch 6;
  loss keeps improving.)*
- **Progress:** `evaluate.py` prints `split/preset: k/N, clips/s` every 500 clips, like `cache_features.py`.

### Left to the builder
- How `hindi_v2.csv` is assembled (new part file + `build_manifest`), as long as existing clips keep their split.
- How the FLEURS row/shard picking is done (the whole `hi_in` set is fine: 2 GB).
- Exact file layout for the per-source summary, following `summarize_by_system`.
